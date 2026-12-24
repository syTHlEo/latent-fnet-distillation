import os
import random
import json
import logging
import shutil
import time
import yaml
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class Logger:
    """Logger supporting both TensorBoard and WandB."""
    def __init__(self, log_dir: str, backend: str = 'tensorboard', project_name: str = 'latent-fnet-distillation'):
        self.backend = backend.lower()
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        if self.backend == 'tensorboard':
            self.writer = SummaryWriter(log_dir=log_dir)
        elif self.backend == 'wandb':
            import wandb
            wandb.init(project=project_name, dir=log_dir)
        else:
            raise ValueError(f"Unknown logging backend: {backend}")

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        if self.backend == 'tensorboard':
            self.writer.add_scalar(tag, value, step)
        elif self.backend == 'wandb':
            import wandb
            wandb.log({tag: value}, step=step)

    def log_scalars(self, tag_value_dict: Dict[str, float], step: int) -> None:
        if self.backend == 'tensorboard':
            for tag, value in tag_value_dict.items():
                self.writer.add_scalar(tag, value, step)
        elif self.backend == 'wandb':
            import wandb
            wandb.log(tag_value_dict, step=step)

    def close(self) -> None:
        if self.backend == 'tensorboard':
            self.writer.close()
        elif self.backend == 'wandb':
            import wandb
            wandb.finish()

def setup_logging(log_dir: str, backend: str = 'tensorboard') -> Logger:
    return Logger(log_dir, backend=backend)

def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def save_config(config: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(config, f)

def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def log_gpu_memory() -> str:
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024 ** 3)
        reserved = torch.cuda.memory_reserved() / (1024 ** 3)
        return f"Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB"
    return "CUDA not available"

def get_optimizer(model: nn.Module, config: Dict[str, Any]) -> torch.optim.Optimizer:
    opt_type = config.get('optimizer', 'adamw').lower()
    lr = float(config.get('learning_rate', 1e-4))
    weight_decay = float(config.get('weight_decay', 0.01))
    
    if opt_type == 'adam':
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_type == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_type == 'sgd':
        momentum = float(config.get('momentum', 0.9))
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {opt_type}")

def get_scheduler(optimizer: torch.optim.Optimizer, config: Dict[str, Any], num_training_steps: int):
    sched_type = config.get('scheduler', 'linear').lower()
    warmup_steps = config.get('warmup_steps', 0)
    
    if sched_type == 'constant':
        from torch.optim.lr_scheduler import ConstantLR
        return ConstantLR(optimizer, factor=1.0)
    
    from transformers import get_scheduler as get_hf_scheduler
    return get_hf_scheduler(
        name=sched_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_training_steps
    )

class MaskedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss(reduction='none')
        self.cosine = nn.CosineSimilarity(dim=-1)

    def forward(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor, 
        mask: torch.Tensor, 
        mse_weight: float = 1.0, 
        cosine_weight: float = 0.0
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # Ensure mask is bool or float, shape matches sequence length
        # mask shape: (B, S), pred/target shape: (B, S, D)
        mask = mask.float().unsqueeze(-1) # (B, S, 1)
        valid_tokens = mask.sum().clamp(min=1e-8)
        
        mse_loss_raw = self.mse(pred, target) # (B, S, D)
        mse_loss = (mse_loss_raw * mask).sum() / valid_tokens
        
        losses = {'mse': mse_loss.item()}
        total_loss = mse_weight * mse_loss
        
        if cosine_weight > 0.0:
            cos_sim = self.cosine(pred, target) # (B, S)
            cos_loss = 1.0 - cos_sim # 0 means identical
            # Apply mask
            cos_loss = (cos_loss * mask.squeeze(-1)).sum() / (mask.squeeze(-1).sum().clamp(min=1e-8))
            losses['cosine'] = cos_loss.item()
            total_loss += cosine_weight * cos_loss
            
        losses['total'] = total_loss.item()
        return total_loss, losses

class EarlyStopping:
    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        return self.early_stop

class CheckpointManager:
    def __init__(self, directory: str):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.best_metric = float('inf')

    def save(self, model: nn.Module, optimizer: Optional[torch.optim.Optimizer], 
             scheduler: Any, epoch: int, step: int, metrics: Dict[str, Any], path: Union[str, Path]) -> None:
        state = {
            'epoch': epoch,
            'step': step,
            'model_state_dict': model.state_dict(),
            'metrics': metrics
        }
        if optimizer is not None:
            state['optimizer_state_dict'] = optimizer.state_dict()
        if scheduler is not None:
            state['scheduler_state_dict'] = scheduler.state_dict()
            
        tmp_path = f"{path}.tmp"
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)

    def load(self, path: Union[str, Path]) -> Dict[str, Any]:
        return torch.load(path, map_location='cpu')

    def save_best(self, model: nn.Module, metrics: Dict[str, float], path: Union[str, Path], metric_name: str = 'val_loss') -> bool:
        current_metric = metrics.get(metric_name, float('inf'))
        if current_metric < self.best_metric:
            self.best_metric = current_metric
            self.save(model, optimizer=None, scheduler=None, epoch=-1, step=-1, metrics=metrics, path=path)
            return True
        return False


class DriveBackupManager:
    """Periodically syncs checkpoints, progress JSON, and logs to Google Drive."""

    DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive"
    DEFAULT_BACKUP_FOLDER = "latent-fnet-distillation-backups"

    def __init__(
        self,
        source_dir: Union[str, Path],
        drive_dir: Optional[Union[str, Path]] = None,
        subdir: Optional[str] = None,
        save_every_epochs: int = 1,
        save_every_seconds: float = 300.0,
        enabled: bool = True,
        extra_dirs: Optional[List[Union[str, Path]]] = None,
    ):
        self.source_dir = Path(source_dir)
        self.source_dir.mkdir(parents=True, exist_ok=True)
        self.subdir = subdir
        self.save_every_epochs = max(1, int(save_every_epochs))
        self.save_every_seconds = max(1.0, float(save_every_seconds))
        self.enabled = bool(enabled)
        self.extra_dirs = [Path(d) for d in (extra_dirs or []) if d]
        self.last_sync_time = time.time()
        self._copied_state: Dict[str, Tuple[int, int]] = {}

        self.target_dir: Optional[Path] = None
        self.source_already_on_drive = False

        if self.enabled:
            if drive_dir:
                base = Path(drive_dir)
                self.target_dir = base / subdir if (subdir and base.name != subdir) else base
            elif os.path.isdir(self.DEFAULT_DRIVE_ROOT):
                src_real = os.path.realpath(self.source_dir)
                drive_mount_real = os.path.realpath("/content/drive")
                if src_real.startswith(drive_mount_real + os.sep) or src_real == drive_mount_real:
                    # Output directory already resides on Google Drive; progress is saved directly.
                    self.source_already_on_drive = True
                    self.target_dir = self.source_dir
                else:
                    folder_name = subdir or self.source_dir.name or "run"
                    self.target_dir = Path(self.DEFAULT_DRIVE_ROOT) / self.DEFAULT_BACKUP_FOLDER / folder_name

        if self.target_dir is not None and not self.source_already_on_drive:
            self.active = os.path.realpath(self.target_dir) != os.path.realpath(self.source_dir)
        else:
            self.active = False

        if self.active:
            print(f"[Google Drive] Periodic backup enabled: {self.source_dir} -> {self.target_dir}")
        elif self.source_already_on_drive:
            print(f"[Google Drive] Output directory is already on Google Drive: {self.source_dir}")

    @classmethod
    def from_config(
        cls,
        config: Dict[str, Any],
        source_dir: Union[str, Path],
        subdir: Optional[str] = None,
        drive_dir: Optional[Union[str, Path]] = None,
        save_every_epochs: Optional[int] = None,
        save_every_seconds: Optional[float] = None,
        extra_dirs: Optional[List[Union[str, Path]]] = None,
    ) -> "DriveBackupManager":
        drive_cfg = config.get("drive_backup", {}) if isinstance(config, dict) else {}
        return cls(
            source_dir=source_dir,
            drive_dir=drive_dir if drive_dir is not None else drive_cfg.get("drive_dir"),
            subdir=subdir,
            save_every_epochs=save_every_epochs if save_every_epochs is not None else drive_cfg.get("save_every_epochs", 1),
            save_every_seconds=save_every_seconds if save_every_seconds is not None else drive_cfg.get("save_every_seconds", 300.0),
            enabled=drive_cfg.get("enabled", True),
            extra_dirs=extra_dirs,
        )

    @staticmethod
    def _atomic_copy_file(src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.parent / f".{dst.name}.tmp"
        shutil.copy2(src, tmp_dst)
        os.replace(tmp_dst, dst)

    def _sync_tree(self, src_root: Path, dst_root: Path) -> int:
        if not src_root.exists():
            return 0
        copied = 0
        for dirpath, _, filenames in os.walk(src_root):
            rel_dir = Path(dirpath).relative_to(src_root)
            for fname in filenames:
                if fname.endswith(".tmp"):
                    continue
                src_file = Path(dirpath) / fname
                dst_file = dst_root / rel_dir / fname
                try:
                    stat = src_file.stat()
                    sig = (stat.st_mtime_ns, stat.st_size)
                    key = str(src_file)
                    if self._copied_state.get(key) == sig and dst_file.exists():
                        continue
                    self._atomic_copy_file(src_file, dst_file)
                    self._copied_state[key] = sig
                    copied += 1
                except OSError as exc:
                    logging.warning("Google Drive backup failed for %s: %s", src_file, exc)
        return copied

    def should_sync(self, epoch: Optional[int] = None) -> bool:
        if epoch is not None and (epoch + 1) % self.save_every_epochs == 0:
            return True
        return (time.time() - self.last_sync_time) >= self.save_every_seconds

    def sync(self, force: bool = False, epoch: Optional[int] = None) -> int:
        if not self.active or self.target_dir is None:
            return 0
        if not force and not self.should_sync(epoch=epoch):
            return 0

        total_copied = self._sync_tree(self.source_dir, self.target_dir)
        for extra_dir in self.extra_dirs:
            if extra_dir.exists() and os.path.realpath(extra_dir) != os.path.realpath(self.source_dir):
                total_copied += self._sync_tree(extra_dir, self.target_dir / "logs" / extra_dir.name)

        self.last_sync_time = time.time()
        if total_copied > 0:
            print(f"[Google Drive] Backed up {total_copied} file(s) -> {self.target_dir}")
        return total_copied

    def save_progress(
        self,
        progress: Dict[str, Any],
        force_sync: bool = False,
        epoch: Optional[int] = None,
    ) -> None:
        payload = dict(progress)
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        progress_path = self.source_dir / "progress.json"
        tmp_path = self.source_dir / ".progress.json.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, progress_path)
        self.sync(force=force_sync, epoch=epoch)
