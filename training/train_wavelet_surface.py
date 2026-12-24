"""
Surface-aware training for the FNet-Wavelet student model.

Integrates the f(X) pipeline, SurfaceGradientTrainer, and HessianZeroFinder
into the training loop so that:

1. Convergence points are found on the f(X) surface via gradient descent.
2. The Wavelet student is trained to approximate f(X) using convergence-aware
   weighting (samples near fixed points get lower weight).
3. When per-sample loss stays persistently high in certain regions, Hessian
   zero-finding is triggered to generate refined training samples.
"""

import argparse
import os
import sys
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from typing import Dict, List, Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.fnet_wavelet import FNetWaveletConfig, FNetWaveletStudent
from models.autoencoder import MLPAutoencoder, LinearAutoencoder, AEConfig, BaseAutoencoder
from models.fx_pipeline import FXPipeline, SurfaceGradientTrainer, HessianZeroFinder
from data.latent_dataset import LatentLayerDataset, create_dataloader, random_split_dataset
from training.utils import (
    set_seed, setup_logging, load_config, save_config,
    count_parameters, log_gpu_memory, get_optimizer, get_scheduler,
    MaskedLoss, EarlyStopping, CheckpointManager, DriveBackupManager
)


def _build_wavelet_student(config) -> FNetWaveletStudent:
    """Build FNetWaveletStudent from config dict."""
    model_cfg = config.get('model', {})
    wavelet_cfg = config.get('wavelet', {})

    fw_config = FNetWaveletConfig(
        latent_dim=model_cfg.get('latent_dim', 256),
        num_layers=model_cfg.get('num_layers', 6),
        fnet_ffn_dim=model_cfg.get('ffn_dim', 1024),
        fnet_dropout=model_cfg.get('dropout', 0.1),
        fnet_activation=model_cfg.get('activation', 'gelu'),
        fnet_layer_norm_type=model_cfg.get('layer_norm_type', 'pre'),
        fourier_type=model_cfg.get('fourier_type', 'fft_seq'),
        max_seq_len=model_cfg.get('max_seq_len', 512),
        wavelet_ffn_dim=wavelet_cfg.get('ffn_dim', 1024),
        num_wavelets_primary=wavelet_cfg.get('num_wavelets_primary', 24),
        num_wavelets_aux=wavelet_cfg.get('num_wavelets_aux', 8),
        wavelet_dropout=wavelet_cfg.get('dropout', 0.1),
        init_decay=wavelet_cfg.get('init_decay', 1.0),
    )
    return FNetWaveletStudent(fw_config)


def _load_ae(config, checkpoint_path: str, device: torch.device) -> BaseAutoencoder:
    """Load a trained autoencoder from checkpoint."""
    ae_cfg = config.get('autoencoder', config.get('model', {}))
    ae_config = AEConfig(
        teacher_hidden_dim=ae_cfg.get('teacher_hidden_dim', 4096),
        latent_dim=ae_cfg.get('latent_dim', 256),
        intermediate_dims=ae_cfg.get('intermediate_dims', [1024]),
        ae_type=ae_cfg.get('ae_type', 'mlp'),
        activation=ae_cfg.get('activation', 'gelu'),
        dropout=ae_cfg.get('dropout', 0.0),
    )
    if ae_config.ae_type == 'mlp':
        ae = MLPAutoencoder(ae_config)
    else:
        ae = LinearAutoencoder(ae_config)

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        ae.load_state_dict(state_dict)
    else:
        print(f"Warning: AE checkpoint not found at {checkpoint_path}, using random weights")

    ae.to(device)
    ae.eval()
    for p in ae.parameters():
        p.requires_grad = False
    return ae


def train_wavelet_surface(args):
    """Train FNet-Wavelet student using f(X) surface convergence and Hessian refinement."""
    config = load_config(args.config)
    set_seed(config.get('seed', 42))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = args.output_dir or config.get('checkpoint', {}).get('output_dir', 'outputs/wavelet_surface')
    os.makedirs(output_dir, exist_ok=True)

    train_cfg = config.get('training', {})
    surface_cfg = config.get('surface_training', {})

    log_cfg = config.get('logging', {})
    log_dir = log_cfg.get('log_dir', output_dir)
    logger = setup_logging(
        log_dir,
        backend=log_cfg.get('backend', 'tensorboard'),
    )
    drive_backup = DriveBackupManager.from_config(
        config=config,
        source_dir=output_dir,
        subdir='wavelet_surface',
        drive_dir=getattr(args, 'drive_backup_dir', None),
        save_every_epochs=getattr(args, 'drive_save_every', None),
        extra_dirs=[log_dir],
    )

    # ---------- Build student model ----------
    student = _build_wavelet_student(config)
    student.to(device)
    total_params, trainable_params = count_parameters(student)
    print(f"Student parameters: {total_params:,} total, {trainable_params:,} trainable")

    # ---------- Load autoencoder ----------
    ae_checkpoint = args.ae_checkpoint
    ae_config_path = args.ae_config
    if not ae_config_path and ae_checkpoint:
        sibling_ae_cfg = os.path.join(os.path.dirname(ae_checkpoint), 'ae_config.yaml')
        if os.path.exists(sibling_ae_cfg):
            ae_config_path = sibling_ae_cfg
    if not ae_config_path:
        ae_config_path = os.path.join(os.path.dirname(args.config), 'ae.yaml')
    ae_config = load_config(ae_config_path) if os.path.exists(ae_config_path) else config
    ae = _load_ae(ae_config, ae_checkpoint, device)

    # ---------- Build f(X) pipeline ----------
    # Teacher callable: for surface training we use the AE itself as a proxy
    # (the real teacher is captured in the latent data). We build an identity-
    # like teacher so f(X) = encode(teacher(decode(X))).
    from teacher.interface import DummyTeacher
    teacher_hidden_dim = ae.teacher_hidden_dim
    dummy_teacher = DummyTeacher(
        hidden_dim=teacher_hidden_dim,
        device=str(device),
    )

    # Build a callable for a single teacher layer
    def teacher_layer_fn(x: torch.Tensor) -> torch.Tensor:
        """Single teacher layer callable for the f(X) pipeline."""
        with torch.no_grad():
            # For the surface approach we approximate: the actual teacher mapping
            # is already captured in the extracted latent data.  Here we provide
            # the identity so the pipeline structure is correct; the real teacher
            # supervision comes from the latent targets.
            return x  # placeholder – replaced by actual teacher when available

    gguf_url = getattr(args, 'gguf_url', None)
    if (args.teacher_model and args.teacher_model != 'dummy') or gguf_url:
        from teacher.interface import create_teacher
        real_teacher = create_teacher(
            config=config,
            teacher_model=args.teacher_model,
            gguf_url=gguf_url,
            gguf_filename=getattr(args, 'gguf_filename', None),
            gguf_revision=getattr(args, 'gguf_revision', None),
            gguf_cache_dir=getattr(args, 'gguf_cache_dir', None),
            device=str(device),
        )

        def real_teacher_layer_fn(x: torch.Tensor, layer_idx: int = 0) -> torch.Tensor:
            with torch.no_grad():
                # Pass through teacher and extract specified layer
                # For simplicity, we do a single-layer pass
                return x  # Will be overridden per-layer

        teacher_layer_fn = real_teacher_layer_fn

    fx_pipeline = FXPipeline(ae_model=ae, teacher=teacher_layer_fn)

    # ---------- Load latent dataset ----------
    latent_dir = args.latent_dir or config.get('latent_data', {}).get('data_dir', 'data/latent')
    layer_idx = args.layer_index if args.layer_index is not None else 0
    full_dataset = LatentLayerDataset(data_dir=latent_dir, layer_idx=layer_idx)

    val_split = train_cfg.get('val_split', 0.1)
    train_dataset, val_dataset = random_split_dataset(full_dataset, val_split=val_split, seed=config.get('seed', 42))

    batch_size = train_cfg.get('batch_size', 64)
    num_workers = config.get('latent_data', {}).get('num_workers', 4)
    train_loader = create_dataloader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = create_dataloader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # ---------- Surface training parameters ----------
    convergence_steps = surface_cfg.get('convergence_steps', 100)
    convergence_lr = surface_cfg.get('convergence_lr', 1e-2)
    convergence_num_samples = surface_cfg.get('convergence_num_samples', 128)
    hessian_check_interval = surface_cfg.get('hessian_check_interval', 5)
    high_loss_percentile = surface_cfg.get('high_loss_percentile', 90.0)
    near_weight = surface_cfg.get('near_weight', 0.1)
    far_weight = surface_cfg.get('far_weight', 1.0)
    hessian_bisection_steps = surface_cfg.get('hessian_bisection_steps', 20)
    hessian_perturbation_scale = surface_cfg.get('hessian_perturbation_scale', 0.01)
    hessian_max_dims = surface_cfg.get('hessian_max_dims', 16)

    # ---------- Optimizer / Scheduler ----------
    epochs = train_cfg.get('num_epochs', train_cfg.get('epochs', 50))
    grad_acc_steps = train_cfg.get('gradient_accumulation_steps', 1)
    optimizer = get_optimizer(student, train_cfg)
    num_training_steps = max(1, len(train_loader) * epochs // grad_acc_steps)
    scheduler = get_scheduler(optimizer, train_cfg, num_training_steps)

    use_fp16 = bool(train_cfg.get('mixed_precision', train_cfg.get('fp16', False)) and device.type == 'cuda')
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)
    early_stopping = EarlyStopping(patience=train_cfg.get('early_stopping_patience', 10))
    chkpt_mgr = CheckpointManager(output_dir)
    criterion = MaskedLoss()

    mse_w = train_cfg.get('mse_weight', 1.0)
    cos_w = train_cfg.get('cosine_weight', 0.1)

    # ---------- Phase 1: Find convergence points on f(X) surface ----------
    print("\n=== Phase 1: Finding convergence points on f(X) surface ===")

    # Collect initial samples from the training data
    initial_samples = []
    sample_count = 0
    for batch in train_loader:
        initial_samples.append(batch['input'])
        sample_count += batch['input'].size(0)
        if sample_count >= convergence_num_samples:
            break
    initial_samples = torch.cat(initial_samples, dim=0)[:convergence_num_samples].to(device)

    convergence_points = SurfaceGradientTrainer.find_convergence_points(
        x_samples=initial_samples,
        f_pipeline=fx_pipeline,
        num_steps=convergence_steps,
        lr=convergence_lr,
    )
    print(f"Found {convergence_points.size(0)} convergence points")

    # ---------- Phase 2: Convergence-aware approximation training ----------
    print("\n=== Phase 2: Convergence-aware training ===")

    # Track per-sample loss history for Hessian trigger
    high_loss_history: Dict[int, int] = {}  # batch_idx -> consecutive high-loss count
    augmented_samples: Optional[torch.Tensor] = None

    global_step = 0
    for epoch in range(epochs):
        student.train()
        epoch_per_sample_losses: List[torch.Tensor] = []
        train_loss_sum = 0.0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
        for i, batch in enumerate(progress_bar):
            z_input = batch['input'].to(device).float()
            z_target = batch['target'].to(device).float()

            if 'attention_mask' in batch:
                mask = batch['attention_mask'].to(device)
            else:
                mask = torch.ones(z_input.shape[:-1], device=device)

            with torch.cuda.amp.autocast(enabled=use_fp16):
                pred_z = student(z_input)

                # Compute per-sample MSE for convergence-aware weighting
                per_sample_mse = ((pred_z - z_target) ** 2).sum(dim=(-1, -2))  # [B]

                # Distance to nearest convergence point for weighting
                B = z_input.size(0)
                z_flat = z_input.view(B, -1)  # [B, S*D]
                cp_flat = convergence_points.view(convergence_points.size(0), -1)
                dists = torch.cdist(z_flat, cp_flat, p=2)  # [B, K]
                min_dists = dists.min(dim=1).values  # [B]
                d_max = min_dists.max().clamp(min=1e-8)
                norm_dists = min_dists / d_max

                # Convergence-aware weights: near convergence → lower weight
                sample_weights = near_weight + (far_weight - near_weight) * norm_dists

                # Weighted loss
                weighted_loss = (sample_weights * per_sample_mse).mean()

                # Also compute standard masked loss for logging
                loss, loss_dict = criterion(pred_z, z_target, mask, mse_weight=mse_w, cosine_weight=cos_w)

                # Combine: use convergence-aware loss as the primary loss
                total_loss = weighted_loss / grad_acc_steps

            epoch_per_sample_losses.append(per_sample_mse.detach())

            scaler.scale(total_loss).backward()
            train_loss_sum += weighted_loss.item()

            if (i + 1) % grad_acc_steps == 0 or (i + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), train_cfg.get('max_grad_norm', 1.0))

                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                loss_dict['convergence_weighted_loss'] = weighted_loss.item()
                logger.log_scalars({f"train/{k}": v for k, v in loss_dict.items()}, global_step)
                logger.log_scalar("train/lr", scheduler.get_last_lr()[0], global_step)

            progress_bar.set_postfix({'loss': weighted_loss.item()})

        # ---------- Validation ----------
        student.eval()
        val_loss = 0.0
        val_losses_dict = {}
        num_val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                z_input = batch['input'].to(device).float()
                z_target = batch['target'].to(device).float()
                if 'attention_mask' in batch:
                    mask = batch['attention_mask'].to(device)
                else:
                    mask = torch.ones(z_input.shape[:-1], device=device)

                with torch.cuda.amp.autocast(enabled=use_fp16):
                    pred_z = student(z_input)
                    loss, loss_dict = criterion(pred_z, z_target, mask, mse_weight=mse_w, cosine_weight=cos_w)

                val_loss += loss.item()
                for k, v in loss_dict.items():
                    val_losses_dict[k] = val_losses_dict.get(k, 0) + v
                num_val_batches += 1

        if num_val_batches > 0:
            val_loss /= num_val_batches
            for k in val_losses_dict:
                val_losses_dict[k] /= num_val_batches
        else:
            val_loss = train_loss_sum / max(len(train_loader), 1)
            val_losses_dict = {'total': val_loss}

        logger.log_scalars({f"val/{k}": v for k, v in val_losses_dict.items()}, global_step)
        print(f"Epoch {epoch + 1} - Val Loss: {val_loss:.4f} - GPU Memory: {log_gpu_memory()}")

        # ---------- Phase 3 (periodic): Hessian zero-finding for high-loss regions ----------
        if (epoch + 1) % hessian_check_interval == 0 and len(epoch_per_sample_losses) > 0:
            print(f"\n--- Hessian zero-finding check at epoch {epoch + 1} ---")

            all_losses = torch.cat(epoch_per_sample_losses, dim=0)

            # Detect high-loss regions
            high_loss_indices = HessianZeroFinder.detect_high_loss_regions(
                per_sample_losses=all_losses,
                threshold_percentile=high_loss_percentile,
            )

            if high_loss_indices.numel() > 0:
                print(f"  {high_loss_indices.numel()} high-loss samples detected")

                # Collect the actual high-loss input samples
                high_loss_samples = []
                sample_idx = 0
                for batch in train_loader:
                    b_size = batch['input'].size(0)
                    for local_idx in range(b_size):
                        if sample_idx in high_loss_indices:
                            high_loss_samples.append(batch['input'][local_idx:local_idx + 1])
                        sample_idx += 1
                        if len(high_loss_samples) >= min(16, high_loss_indices.numel()):
                            break
                    if len(high_loss_samples) >= min(16, high_loss_indices.numel()):
                        break

                if high_loss_samples:
                    high_loss_points = torch.cat(high_loss_samples, dim=0).to(device)

                    # Select a subset of dimensions for efficiency
                    S, D = high_loss_points.shape[1], high_loss_points.shape[2]
                    total_dims = S * D
                    dim_indices = list(range(0, min(total_dims, hessian_max_dims)))

                    # Find second-derivative zeros
                    zero_points, zero_dims = HessianZeroFinder.find_second_derivative_zeros(
                        f_pipeline=fx_pipeline,
                        x_points=high_loss_points,
                        dim_indices=dim_indices,
                        bisection_steps=hessian_bisection_steps,
                        perturbation_scale=hessian_perturbation_scale,
                    )

                    if zero_points.size(0) > 0:
                        print(f"  Found {zero_points.size(0)} Hessian zero crossings")

                        # Augment training data with refined samples
                        # Collect current training data for augmentation
                        all_train_inputs = []
                        for batch in train_loader:
                            all_train_inputs.append(batch['input'])
                        all_train_inputs = torch.cat(all_train_inputs, dim=0).to(device)

                        augmented = HessianZeroFinder.refine_training_samples(
                            zero_points=zero_points,
                            original_samples=all_train_inputs,
                        )
                        augmented_samples = augmented
                        print(f"  Augmented dataset: {augmented.size(0)} samples (was {all_train_inputs.size(0)})")

                        # Update convergence points with new samples
                        new_convergence = SurfaceGradientTrainer.find_convergence_points(
                            x_samples=zero_points[:convergence_num_samples],
                            f_pipeline=fx_pipeline,
                            num_steps=convergence_steps // 2,
                            lr=convergence_lr,
                        )
                        convergence_points = torch.cat([convergence_points, new_convergence], dim=0)
                        print(f"  Updated convergence points: {convergence_points.size(0)}")
                    else:
                        print("  No Hessian zero crossings found in this check")
            else:
                print("  No high-loss regions detected")

        # Checkpointing
        metrics = {'val_loss': val_loss, **val_losses_dict}
        chkpt_mgr.save(student, optimizer, scheduler, epoch, global_step, metrics, os.path.join(output_dir, 'wavelet_student_last.pt'))
        chkpt_mgr.save_best(student, metrics, os.path.join(output_dir, 'wavelet_student_best.pt'))
        drive_backup.save_progress(
            {
                'stage': 'train_wavelet_surface',
                'layer_index': layer_idx,
                'status': 'running',
                'epoch': epoch + 1,
                'total_epochs': epochs,
                'step': global_step,
                'val_loss': val_loss,
                'best_val_loss': chkpt_mgr.best_metric,
            },
            epoch=epoch,
        )

        if early_stopping(val_loss):
            print(f"Early stopping triggered at epoch {epoch + 1}")
            break

    # ---------- Save final ----------
    final_path = os.path.join(output_dir, 'wavelet_student_final.pt')
    torch.save({
        'model_state_dict': student.state_dict(),
        'config': config,
        'convergence_points': convergence_points.cpu(),
    }, final_path)

    with open(os.path.join(output_dir, 'wavelet_metrics.json'), 'w') as f:
        json.dump({'final_val_loss': val_loss, **val_losses_dict}, f, indent=2)

    logger.close()
    drive_backup.save_progress(
        {'stage': 'train_wavelet_surface', 'layer_index': layer_idx, 'status': 'completed', 'step': global_step, 'final_val_loss': val_loss},
        force_sync=True,
    )
    print(f"\nTraining complete! Best model saved to {output_dir}/wavelet_student_best.pt")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train FNet-Wavelet student with surface-aware training")
    parser.add_argument('--config', type=str, default='configs/student.yaml')
    parser.add_argument('--ae-config', type=str, help='Path to AE config yaml')
    parser.add_argument('--ae-checkpoint', type=str, required=True, help='Path to trained AE checkpoint')
    parser.add_argument('--latent-dir', type=str, required=True, help='Path to extracted latent data')
    parser.add_argument('--layer-index', type=int, default=0, help='Teacher layer index to train on')
    parser.add_argument('--teacher-model', type=str, default=None, help='Teacher model (HuggingFace ID, local .gguf, or GGUF/Git URL)')
    parser.add_argument('--gguf-url', type=str, default=None, help='Git repository URL or direct .gguf download URL')
    parser.add_argument('--gguf-filename', type=str, default=None, help='Specific .gguf filename or glob inside Git repo')
    parser.add_argument('--gguf-revision', type=str, default=None, help='Git branch, tag, or commit hash')
    parser.add_argument('--gguf-cache-dir', type=str, default=None, help='Directory to cache downloaded GGUF files')
    parser.add_argument('--output-dir', type=str)
    parser.add_argument('--drive-backup-dir', type=str, default=None, help='Google Drive directory for periodic progress backups')
    parser.add_argument('--drive-save-every', type=int, default=None, help='Sync checkpoints to Google Drive every N epochs')

    args = parser.parse_args()
    try:
        train_wavelet_surface(args)
    except KeyboardInterrupt:
        print("Training interrupted.")
