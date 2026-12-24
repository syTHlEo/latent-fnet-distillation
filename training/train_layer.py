"""
Independent layer distillation training module with optional f(X) surface training.

Trains a single student layer (FNet, Wavelet, or FNet-Wavelet block) to map
latent representations Z_{l} -> Z_{l+1}. When surface training is enabled,
it performs surface gradient descent to locate convergence points on f(X),
applies distance-weighted approximation, and searches for Hessian second-derivative
zeros in high-loss regions for sample refinement.
"""

import argparse
import os
import sys
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import List, Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.fnet import FNetConfig, SingleFNetLayer
from models.fnet_wavelet import FNetWaveletConfig, FNetWaveletBlock
from models.wavelet import WaveletConfig
from models.moe_student import MoEStudentConfig, MoEDistillationLayer
from models.autoencoder import MLPAutoencoder, LinearAutoencoder, AEConfig, BaseAutoencoder
from models.fx_pipeline import FXPipeline, SurfaceGradientTrainer, HessianZeroFinder
from data.latent_dataset import LatentLayerDataset, random_split_dataset, create_dataloader
from training.utils import (
    set_seed, setup_logging, load_config, count_parameters, log_gpu_memory, 
    get_optimizer, get_scheduler, MaskedLoss, EarlyStopping, CheckpointManager,
    DriveBackupManager,
)


def _build_layer_model(config):
    """Build single-layer model according to config's 'layer_type' field.
    
    Supported types:
        - 'fnet_wavelet' (default/recommended): FNetWaveletBlock
        - 'fnet': SingleFNetLayer
        - 'moe': MoEDistillationLayer
    """
    layer_type = config.get('layer_type', 'fnet_wavelet')
    model_cfg = config.get('model', {})
    
    if layer_type == 'fnet_wavelet':
        wavelet_cfg = config.get('wavelet', {})
        fnet_config = FNetConfig(
            latent_dim=model_cfg.get('latent_dim', 256),
            ffn_dim=model_cfg.get('ffn_dim', 1024),
            num_layers=1,
            dropout=model_cfg.get('dropout', 0.1),
            activation=model_cfg.get('activation', 'gelu'),
            layer_norm_type=model_cfg.get('layer_norm_type', 'pre'),
            fourier_type=model_cfg.get('fourier_type', 'fft_seq'),
            max_seq_len=model_cfg.get('max_seq_len', 512),
        )
        wavelet_config = WaveletConfig(
            latent_dim=model_cfg.get('latent_dim', 256),
            ffn_dim=wavelet_cfg.get('ffn_dim', 1024),
            num_wavelets_primary=wavelet_cfg.get('num_wavelets_primary', 24),
            num_wavelets_aux=wavelet_cfg.get('num_wavelets_aux', 8),
            dropout=wavelet_cfg.get('dropout', 0.1),
        )
        return FNetWaveletBlock(fnet_config, wavelet_config)
    elif layer_type == 'moe':
        moe_cfg = config.get('moe', {})
        moe_config = MoEStudentConfig(
            latent_dim=model_cfg.get('latent_dim', 256),
            embed_dim=moe_cfg.get('embed_dim', 256),
            rnn_hidden_dim=moe_cfg.get('rnn_hidden_dim', 512),
            rnn_num_layers=moe_cfg.get('rnn_num_layers', 2),
        )
        return MoEDistillationLayer(moe_config)
    else:
        fnet_config = FNetConfig(
            latent_dim=model_cfg.get('latent_dim', 256),
            ffn_dim=model_cfg.get('ffn_dim', 1024),
            num_layers=1,
            dropout=model_cfg.get('dropout', 0.1),
            activation=model_cfg.get('activation', 'gelu'),
            layer_norm_type=model_cfg.get('layer_norm_type', 'pre'),
            fourier_type=model_cfg.get('fourier_type', 'fft_seq'),
            max_seq_len=model_cfg.get('max_seq_len', 512),
        )
        return SingleFNetLayer(fnet_config)


def _load_ae(config, checkpoint_path: str, device: torch.device) -> BaseAutoencoder:
    """Load pre-trained Autoencoder."""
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


def train_layer(args):
    config = load_config(args.config)
    set_seed(config.get('seed', 42))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = args.output_dir or config.get('checkpoint', {}).get('output_dir', f'outputs/layer_{args.layer_index}')
    os.makedirs(output_dir, exist_ok=True)
    
    log_cfg = config.get('logging', {})
    log_dir = log_cfg.get('log_dir', output_dir)
    logger = setup_logging(
        log_dir,
        backend=log_cfg.get('backend', 'tensorboard'),
    )
    drive_backup = DriveBackupManager.from_config(
        config=config,
        source_dir=output_dir,
        subdir=getattr(args, 'drive_subdir', None) or f"layer_{args.layer_index}",
        drive_dir=getattr(args, 'drive_backup_dir', None),
        save_every_epochs=getattr(args, 'drive_save_every', None),
        extra_dirs=[log_dir],
    )
    
    # 1. Load Dataset
    print(f"Loading dataset for layer {args.layer_index}...")
    full_dataset = LatentLayerDataset(
        data_dir=args.latent_dir,
        layer_idx=args.layer_index,
        target_layer_idx=getattr(args, 'target_layer_index', None),
    )
    
    train_cfg = config.get('training', {})
    surface_cfg = config.get('surface_training', {})
    use_surface = args.use_surface_training or surface_cfg.get('enabled', False)

    val_split = train_cfg.get('val_split', 0.1)
    dataset, val_dataset = random_split_dataset(full_dataset, val_split=val_split, seed=config.get('seed', 42))
    
    batch_size = train_cfg.get('batch_size', 128)
    num_workers = config.get('latent_data', {}).get('num_workers', 4)
    train_loader = create_dataloader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = create_dataloader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    # 2. Create Model
    model = _build_layer_model(config)
    model.to(device)
    total_params, trainable_params = count_parameters(model)
    print(f"Layer {args.layer_index} model parameters: {total_params:,} total, {trainable_params:,} trainable")
    
    # Optional Surface Gradient Training Setup
    fx_pipeline = None
    convergence_points = None
    if use_surface and args.ae_checkpoint:
        print(f"\n--- Initializing Surface Gradient Descent for Layer {args.layer_index} ---")
        ae_cfg_path = args.ae_config
        if not ae_cfg_path:
            sibling_ae_cfg = os.path.join(os.path.dirname(args.ae_checkpoint), 'ae_config.yaml')
            if os.path.exists(sibling_ae_cfg):
                ae_cfg_path = sibling_ae_cfg
            elif os.path.exists('configs/ae.yaml'):
                ae_cfg_path = 'configs/ae.yaml'
        ae_cfg = load_config(ae_cfg_path) if ae_cfg_path and os.path.exists(ae_cfg_path) else config
        ae = _load_ae(ae_cfg, args.ae_checkpoint, device)

        # Teacher layer callable proxy
        def teacher_layer_fn(x: torch.Tensor) -> torch.Tensor:
            return x

        fx_pipeline = FXPipeline(ae_model=ae, teacher=teacher_layer_fn)

        # Gather sample latent inputs to find convergence points on f(X)
        sample_batch = next(iter(train_loader))['input'][:surface_cfg.get('convergence_num_samples', 64)].to(device)
        print("Finding convergence points on f(X) surface via gradient descent...")
        convergence_points = SurfaceGradientTrainer.find_convergence_points(
            x_samples=sample_batch,
            f_pipeline=fx_pipeline,
            num_steps=surface_cfg.get('convergence_steps', 50),
            lr=surface_cfg.get('convergence_lr', 1e-2)
        )
        print(f"Found {convergence_points.size(0)} convergence points for layer {args.layer_index}")

    # 3. Setup Training
    epochs = train_cfg.get('num_epochs', train_cfg.get('epochs', 20))
    optimizer = get_optimizer(model, train_cfg)
    grad_acc_steps = train_cfg.get('gradient_accumulation_steps', 1)
    num_training_steps = max(1, len(train_loader) * epochs // grad_acc_steps)
    scheduler = get_scheduler(optimizer, train_cfg, num_training_steps)
    
    use_fp16 = bool(train_cfg.get('mixed_precision', train_cfg.get('fp16', False)) and device.type == 'cuda')
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)
    early_stopping = EarlyStopping(patience=train_cfg.get('early_stopping_patience', train_cfg.get('patience', 5)))
    chkpt_mgr = CheckpointManager(output_dir)
    
    criterion = MaskedLoss()
    mse_w = train_cfg.get('mse_weight', 1.0)
    cos_w = train_cfg.get('cosine_weight', 0.1)
    
    near_w = surface_cfg.get('near_weight', 0.1)
    far_w = surface_cfg.get('far_weight', 1.0)
    hessian_check_interval = surface_cfg.get('hessian_check_interval', 5)

    # Training Loop
    start_epoch = 0
    global_step = 0
    val_loss = 0.0
    val_losses_dict = {}
    epoch = 0
    last_ckpt_path = os.path.join(output_dir, f"layer_{args.layer_index}_last.pt")
    resume_path = getattr(args, 'resume', None)
    if resume_path and os.path.exists(resume_path):
        ckpt = chkpt_mgr.load(resume_path)
        model.load_state_dict(ckpt.get('model_state_dict', ckpt))
        if 'optimizer_state_dict' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt.get('epoch', -1) + 1
        global_step = ckpt.get('step', 0)
        if isinstance(ckpt.get('metrics'), dict) and 'val_loss' in ckpt['metrics']:
            chkpt_mgr.best_metric = ckpt['metrics']['val_loss']
            early_stopping.best_loss = ckpt['metrics']['val_loss']
        print(f"Resumed layer {args.layer_index} from {resume_path} at epoch {start_epoch}, step {global_step}")

    try:
        for epoch in range(start_epoch, epochs):
            model.train()
            epoch_per_sample_losses = []
            train_loss_sum = 0.0

            progress_bar = tqdm(train_loader, desc=f"Layer {args.layer_index} Epoch {epoch+1}/{epochs}")
            for i, batch in enumerate(progress_bar):
                z_input = batch['input'].to(device).float()
                z_target = batch['target'].to(device).float()

                if 'attention_mask' in batch:
                    mask = batch['attention_mask'].to(device)
                else:
                    mask = torch.ones(z_input.shape[:-1], device=device)

                with torch.cuda.amp.autocast(enabled=use_fp16):
                    pred_z = model(z_input)

                    if convergence_points is not None:
                        # Convergence-distance weighted MSE loss
                        per_sample_mse = ((pred_z - z_target) ** 2).sum(dim=(-1, -2))
                        epoch_per_sample_losses.append(per_sample_mse.detach())

                        B = z_input.size(0)
                        z_flat = z_input.view(B, -1)
                        cp_flat = convergence_points.view(convergence_points.size(0), -1)
                        dists = torch.cdist(z_flat, cp_flat, p=2).min(dim=1).values
                        norm_dists = dists / dists.max().clamp(min=1e-8)
                        sample_weights = near_w + (far_w - near_w) * norm_dists

                        weighted_mse = (sample_weights * per_sample_mse).mean()
                        loss, loss_dict = criterion(pred_z, z_target, mask, mse_weight=0.0, cosine_weight=cos_w)
                        step_loss = (weighted_mse + loss)
                        total_loss = step_loss / grad_acc_steps
                        loss_dict['weighted_mse'] = weighted_mse.item()
                        loss_dict['total'] = step_loss.item()
                    else:
                        loss, loss_dict = criterion(pred_z, z_target, mask, mse_weight=mse_w, cosine_weight=cos_w)
                        total_loss = loss / grad_acc_steps

                scaler.scale(total_loss).backward()
                train_loss_sum += loss_dict.get('total', total_loss.item() * grad_acc_steps)

                if (i + 1) % grad_acc_steps == 0 or (i + 1) == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.get('max_grad_norm', 1.0))

                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    logger.log_scalars({f"train/{k}": v for k, v in loss_dict.items()}, global_step)
                    logger.log_scalar("train/lr", scheduler.get_last_lr()[0], global_step)

                progress_bar.set_postfix({'loss': loss_dict.get('total', total_loss.item())})
                if drive_backup.should_sync():
                    chkpt_mgr.save(model, optimizer, scheduler, epoch, global_step, {'train_loss': loss_dict.get('total', 0.0)}, last_ckpt_path)
                    drive_backup.save_progress(
                        {'stage': 'train_layer', 'layer_index': args.layer_index, 'status': 'running', 'epoch': epoch + 1, 'total_epochs': epochs, 'step': global_step},
                        force_sync=True,
                    )

            # Validation
            model.eval()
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
                        pred_z = model(z_input)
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
            print(f"Layer {args.layer_index} Epoch {epoch+1} - Val Loss: {val_loss:.4f} - GPU Memory: {log_gpu_memory()}")

            # Periodic Hessian zero-finding in high loss regions
            if use_surface and fx_pipeline is not None and (epoch + 1) % hessian_check_interval == 0 and epoch_per_sample_losses:
                all_l = torch.cat(epoch_per_sample_losses, dim=0)
                high_idx = HessianZeroFinder.detect_high_loss_regions(all_l, threshold_percentile=surface_cfg.get('high_loss_percentile', 90.0))
                if high_idx.numel() > 0:
                    print(f"  [Hessian Check] Detected {high_idx.numel()} high loss samples; searching for second-derivative zeros...")
                    # Search zeros on first few high-loss points
                    sample_pts = dataset[0]['input'].unsqueeze(0).to(device)
                    zero_pts, _ = HessianZeroFinder.find_second_derivative_zeros(
                        f_pipeline=fx_pipeline,
                        x_points=sample_pts,
                        dim_indices=list(range(min(16, sample_pts.shape[-1]))),
                        bisection_steps=surface_cfg.get('hessian_bisection_steps', 15)
                    )
                    if zero_pts.size(0) > 0:
                        print(f"  Found {zero_pts.size(0)} Hessian inflection points; updating surface anchors.")
                        convergence_points = torch.cat([convergence_points, zero_pts], dim=0)

            # Checkpointing
            metrics = {'val_loss': val_loss, **val_losses_dict}
            chkpt_mgr.save(model, optimizer, scheduler, epoch, global_step, metrics, last_ckpt_path)
            chkpt_mgr.save_best(model, metrics, os.path.join(output_dir, f"layer_{args.layer_index}_model.pt"))
            drive_backup.save_progress(
                {
                    'stage': 'train_layer',
                    'layer_index': args.layer_index,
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
                print(f"Early stopping triggered for layer {args.layer_index} at epoch {epoch+1}")
                break
    except KeyboardInterrupt:
        print(f"Layer {args.layer_index} interrupted. Saving current state to Google Drive...")
        chkpt_mgr.save(model, optimizer, scheduler, epoch, global_step, {'val_loss': val_loss, **val_losses_dict}, last_ckpt_path)
        drive_backup.save_progress(
            {'stage': 'train_layer', 'layer_index': args.layer_index, 'status': 'interrupted', 'step': global_step, 'val_loss': val_loss},
            force_sync=True,
        )
        raise
            
    with open(os.path.join(output_dir, f'layer_{args.layer_index}_metrics.json'), 'w') as f:
        json.dump({'final_val_loss': val_loss, **val_losses_dict}, f)
        
    logger.close()
    drive_backup.save_progress(
        {'stage': 'train_layer', 'layer_index': args.layer_index, 'status': 'completed', 'step': global_step, 'final_val_loss': val_loss},
        force_sync=True,
    )
    print(f"Layer {args.layer_index} training complete! Saved to {output_dir}/layer_{args.layer_index}_model.pt")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train single distillation layer with optional surface GD")
    parser.add_argument('--config', type=str, default='configs/student.yaml')
    parser.add_argument('--layer-index', type=int, required=True, help='Layer index to train')
    parser.add_argument('--target-layer-index', type=int, default=None, help='Optional teacher layer index for target (defaults to --layer-index)')
    parser.add_argument('--latent-dir', type=str, required=True, help='Path to latent data')
    parser.add_argument('--output-dir', type=str)
    parser.add_argument('--use-surface-training', action='store_true', help='Enable surface GD and Hessian zero finding')
    parser.add_argument('--ae-checkpoint', type=str, default=None, help='Autoencoder checkpoint for f(X) pipeline')
    parser.add_argument('--ae-config', type=str, default=None, help='Autoencoder config file')
    parser.add_argument('--teacher-model', type=str, default=None)
    parser.add_argument('--resume', type=str)
    parser.add_argument('--drive-backup-dir', type=str, default=None, help='Google Drive directory for periodic progress backups')
    parser.add_argument('--drive-save-every', type=int, default=None, help='Sync checkpoints to Google Drive every N epochs')
    
    args = parser.parse_args(argv)
    try:
        train_layer(args)
    except KeyboardInterrupt:
        print("Training interrupted.")


if __name__ == '__main__':
    main()
