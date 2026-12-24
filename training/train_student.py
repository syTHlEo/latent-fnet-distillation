import argparse
import gc
import os
import sys
import json
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch.utils.data import DataLoader
from tqdm import tqdm

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.fnet import FNetConfig, FNetStudent, SingleFNetLayer
from models.fnet_wavelet import FNetWaveletConfig, FNetWaveletStudent, FNetWaveletBlock, CrossLayerAggregation
from models.wavelet import WaveletConfig
from models.moe_student import MoEStudentConfig, MoEStudent, MoEDistillationLayer, LearnableDecayAggregation
from data.latent_dataset import LatentLayerDataset, LatentMultiLayerDataset, create_dataloader, random_split_dataset
from training.utils import (
    set_seed, setup_logging, load_config, count_parameters, log_gpu_memory,
    get_optimizer, get_scheduler, MaskedLoss, EarlyStopping, CheckpointManager,
    DriveBackupManager,
)


def _build_student_model(config):
    """Build full student model according to config's 'layer_type' field.
    
    Supported types:
        - 'fnet' (default): FNetStudent
        - 'fnet_wavelet': FNetWaveletStudent (FNet → Wavelet with cross-layer aggregation)
        - 'moe': MoEStudent
    """
    layer_type = config.get('layer_type', 'fnet')
    model_cfg = config.get('model', {})

    if layer_type == 'fnet_wavelet':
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
    elif layer_type == 'moe':
        moe_cfg = config.get('moe', {})
        moe_config = MoEStudentConfig(
            latent_dim=model_cfg.get('latent_dim', 256),
            embed_dim=moe_cfg.get('embed_dim', 256),
            rnn_hidden_dim=moe_cfg.get('rnn_hidden_dim', 512),
            rnn_num_layers=moe_cfg.get('rnn_num_layers', 2),
            num_distillation_layers=model_cfg.get('num_layers', 6),
        )
        return MoEStudent(moe_config)
    else:
        fnet_config = FNetConfig(
            latent_dim=model_cfg.get('latent_dim', 256),
            ffn_dim=model_cfg.get('ffn_dim', 1024),
            num_layers=model_cfg.get('num_layers', 12),
            dropout=model_cfg.get('dropout', 0.1),
            activation=model_cfg.get('activation', 'gelu'),
            layer_norm_type=model_cfg.get('layer_norm_type', 'pre'),
            fourier_type=model_cfg.get('fourier_type', 'fft_seq'),
            max_seq_len=model_cfg.get('max_seq_len', 512),
        )
        return FNetStudent(fnet_config)


def _build_single_student_layer(config) -> nn.Module:
    """Build one student layer matching `_build_student_model(config).layers[i]`."""
    layer_type = config.get('layer_type', 'fnet')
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
        return SingleFNetLayer(fnet_config).layer


def _build_aggregation_module(config, num_layers: int) -> Optional[nn.Module]:
    layer_type = config.get('layer_type', 'fnet')
    if layer_type == 'fnet_wavelet':
        init_decay = config.get('wavelet', {}).get('init_decay', 1.0)
        return CrossLayerAggregation(num_layers=num_layers + 1, init_decay=init_decay)
    if layer_type == 'moe':
        return LearnableDecayAggregation(num_layers=num_layers + 1, init_decay=1.0)
    return None


def _resolve_offload_dir(config, output_dir: str, args) -> str:
    explicit = getattr(args, 'offload_dir', None) or config.get('offload_dir')
    if explicit:
        os.makedirs(explicit, exist_ok=True)
        return explicit
    if os.path.isdir("/content/drive/MyDrive"):
        run_name = os.path.basename(os.path.abspath(output_dir)) or "student"
        path = os.path.join("/content/drive/MyDrive", "latent-fnet-distillation-offload", "student", run_name)
        os.makedirs(path, exist_ok=True)
        return path
    path = os.path.join(output_dir, "offload_layers")
    os.makedirs(path, exist_ok=True)
    return path


def _atomic_torch_save(obj, path: str) -> None:
    tmp_path = f"{path}.tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def _assemble_offloaded_student_state(offload_dir: str, num_layers: int, aggregation: Optional[nn.Module]) -> dict:
    """Assemble full student state_dict sequentially on CPU from offloaded layer files."""
    full_state = {}
    for l in range(num_layers):
        layer_path = os.path.join(offload_dir, f"layer_{l:02d}.pt")
        layer_sd = torch.load(layer_path, map_location='cpu')
        for k, v in layer_sd.items():
            full_state[f"layers.{l}.{k}"] = v
        del layer_sd
    if aggregation is not None:
        for k, v in aggregation.state_dict().items():
            full_state[f"aggregation.{k}"] = v.detach().cpu()
    return full_state


def _run_teacher_forced_step(model, batch, criterion, mse_w, cos_w, device, final_output_weight: float = 1.0):
    """Teacher-forced training step.
    
    Each layer receives the *teacher's* latent output from the previous
    layer as input (or weighted aggregation of teacher outputs if model has CrossLayerAggregation).
    The last layer's output is additionally matched directly against the teacher's final output.
    
    Args:
        batch: dict with 'input' (list of tensors per layer) and
               'target' (list of tensors per layer), optionally 'attention_mask'.
    Returns:
        total_loss, loss_dict
    """
    inputs_list = batch['input']    # list of [B, S, D] tensors, one per layer
    targets_list = batch['target']  # list of [B, S, D] tensors, one per layer
    num_layers = len(inputs_list)

    total_loss = torch.tensor(0.0, device=device)
    layer_losses = {}
    last_layer_loss = None
    last_layer_dict = None

    if hasattr(model, 'aggregation'):
        # Teacher outputs history: [Z_0, Z_1, ..., Z_L-1]
        teacher_outputs = [inputs_list[0].to(device).float()]
        for tgt in targets_list[:-1]:
            teacher_outputs.append(tgt.to(device).float())

        for l in range(num_layers):
            z_target = targets_list[l].to(device).float()
            agg_idx = l + 1
            weights = model.aggregation.get_weights(agg_idx)
            layer_input = torch.zeros_like(teacher_outputs[0])
            for k, w in enumerate(weights):
                layer_input = layer_input + w * teacher_outputs[k]

            pred_z = model.layers[l](layer_input)
            if 'attention_mask' in batch:
                mask = batch['attention_mask'][l].to(device)
            else:
                mask = torch.ones(layer_input.shape[:-1], device=device)

            loss, loss_dict = criterion(pred_z, z_target, mask, mse_weight=mse_w, cosine_weight=cos_w)
            total_loss = total_loss + loss
            for k, v in loss_dict.items():
                layer_losses[f"layer_{l}/{k}"] = v
            if l == num_layers - 1:
                last_layer_loss = loss
                last_layer_dict = loss_dict
    else:
        for l in range(num_layers):
            z_input = inputs_list[l].to(device).float()
            z_target = targets_list[l].to(device).float()

            if 'attention_mask' in batch:
                mask = batch['attention_mask'][l].to(device)
            else:
                mask = torch.ones(z_input.shape[:-1], device=device)

            pred_z = model.layers[l](z_input)
            loss, loss_dict = criterion(pred_z, z_target, mask, mse_weight=mse_w, cosine_weight=cos_w)

            total_loss = total_loss + loss
            for k, v in loss_dict.items():
                layer_losses[f"layer_{l}/{k}"] = v
            if l == num_layers - 1:
                last_layer_loss = loss
                last_layer_dict = loss_dict

    # Average over layers and explicitly match last layer output with teacher final output
    total_loss = total_loss / num_layers
    if final_output_weight > 0.0 and last_layer_loss is not None:
        total_loss = total_loss + final_output_weight * last_layer_loss
        for k, v in last_layer_dict.items():
            layer_losses[f"final_output/{k}"] = v
    layer_losses['total'] = total_loss.item()
    return total_loss, layer_losses


def _run_autoregressive_step(
    model,
    batch,
    criterion,
    mse_w,
    cos_w,
    device,
    final_output_weight: float = 1.0,
    use_checkpoint: bool = False,
):
    """Autoregressive training step.
    
    If model has CrossLayerAggregation (FNetWaveletStudent), full model forward
    is called with return_all_layers=True so each layer receives the weighted sum
    of all preceding student predictions, propagating gradients end-to-end.
    The last layer's output (the student model's final output) is explicitly
    matched against the teacher model's final output.
    
    Args:
        batch: same format as teacher-forced.
    Returns:
        total_loss, loss_dict
    """
    inputs_list = batch['input']
    targets_list = batch['target']
    num_layers = len(inputs_list)

    total_loss = torch.tensor(0.0, device=device)
    layer_losses = {}
    last_layer_loss = None
    last_layer_dict = None

    if hasattr(model, 'aggregation'):
        z_0 = inputs_list[0].to(device).float()
        if use_checkpoint and model.training:
            outputs = [z_0]
            all_preds = []
            for layer_idx, layer in enumerate(model.layers):
                agg_idx = layer_idx + 1
                weights = model.aggregation.get_weights(agg_idx)
                layer_input = torch.zeros_like(z_0)
                for k, w in enumerate(weights):
                    layer_input = layer_input + w * outputs[k]
                h = grad_checkpoint(layer, layer_input, use_reentrant=False)
                outputs.append(h)
                all_preds.append(h)
        else:
            # End-to-end forward across all layers with cross-layer aggregation
            all_preds = model(z_0, return_all_layers=True)

        for l in range(num_layers):
            z_target = targets_list[l].to(device).float()
            if 'attention_mask' in batch:
                mask = batch['attention_mask'][l].to(device)
            else:
                mask = torch.ones(z_0.shape[:-1], device=device)

            loss, loss_dict = criterion(all_preds[l], z_target, mask, mse_weight=mse_w, cosine_weight=cos_w)
            total_loss = total_loss + loss
            for k, v in loss_dict.items():
                layer_losses[f"layer_{l}/{k}"] = v
            if l == num_layers - 1:
                last_layer_loss = loss
                last_layer_dict = loss_dict
    else:
        # Start with the teacher's first input
        z_current = inputs_list[0].to(device).float()

        for l in range(num_layers):
            z_target = targets_list[l].to(device).float()

            if 'attention_mask' in batch:
                mask = batch['attention_mask'][l].to(device)
            else:
                mask = torch.ones(z_current.shape[:-1], device=device)

            pred_z = (
                grad_checkpoint(model.layers[l], z_current, use_reentrant=False)
                if (use_checkpoint and model.training)
                else model.layers[l](z_current)
            )
            loss, loss_dict = criterion(pred_z, z_target, mask, mse_weight=mse_w, cosine_weight=cos_w)

            total_loss = total_loss + loss
            for k, v in loss_dict.items():
                layer_losses[f"layer_{l}/{k}"] = v
            if l == num_layers - 1:
                last_layer_loss = loss
                last_layer_dict = loss_dict

            # Feed student's own prediction to the next layer
            z_current = pred_z

    total_loss = total_loss / num_layers
    if final_output_weight > 0.0 and last_layer_loss is not None:
        total_loss = total_loss + final_output_weight * last_layer_loss
        for k, v in last_layer_dict.items():
            layer_losses[f"final_output/{k}"] = v
    layer_losses['total'] = total_loss.item()
    return total_loss, layer_losses


def _train_student_teacher_forced_offloaded(
    args,
    config,
    output_dir: str,
    latent_dir: str,
    num_layers: int,
    detected_layers: int,
    device: torch.device,
    logger,
    drive_backup: DriveBackupManager,
):
    """Train student in teacher_forced mode keeping only the active layer in RAM and storing others on Drive."""
    train_cfg = config.get('training', {})
    offload_dir = _resolve_offload_dir(config, output_dir, args)
    print(f"[Offload] Active-layer-only RAM mode enabled (teacher_forced): {offload_dir}")

    aggregation = _build_aggregation_module(config, num_layers)
    if aggregation is not None:
        aggregation.to(device)

    # Initialize offloaded layer checkpoints one layer at a time
    for l in range(num_layers):
        layer_offload_path = os.path.join(offload_dir, f"layer_{l:02d}.pt")
        if os.path.exists(layer_offload_path) and not args.load_pretrained_layers:
            continue
        if not os.path.exists(layer_offload_path):
            layer_mod = _build_single_student_layer(config)
            if args.load_pretrained_layers:
                pretrained_path = os.path.join(args.load_pretrained_layers, f"layer_{l}_model.pt")
                if not os.path.exists(pretrained_path):
                    pretrained_path = os.path.join(args.load_pretrained_layers, f"layer_{l+1}_model.pt")
                if os.path.exists(pretrained_path):
                    ckpt = torch.load(pretrained_path, map_location='cpu')
                    state_dict = ckpt.get('model_state_dict', ckpt)
                    try:
                        layer_mod.load_state_dict(state_dict)
                        print(f"  Initialized offloaded layer {l} from {pretrained_path}")
                    except RuntimeError as e:
                        print(f"  Warning: Could not load layer {l}: {e}")
            _atomic_torch_save(layer_mod.state_dict(), layer_offload_path)
            del layer_mod
            gc.collect()

    epochs = train_cfg.get('num_epochs', train_cfg.get('epochs', 50))
    batch_size = train_cfg.get('batch_size', 64)
    num_workers = config.get('latent_data', {}).get('num_workers', 4)
    val_split = train_cfg.get('val_split', 0.1)
    grad_acc_steps = train_cfg.get('gradient_accumulation_steps', 1)
    use_fp16 = bool(train_cfg.get('mixed_precision', train_cfg.get('fp16', False)) and device.type == 'cuda')
    mse_w = train_cfg.get('mse_weight', 1.0)
    cos_w = train_cfg.get('cosine_weight', 0.1)
    final_out_w = train_cfg.get('final_output_weight', 1.0)
    max_grad_norm = train_cfg.get('max_grad_norm', 1.0)
    final_target_layer_idx = detected_layers - 1 if detected_layers > 0 else None

    criterion = MaskedLoss()
    early_stopping = EarlyStopping(patience=train_cfg.get('early_stopping_patience', 10))
    chkpt_mgr = CheckpointManager(output_dir)

    start_epoch = 0
    global_step = 0
    val_loss = 0.0
    val_losses_dict = {}
    last_ckpt_path = os.path.join(output_dir, 'student_last.pt')
    resume_path = getattr(args, 'resume', None) or config.get('checkpoint', {}).get('resume_from')
    if resume_path and os.path.exists(resume_path):
        ckpt = chkpt_mgr.load(resume_path)
        full_sd = ckpt.get('model_state_dict', ckpt)
        for l in range(num_layers):
            prefix = f"layers.{l}."
            l_sd = {k[len(prefix):]: v for k, v in full_sd.items() if k.startswith(prefix)}
            if l_sd:
                _atomic_torch_save(l_sd, os.path.join(offload_dir, f"layer_{l:02d}.pt"))
        if aggregation is not None:
            agg_sd = {k[len("aggregation."):]: v for k, v in full_sd.items() if k.startswith("aggregation.")}
            if agg_sd:
                aggregation.load_state_dict(agg_sd)
        start_epoch = ckpt.get('epoch', -1) + 1
        global_step = ckpt.get('step', 0)
        if isinstance(ckpt.get('metrics'), dict) and 'val_loss' in ckpt['metrics']:
            chkpt_mgr.best_metric = ckpt['metrics']['val_loss']
            early_stopping.best_loss = ckpt['metrics']['val_loss']
        print(f"Resumed offloaded student training from {resume_path} at epoch {start_epoch}, step {global_step}")

    agg_opt = get_optimizer(aggregation, train_cfg) if aggregation is not None else None
    epoch = start_epoch

    try:
        for epoch in range(start_epoch, epochs):
            epoch_val_sum = 0.0
            epoch_train_sum = 0.0
            val_losses_dict = {}

            for l in range(num_layers):
                # Load ONLY the active layer l into RAM/VRAM
                layer_mod = _build_single_student_layer(config)
                layer_offload_path = os.path.join(offload_dir, f"layer_{l:02d}.pt")
                layer_opt_path = os.path.join(offload_dir, f"layer_{l:02d}_opt.pt")
                layer_mod.load_state_dict(torch.load(layer_offload_path, map_location='cpu'))
                layer_mod.to(device)

                if aggregation is not None:
                    full_ds = LatentMultiLayerDataset(
                        data_dir=latent_dir,
                        num_layers=l + 1,
                        final_target_layer_idx=(final_target_layer_idx if l == num_layers - 1 else None),
                        offload_layers=True,
                    )
                else:
                    full_ds = LatentLayerDataset(
                        data_dir=latent_dir,
                        layer_idx=l,
                        target_layer_idx=(final_target_layer_idx if l == num_layers - 1 else None),
                        lazy_load=True,
                    )

                train_ds, val_ds = random_split_dataset(full_ds, val_split=val_split, seed=config.get('seed', 42))
                train_loader = create_dataloader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
                val_loader = create_dataloader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

                opt = get_optimizer(layer_mod, train_cfg)
                num_steps = max(1, len(train_loader) * epochs // grad_acc_steps)
                sched = get_scheduler(opt, train_cfg, num_steps)
                scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

                if os.path.exists(layer_opt_path):
                    opt_state = torch.load(layer_opt_path, map_location='cpu')
                    opt.load_state_dict(opt_state['optimizer'])
                    sched.load_state_dict(opt_state['scheduler'])
                    del opt_state

                layer_mod.train()
                if aggregation is not None:
                    aggregation.train()
                layer_weight = (1.0 / num_layers) + (final_out_w if l == num_layers - 1 else 0.0)
                layer_train_loss = 0.0

                progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Layer {l+1}/{num_layers}]")
                for i, batch in enumerate(progress_bar):
                    with torch.cuda.amp.autocast(enabled=use_fp16):
                        if aggregation is not None:
                            inputs_list = batch['input']
                            targets_list = batch['target']
                            teacher_outputs = [inputs_list[0].to(device).float()]
                            for tgt in targets_list[:-1]:
                                teacher_outputs.append(tgt.to(device).float())
                            z_target = targets_list[l].to(device).float()
                            weights = aggregation.get_weights(l + 1)
                            layer_input = torch.zeros_like(teacher_outputs[0])
                            for k, w in enumerate(weights):
                                layer_input = layer_input + w * teacher_outputs[k]
                            mask = batch['attention_mask'][l].to(device) if 'attention_mask' in batch else torch.ones(layer_input.shape[:-1], device=device)
                        else:
                            layer_input = batch['input'].to(device).float()
                            z_target = batch['target'].to(device).float()
                            mask = batch['attention_mask'].to(device) if 'attention_mask' in batch else torch.ones(layer_input.shape[:-1], device=device)

                        pred_z = layer_mod(layer_input)
                        loss, loss_dict = criterion(pred_z, z_target, mask, mse_weight=mse_w, cosine_weight=cos_w)
                        scaled_loss = (loss * layer_weight) / grad_acc_steps

                    scaler.scale(scaled_loss).backward()
                    layer_train_loss += loss.item()

                    if (i + 1) % grad_acc_steps == 0 or (i + 1) == len(train_loader):
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(layer_mod.parameters(), max_grad_norm)
                        scaler.step(opt)
                        if agg_opt is not None:
                            scaler.unscale_(agg_opt)
                            torch.nn.utils.clip_grad_norm_(aggregation.parameters(), max_grad_norm)
                            scaler.step(agg_opt)
                        scaler.update()
                        sched.step()
                        opt.zero_grad()
                        if agg_opt is not None:
                            agg_opt.zero_grad()
                        global_step += 1

                    progress_bar.set_postfix({'loss': loss.item()})

                epoch_train_sum += (layer_train_loss / max(len(train_loader), 1)) * layer_weight

                # Validate active layer
                layer_mod.eval()
                if aggregation is not None:
                    aggregation.eval()
                l_val_loss = 0.0
                n_val = 0
                with torch.no_grad():
                    for batch in val_loader:
                        with torch.cuda.amp.autocast(enabled=use_fp16):
                            if aggregation is not None:
                                inputs_list = batch['input']
                                targets_list = batch['target']
                                teacher_outputs = [inputs_list[0].to(device).float()]
                                for tgt in targets_list[:-1]:
                                    teacher_outputs.append(tgt.to(device).float())
                                z_target = targets_list[l].to(device).float()
                                weights = aggregation.get_weights(l + 1)
                                layer_input = torch.zeros_like(teacher_outputs[0])
                                for k, w in enumerate(weights):
                                    layer_input = layer_input + w * teacher_outputs[k]
                                mask = batch['attention_mask'][l].to(device) if 'attention_mask' in batch else torch.ones(layer_input.shape[:-1], device=device)
                            else:
                                layer_input = batch['input'].to(device).float()
                                z_target = batch['target'].to(device).float()
                                mask = batch['attention_mask'].to(device) if 'attention_mask' in batch else torch.ones(layer_input.shape[:-1], device=device)
                            pred_z = layer_mod(layer_input)
                            loss, loss_dict = criterion(pred_z, z_target, mask, mse_weight=mse_w, cosine_weight=cos_w)
                        l_val_loss += loss.item()
                        n_val += 1

                l_val_avg = (l_val_loss / n_val) if n_val > 0 else (layer_train_loss / max(len(train_loader), 1))
                val_losses_dict[f"layer_{l}/total"] = l_val_avg
                if l == num_layers - 1:
                    val_losses_dict["final_output/total"] = l_val_avg
                epoch_val_sum += l_val_avg * layer_weight

                # Save updated active layer back to Drive & immediately free RAM
                _atomic_torch_save(layer_mod.state_dict(), layer_offload_path)
                _atomic_torch_save({'optimizer': opt.state_dict(), 'scheduler': sched.state_dict()}, layer_opt_path)
                if isinstance(full_ds, LatentMultiLayerDataset):
                    for ds_l in full_ds.layers:
                        ds_l.unload()
                else:
                    full_ds.unload()
                del layer_mod, opt, sched, scaler, train_loader, val_loader, train_ds, val_ds, full_ds
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                gc.collect()

                if drive_backup.should_sync():
                    drive_backup.save_progress(
                        {
                            'stage': 'train_student_offloaded',
                            'mode': 'teacher_forced',
                            'status': 'running',
                            'epoch': epoch + 1,
                            'total_epochs': epochs,
                            'active_layer': l + 1,
                            'total_layers': num_layers,
                            'step': global_step,
                        },
                        force_sync=True,
                    )

            val_loss = epoch_val_sum
            val_losses_dict['total'] = val_loss
            logger.log_scalars({f"val/{k}": v for k, v in val_losses_dict.items()}, global_step)
            print(f"Epoch {epoch+1} (Offloaded) - Val Loss: {val_loss:.4f} - GPU Memory: {log_gpu_memory()}")

            full_state = _assemble_offloaded_student_state(offload_dir, num_layers, aggregation)
            metrics = {'val_loss': val_loss, **val_losses_dict}
            _atomic_torch_save(
                {'epoch': epoch, 'step': global_step, 'model_state_dict': full_state, 'metrics': metrics},
                last_ckpt_path,
            )
            if val_loss < chkpt_mgr.best_metric:
                chkpt_mgr.best_metric = val_loss
                _atomic_torch_save(
                    {'epoch': -1, 'step': -1, 'model_state_dict': full_state, 'metrics': metrics},
                    os.path.join(output_dir, 'student_full.pt'),
                )
            del full_state
            gc.collect()

            drive_backup.save_progress(
                {
                    'stage': 'train_student_offloaded',
                    'mode': 'teacher_forced',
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
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
    except KeyboardInterrupt:
        print("Offloaded student training interrupted. Saving current state to Google Drive...")
        full_state = _assemble_offloaded_student_state(offload_dir, num_layers, aggregation)
        _atomic_torch_save(
            {'epoch': epoch, 'step': global_step, 'model_state_dict': full_state, 'metrics': {'val_loss': val_loss, **val_losses_dict}},
            last_ckpt_path,
        )
        del full_state
        drive_backup.save_progress(
            {'stage': 'train_student_offloaded', 'mode': 'teacher_forced', 'status': 'interrupted', 'step': global_step, 'val_loss': val_loss},
            force_sync=True,
        )
        raise

    final_state = _assemble_offloaded_student_state(offload_dir, num_layers, aggregation)
    _atomic_torch_save({'model_state_dict': final_state, 'config': config, 'mode': 'teacher_forced'}, os.path.join(output_dir, 'student_final.pt'))
    del final_state
    with open(os.path.join(output_dir, 'student_metrics.json'), 'w') as f:
        json.dump({'final_val_loss': val_loss, 'mode': 'teacher_forced', **val_losses_dict}, f, indent=2)
    logger.close()
    drive_backup.save_progress(
        {'stage': 'train_student_offloaded', 'mode': 'teacher_forced', 'status': 'completed', 'step': global_step, 'final_val_loss': val_loss},
        force_sync=True,
    )
    print(f"Training complete! Best model saved to {output_dir}/student_full.pt")


def train_student(args):
    config = load_config(args.config)
    set_seed(config.get('seed', 42))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = args.output_dir or config.get('checkpoint', {}).get('output_dir', 'outputs/student')
    os.makedirs(output_dir, exist_ok=True)

    train_cfg = config.get('training', {})
    mode = args.mode or train_cfg.get('mode', 'teacher_forced')

    log_cfg = config.get('logging', {})
    log_dir = log_cfg.get('log_dir', output_dir)
    logger = setup_logging(
        log_dir,
        backend=log_cfg.get('backend', 'tensorboard'),
    )
    drive_backup = DriveBackupManager.from_config(
        config=config,
        source_dir=output_dir,
        subdir=getattr(args, 'drive_subdir', None) or 'student',
        drive_dir=getattr(args, 'drive_backup_dir', None),
        save_every_epochs=getattr(args, 'drive_save_every', None),
        extra_dirs=[log_dir],
    )

    # ---------- Build model ----------
    model_cfg = config.get('model', {})
    latent_dir = args.latent_dir or config.get('latent_data', {}).get('data_dir', 'data/latent')
    from data.storage import LatentStorage
    detected_layers = LatentStorage.get_num_layers(latent_dir)
    num_layers = getattr(args, 'num_layers', None) or (detected_layers if detected_layers > 0 else model_cfg.get('num_layers', 12))
    config = {**config, 'model': {**model_cfg, 'num_layers': num_layers}}

    offload_arg = getattr(args, 'offload_layers', None)
    offload_layers = bool(offload_arg if offload_arg is not None else config.get('offload_layers', False))

    if offload_layers and mode == 'teacher_forced':
        _train_student_teacher_forced_offloaded(
            args=args,
            config=config,
            output_dir=output_dir,
            latent_dir=latent_dir,
            num_layers=num_layers,
            detected_layers=detected_layers,
            device=device,
            logger=logger,
            drive_backup=drive_backup,
        )
        return

    model = _build_student_model(config)

    # Optionally load pretrained per-layer weights
    if args.load_pretrained_layers:
        print(f"Loading pretrained layers from {args.load_pretrained_layers}")
        for i in range(num_layers):
            layer_path = os.path.join(args.load_pretrained_layers, f"layer_{i}_model.pt")
            if not os.path.exists(layer_path):
                layer_path = os.path.join(args.load_pretrained_layers, f"layer_{i+1}_model.pt")
            if os.path.exists(layer_path):
                checkpoint = torch.load(layer_path, map_location='cpu')
                state_dict = checkpoint.get('model_state_dict', checkpoint)
                try:
                    model.layers[i].load_state_dict(state_dict)
                    print(f"  Loaded layer {i}")
                except RuntimeError as e:
                    print(f"  Warning: Could not load layer {i}: {e}")
            else:
                print(f"  Warning: Pretrained weights for layer {i} not found.")

    model.to(device)
    total_params, trainable_params = count_parameters(model)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    # ---------- Dataset ----------
    latent_dir = args.latent_dir or config.get('latent_data', {}).get('data_dir', 'data/latent')
    final_target_layer_idx = detected_layers - 1 if detected_layers > 0 else None
    full_dataset = LatentMultiLayerDataset(
        data_dir=latent_dir,
        num_layers=num_layers,
        final_target_layer_idx=final_target_layer_idx,
        offload_layers=offload_layers,
    )
    val_split = train_cfg.get('val_split', 0.1)
    train_dataset, val_dataset = random_split_dataset(full_dataset, val_split=val_split, seed=config.get('seed', 42))

    batch_size = train_cfg.get('batch_size', 64)
    num_workers = config.get('latent_data', {}).get('num_workers', 4)
    train_loader = create_dataloader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = create_dataloader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # ---------- Optimizer / Scheduler ----------
    epochs = train_cfg.get('num_epochs', train_cfg.get('epochs', 50))
    grad_acc_steps = train_cfg.get('gradient_accumulation_steps', 1)
    optimizer = get_optimizer(model, train_cfg)
    num_training_steps = max(1, len(train_loader) * epochs // grad_acc_steps)
    scheduler = get_scheduler(optimizer, train_cfg, num_training_steps)

    use_fp16 = bool(train_cfg.get('mixed_precision', train_cfg.get('fp16', False)) and device.type == 'cuda')
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)
    early_stopping = EarlyStopping(patience=train_cfg.get('early_stopping_patience', 10))
    chkpt_mgr = CheckpointManager(output_dir)

    criterion = MaskedLoss()
    mse_w = train_cfg.get('mse_weight', 1.0)
    cos_w = train_cfg.get('cosine_weight', 0.1)
    final_out_w = train_cfg.get('final_output_weight', 1.0)

    step_fn = _run_teacher_forced_step if mode == 'teacher_forced' else _run_autoregressive_step
    print(f"Training mode: {mode}  |  Final output weight: {final_out_w}")
    print(f"Epochs: {epochs}  |  Batch size: {batch_size}  |  Grad acc: {grad_acc_steps}")

    # ---------- Training Loop ----------
    start_epoch = 0
    global_step = 0
    val_loss = 0.0
    val_losses_dict = {}
    epoch = 0
    last_ckpt_path = os.path.join(output_dir, 'student_last.pt')
    resume_path = getattr(args, 'resume', None) or config.get('checkpoint', {}).get('resume_from')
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
        print(f"Resumed student training from {resume_path} at epoch {start_epoch}, step {global_step}")

    try:
        for epoch in range(start_epoch, epochs):
            model.train()
            train_loss_sum = 0.0

            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            for i, batch in enumerate(progress_bar):
                with torch.cuda.amp.autocast(enabled=use_fp16):
                    if mode == 'autoregressive':
                        loss, loss_dict = step_fn(
                            model,
                            batch,
                            criterion,
                            mse_w,
                            cos_w,
                            device,
                            final_output_weight=final_out_w,
                            use_checkpoint=offload_layers,
                        )
                    else:
                        loss, loss_dict = step_fn(model, batch, criterion, mse_w, cos_w, device, final_output_weight=final_out_w)
                    step_loss = loss / grad_acc_steps

                scaler.scale(step_loss).backward()
                train_loss_sum += loss_dict.get('total', loss.item())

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

                progress_bar.set_postfix({'loss': loss_dict.get('total', 0.0)})
                if drive_backup.should_sync():
                    chkpt_mgr.save(model, optimizer, scheduler, epoch, global_step, {'train_loss': loss_dict.get('total', 0.0)}, last_ckpt_path)
                    drive_backup.save_progress(
                        {'stage': 'train_student', 'mode': mode, 'status': 'running', 'epoch': epoch + 1, 'total_epochs': epochs, 'step': global_step},
                        force_sync=True,
                    )

            # ---------- Validation ----------
            model.eval()
            val_loss = 0.0
            val_losses_dict = {}
            num_val_batches = 0
            with torch.no_grad():
                for batch in val_loader:
                    with torch.cuda.amp.autocast(enabled=use_fp16):
                        loss, loss_dict = step_fn(model, batch, criterion, mse_w, cos_w, device, final_output_weight=final_out_w)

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
            print(f"Epoch {epoch+1} - Val Loss: {val_loss:.4f} - GPU Memory: {log_gpu_memory()}")

            # Checkpointing
            metrics = {'val_loss': val_loss, **val_losses_dict}
            chkpt_mgr.save(model, optimizer, scheduler, epoch, global_step, metrics, last_ckpt_path)
            chkpt_mgr.save_best(model, metrics, os.path.join(output_dir, 'student_full.pt'))
            drive_backup.save_progress(
                {
                    'stage': 'train_student',
                    'mode': mode,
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
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
    except KeyboardInterrupt:
        print("Student training interrupted. Saving current state to Google Drive...")
        chkpt_mgr.save(model, optimizer, scheduler, epoch, global_step, {'val_loss': val_loss, **val_losses_dict}, last_ckpt_path)
        drive_backup.save_progress(
            {'stage': 'train_student', 'mode': mode, 'status': 'interrupted', 'step': global_step, 'val_loss': val_loss},
            force_sync=True,
        )
        raise

    # ---------- Save final ----------
    final_path = os.path.join(output_dir, 'student_final.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'mode': mode,
    }, final_path)

    with open(os.path.join(output_dir, 'student_metrics.json'), 'w') as f:
        json.dump({'final_val_loss': val_loss, 'mode': mode, **val_losses_dict}, f, indent=2)

    logger.close()
    drive_backup.save_progress(
        {'stage': 'train_student', 'mode': mode, 'status': 'completed', 'step': global_step, 'final_val_loss': val_loss},
        force_sync=True,
    )
    print(f"Training complete!  Best model saved to {output_dir}/student_full.pt")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/student.yaml')
    parser.add_argument('--latent-dir', type=str, required=True)
    parser.add_argument('--mode', type=str, choices=['teacher_forced', 'autoregressive'])
    parser.add_argument('--output-dir', type=str)
    parser.add_argument('--resume', type=str)
    parser.add_argument('--load-pretrained-layers', type=str)
    parser.add_argument('--drive-backup-dir', type=str, default=None, help='Google Drive directory for periodic progress backups')
    parser.add_argument('--drive-save-every', type=int, default=None, help='Sync checkpoints to Google Drive every N epochs')
    parser.add_argument('--offload-layers', action='store_true', default=None, help='Keep only active layer in RAM and offload others to Drive/disk')
    parser.add_argument('--no-offload-layers', action='store_false', dest='offload_layers', help='Disable layer offloading')
    parser.add_argument('--offload-dir', type=str, default=None, help='Directory on Drive/disk to store offloaded layers')

    args = parser.parse_args(argv)
    try:
        train_student(args)
    except KeyboardInterrupt:
        print("Training interrupted.")


if __name__ == '__main__':
    main()
