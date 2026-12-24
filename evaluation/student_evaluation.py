"""Evaluation of the full student model and baselines."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Optional
from data.latent_dataset import LatentLayerDataset, LatentMultiLayerDataset, create_dataloader, random_split_dataset
from data.storage import LatentStorage
from models.projection import LinearProjection, PerLayerAE, ProjectionConfig
from models.autoencoder import AEConfig


def _load_layer_tensors(layer_idx: int, data_dir: str):
    """Load all (inputs, targets, mask) tensors for a layer, supporting single-file and sharded storage."""
    num_shards = LatentStorage.get_num_shards(layer_idx, data_dir)
    if num_shards > 0:
        inputs_list, targets_list, masks_list = [], [], []
        for s in range(num_shards):
            inp, tgt, m = LatentStorage.load_layer_shard(layer_idx, s, data_dir)
            inputs_list.append(inp)
            targets_list.append(tgt)
            if m is not None:
                masks_list.append(m)
        return (
            torch.cat(inputs_list, dim=0),
            torch.cat(targets_list, dim=0),
            torch.cat(masks_list, dim=0) if masks_list else None,
        )
    return LatentStorage.load_layer_data(layer_idx=layer_idx, data_dir=data_dir)


def evaluate_full_student(
    student_model,
    data_dir: str,
    num_layers: int,
    batch_size: int = 64,
    device: str = 'cuda',
) -> Dict[str, Any]:
    """Evaluate the full student model by chaining layers.
    
    Uses LatentStorage to load per-layer latent targets (each layer l stores
    inputs=Z_l and targets=Z_{l+1}) and compares against the student's output.
    """
    student_model.eval()
    student_model.to(device)

    total_num_layers = LatentStorage.get_num_layers(data_dir)
    if total_num_layers == 0:
        raise ValueError(
            f"No layer data found in {data_dir}. "
            "Run training/extract_latents.py first to extract teacher latent representations."
        )

    eval_layers = min(num_layers, total_num_layers)

    # Load layer 0 inputs (Z_0)
    z0_inputs, _, _ = _load_layer_tensors(layer_idx=0, data_dir=data_dir)
    total_samples = z0_inputs.shape[0]

    # Pre-load targets Z_{l+1} for each layer l (last student layer always targets teacher final output)
    layer_targets = [
        _load_layer_tensors(
            layer_idx=(total_num_layers - 1 if l == eval_layers - 1 else l),
            data_dir=data_dir,
        )[1]
        for l in range(eval_layers)
    ]

    per_layer_mse = [0.0] * eval_layers
    per_layer_cosine = [0.0] * eval_layers
    num_tokens = 0
    has_aggregation = hasattr(student_model, 'aggregation')

    with torch.no_grad():
        for start in range(0, total_samples, batch_size):
            end = min(start + batch_size, total_samples)
            z_current = z0_inputs[start:end].to(device).float()

            if has_aggregation:
                all_preds = student_model(z_current, return_all_layers=True)
                for l in range(eval_layers):
                    z_pred = all_preds[l]
                    z_target = layer_targets[l][start:end].to(device).float()
                    z_curr_flat = z_pred.reshape(-1, z_pred.size(-1))
                    z_tgt_flat = z_target.reshape(-1, z_target.size(-1))
                    per_layer_mse[l] += F.mse_loss(z_curr_flat, z_tgt_flat, reduction='sum').item()
                    per_layer_cosine[l] += F.cosine_similarity(z_curr_flat, z_tgt_flat, dim=-1).sum().item()
                num_tokens += z_curr_flat.size(0)
            else:
                for l in range(eval_layers):
                    z_target = layer_targets[l][start:end].to(device).float()
                    z_current = student_model.layers[l](z_current)

                    z_curr_flat = z_current.reshape(-1, z_current.size(-1))
                    z_tgt_flat = z_target.reshape(-1, z_target.size(-1))

                    per_layer_mse[l] += F.mse_loss(z_curr_flat, z_tgt_flat, reduction='sum').item()
                    per_layer_cosine[l] += F.cosine_similarity(z_curr_flat, z_tgt_flat, dim=-1).sum().item()

                num_tokens += z_curr_flat.size(0)

    if num_tokens == 0:
        return {'error': 'No samples processed'}

    avg_per_layer_mse = [v / num_tokens for v in per_layer_mse]
    avg_per_layer_cosine = [v / num_tokens for v in per_layer_cosine]

    return {
        'final_mse': avg_per_layer_mse[-1],
        'final_cosine': avg_per_layer_cosine[-1],
        'per_layer_mse': avg_per_layer_mse,
        'per_layer_cosine': avg_per_layer_cosine,
        'cumulative_error': avg_per_layer_mse,
    }


def evaluate_baselines(
    teacher,
    ae_encoder,
    data_dir: str,
    student_model,
    config: Dict[str, Any],
    dataloader,
) -> Dict[str, Any]:
    """Compare distillation quality against baselines.
    
    Baselines:
        1. Linear projection – single nn.Linear from teacher dim to student dim.
        2. Per-layer independent AEs – separate AE per layer.
        3. Proposed shared AE – the actual distillation student model.
    """
    device = next(student_model.parameters()).device
    teacher_hidden_dim = config.get('teacher_hidden_dim', 4096)
    student_dim = config.get('latent_dim', 256)
    num_layers = config.get('num_layers', 12)

    # ------- Baseline 1: Linear Projection -------
    proj_config = ProjectionConfig(
        teacher_hidden_dim=teacher_hidden_dim,
        student_dim=student_dim,
        num_layers=num_layers,
    )
    linear_proj = LinearProjection(proj_config).to(device)
    linear_proj.eval()

    # ------- Baseline 2: Per-layer AE -------
    ae_config = AEConfig(
        teacher_hidden_dim=teacher_hidden_dim,
        latent_dim=student_dim,
    )
    per_layer_ae = PerLayerAE(proj_config, ae_config).to(device)
    per_layer_ae.eval()

    # ------- Metrics accumulators -------
    results = {
        'baseline_linear': {'mse': 0.0, 'cosine': 0.0},
        'baseline_per_layer_ae': {'mse': 0.0, 'cosine': 0.0},
        'proposed_shared_ae': {'mse': 0.0, 'cosine': 0.0},
    }
    num_tokens = 0

    teacher.eval()
    student_model.eval()

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            # Get teacher hidden states for all layers
            hidden_states = teacher.get_hidden_states(input_ids, attention_mask)

            for l in range(min(num_layers, len(hidden_states))):
                H_l = hidden_states[l]  # [B, S, teacher_hidden_dim]

                # Baseline 1: Linear projection
                proj_out = linear_proj(H_l)
                z_teacher = ae_encoder(H_l)  # teacher's latent target

                b1_flat = proj_out.reshape(-1, proj_out.size(-1))
                zt_flat = z_teacher.reshape(-1, z_teacher.size(-1))

                results['baseline_linear']['mse'] += F.mse_loss(b1_flat, zt_flat, reduction='sum').item()
                results['baseline_linear']['cosine'] += F.cosine_similarity(b1_flat, zt_flat, dim=-1).sum().item()

                # Baseline 2: Per-layer AE
                per_ae_out = per_layer_ae.encoders[str(l)](H_l)
                b2_flat = per_ae_out.reshape(-1, per_ae_out.size(-1))
                results['baseline_per_layer_ae']['mse'] += F.mse_loss(b2_flat, zt_flat, reduction='sum').item()
                results['baseline_per_layer_ae']['cosine'] += F.cosine_similarity(b2_flat, zt_flat, dim=-1).sum().item()

                num_tokens += zt_flat.size(0)

            # Proposed: Full student chain
            z_0 = ae_encoder(hidden_states[0])
            all_layer_outputs = student_model(z_0, return_all_layers=True)

            for l in range(min(num_layers, len(hidden_states))):
                z_teacher = ae_encoder(hidden_states[l])
                z_student = all_layer_outputs[l] if l < len(all_layer_outputs) else all_layer_outputs[-1]

                zs_flat = z_student.reshape(-1, z_student.size(-1))
                zt_flat = z_teacher.reshape(-1, z_teacher.size(-1))

                results['proposed_shared_ae']['mse'] += F.mse_loss(zs_flat, zt_flat, reduction='sum').item()
                results['proposed_shared_ae']['cosine'] += F.cosine_similarity(zs_flat, zt_flat, dim=-1).sum().item()

    if num_tokens > 0:
        for key in results:
            results[key]['mse'] /= num_tokens
            results[key]['cosine'] /= num_tokens

    return results


def compare_training_modes(
    teacher_forced_student,
    autoregressive_student,
    data_dir: str,
    num_layers: int,
    batch_size: int = 64,
    device: str = 'cuda',
) -> Dict[str, Any]:
    """Compare teacher-forced vs autoregressive trained students.
    
    Both models are evaluated identically in autoregressive mode
    (chain their own outputs layer-by-layer) to see accumulated error.
    """
    def _eval_chained(model):
        model.eval()
        model.to(device)
        total_num_layers = LatentStorage.get_num_layers(data_dir)
        final_layer_idx = (total_num_layers - 1) if total_num_layers > 0 else (num_layers - 1)
        z0_inputs, _, _ = _load_layer_tensors(layer_idx=0, data_dir=data_dir)
        _, final_targets, _ = _load_layer_tensors(layer_idx=final_layer_idx, data_dir=data_dir)
        total_samples = z0_inputs.shape[0]
        total_mse = 0.0
        total_cosine = 0.0
        num_tokens = 0

        with torch.no_grad():
            for start in range(0, total_samples, batch_size):
                end = min(start + batch_size, total_samples)
                z_current = z0_inputs[start:end].to(device).float()

                if hasattr(model, 'aggregation'):
                    z_current = model(z_current)
                else:
                    for l in range(num_layers):
                        z_current = model.layers[l](z_current)

                # Compare final layer output with teacher's final layer target
                z_target = final_targets[start:end].to(device).float()

                z_c_flat = z_current.reshape(-1, z_current.size(-1))
                z_t_flat = z_target.reshape(-1, z_target.size(-1))

                total_mse += F.mse_loss(z_c_flat, z_t_flat, reduction='sum').item()
                total_cosine += F.cosine_similarity(z_c_flat, z_t_flat, dim=-1).sum().item()
                num_tokens += z_c_flat.size(0)

        if num_tokens == 0:
            return {'final_mse': float('inf'), 'final_cosine': 0.0}
        return {
            'final_mse': total_mse / num_tokens,
            'final_cosine': total_cosine / num_tokens,
        }

    return {
        'teacher_forced': _eval_chained(teacher_forced_student),
        'autoregressive': _eval_chained(autoregressive_student),
    }
