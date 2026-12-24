"""Evaluation of single-layer FNet / MoE distillation quality."""
import os
import torch
import torch.nn.functional as F
from typing import Dict, Any, Optional
from data.latent_dataset import LatentLayerDataset, create_dataloader, random_split_dataset

def evaluate_single_layer(student_layer, layer_idx: int, data_dir: str, batch_size: int = 64, device: str = 'cuda') -> Dict[str, float]:
    """Evaluate single-layer student performance."""
    student_layer.eval()
    student_layer.to(device)
    
    dataset = LatentLayerDataset(data_dir, layer_idx)
    dataloader = create_dataloader(dataset, batch_size=batch_size, shuffle=False)
    
    total_mse = 0.0
    total_cosine = 0.0
    num_samples = 0
    
    with torch.no_grad():
        for batch in dataloader:
            # LatentLayerDataset returns {"input": ..., "target": ...}
            z_in = batch['input'].to(device).float()
            z_target = batch['target'].to(device).float()
            
            z_out = student_layer(z_in)
            
            z_out_flat = z_out.view(-1, z_out.size(-1))
            z_target_flat = z_target.view(-1, z_target.size(-1))
            
            mse = F.mse_loss(z_out_flat, z_target_flat, reduction='sum').item()
            cosine = F.cosine_similarity(z_out_flat, z_target_flat, dim=-1).sum().item()
            
            total_mse += mse
            total_cosine += cosine
            num_samples += z_out_flat.size(0)
            
    return {
        'mse': total_mse / max(num_samples, 1),
        'cosine_similarity': total_cosine / max(num_samples, 1)
    }

def evaluate_all_layers(
    student_layers_dir: str,
    data_dir: str,
    num_layers: int,
    batch_size: int = 64,
    device: str = 'cuda',
    config: Optional[Dict[str, Any]] = None,
) -> Dict[int, Dict[str, float]]:
    """Evaluate all trained layers and print formatted table."""
    from models.fnet import SingleFNetLayer, FNetConfig
    from models.fnet_wavelet import FNetWaveletBlock
    from models.wavelet import WaveletConfig
    from models.moe_student import MoEStudentConfig, MoEDistillationLayer
    from training.utils import load_config
    
    # Use provided config or attempt to load config if available
    if config is not None:
        config_dict = config
    else:
        config_path = os.path.join(student_layers_dir, "config.yaml")
        config_dict = load_config(config_path) if os.path.exists(config_path) else {}
        
    layer_type = config_dict.get('layer_type', 'fnet')
    model_cfg = config_dict.get('model', {})
    
    results = {}
    for l in range(num_layers):
        layer_path = os.path.join(student_layers_dir, f"layer_{l}_model.pt")
        if not os.path.exists(layer_path):
            # Also try the old naming convention
            layer_path = os.path.join(student_layers_dir, f"layer_{l}.pt")
            if not os.path.exists(layer_path):
                print(f"Skipping layer {l}, checkpoint not found.")
                continue
        
        if layer_type == 'fnet_wavelet':
            wavelet_cfg = config_dict.get('wavelet', {})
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
            student_layer = FNetWaveletBlock(fnet_config, wavelet_config)
        elif layer_type == 'moe':
            moe_cfg = config_dict.get('moe', {})
            moe_config = MoEStudentConfig(
                latent_dim=model_cfg.get('latent_dim', 256),
                embed_dim=moe_cfg.get('embed_dim', 256),
                rnn_hidden_dim=moe_cfg.get('rnn_hidden_dim', 512),
                rnn_num_layers=moe_cfg.get('rnn_num_layers', 2),
            )
            student_layer = MoEDistillationLayer(moe_config)
        else:
            fnet_config = FNetConfig(
                latent_dim=model_cfg.get('latent_dim', 256),
                ffn_dim=model_cfg.get('ffn_dim', 1024),
                num_layers=1,
                dropout=model_cfg.get('dropout', 0.1),
                activation=model_cfg.get('activation', 'gelu'),
                layer_norm_type=model_cfg.get('layer_norm_type', 'pre'),
                fourier_type=model_cfg.get('fourier_type', 'fft2d'),
                max_seq_len=model_cfg.get('max_seq_len', 512),
            )
            student_layer = SingleFNetLayer(fnet_config)
        
        checkpoint = torch.load(layer_path, map_location='cpu')
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        student_layer.load_state_dict(state_dict)
        
        metrics = evaluate_single_layer(student_layer, l, data_dir, batch_size, device)
        results[l] = metrics
        
    # Print formatted table
    print("Layer | MSE      | Cosine Sim")
    print("------+----------+-----------")
    for l in sorted(results.keys()):
        m = results[l]
        print(f"{l:<5} | {m['mse']:.4f}   | {m['cosine_similarity']:.4f}")
        
    return results
