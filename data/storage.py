import os
import json
import torch
from typing import Optional, Tuple

class LatentStorage:
    """
    Utility class for saving and loading latent representations to/from disk.
    Supports both single-file and sharded saving strategies.
    """
    
    @staticmethod
    def _create_layer_dir(output_dir: str, layer_idx: int) -> str:
        layer_dir = os.path.join(output_dir, f"layer_{layer_idx:02d}")
        os.makedirs(layer_dir, exist_ok=True)
        return layer_dir
        
    @staticmethod
    def _update_metadata(
        layer_dir: str, 
        num_samples: int, 
        seq_len: int, 
        latent_dim: int, 
        teacher_hidden_dim: Optional[int] = None,
        is_sharded: bool = False,
        shard_samples: Optional[int] = None
    ):
        metadata_path = os.path.join(layer_dir, "metadata.json")
        metadata = {}
        
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                
        metadata["seq_len"] = seq_len
        metadata["latent_dim"] = latent_dim
        if teacher_hidden_dim is not None:
            metadata["teacher_hidden_dim"] = teacher_hidden_dim
            
        if is_sharded:
            metadata["num_shards"] = metadata.get("num_shards", 0) + 1
            metadata["num_samples"] = metadata.get("num_samples", 0) + num_samples
            
            samples_per_shard = metadata.get("samples_per_shard", [])
            samples_per_shard.append(shard_samples if shard_samples is not None else num_samples)
            metadata["samples_per_shard"] = samples_per_shard
        else:
            metadata["num_shards"] = 0
            metadata["num_samples"] = num_samples
            
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

    @classmethod
    def save_layer_data(
        cls, 
        layer_idx: int, 
        inputs: torch.Tensor, 
        targets: torch.Tensor, 
        attention_mask: Optional[torch.Tensor], 
        output_dir: str
    ):
        """Saves full layer data into single files."""
        assert inputs.ndim == 3, f"Expected 3 dims, got {inputs.shape}"
        assert targets.ndim == 3, f"Expected 3 dims, got {targets.shape}"
        
        layer_dir = cls._create_layer_dir(output_dir, layer_idx)
        
        torch.save(inputs, os.path.join(layer_dir, "inputs.pt"))
        torch.save(targets, os.path.join(layer_dir, "targets.pt"))
        if attention_mask is not None:
            torch.save(attention_mask, os.path.join(layer_dir, "attention_mask.pt"))
            
        num_samples, seq_len, dim = inputs.shape
        cls._update_metadata(layer_dir, num_samples, seq_len, dim, is_sharded=False)

    @classmethod
    def save_layer_shard(
        cls, 
        layer_idx: int, 
        shard_idx: int, 
        inputs: torch.Tensor, 
        targets: torch.Tensor, 
        attention_mask: Optional[torch.Tensor], 
        output_dir: str
    ):
        """Saves a shard of layer data."""
        assert inputs.ndim == 3
        layer_dir = cls._create_layer_dir(output_dir, layer_idx)
        
        torch.save(inputs, os.path.join(layer_dir, f"inputs_{shard_idx:04d}.pt"))
        torch.save(targets, os.path.join(layer_dir, f"targets_{shard_idx:04d}.pt"))
        if attention_mask is not None:
            torch.save(attention_mask, os.path.join(layer_dir, f"attention_mask_{shard_idx:04d}.pt"))
            
        num_samples, seq_len, dim = inputs.shape
        cls._update_metadata(layer_dir, num_samples, seq_len, dim, is_sharded=True, shard_samples=num_samples)

    @classmethod
    def load_layer_data(cls, layer_idx: int, data_dir: str) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Loads full layer data."""
        layer_dir = os.path.join(data_dir, f"layer_{layer_idx:02d}")
        
        inputs = torch.load(os.path.join(layer_dir, "inputs.pt"), map_location='cpu')
        targets = torch.load(os.path.join(layer_dir, "targets.pt"), map_location='cpu')
        
        mask_path = os.path.join(layer_dir, "attention_mask.pt")
        attention_mask = None
        if os.path.exists(mask_path):
            attention_mask = torch.load(mask_path, map_location='cpu')
            
        return inputs, targets, attention_mask

    @classmethod
    def load_layer_shard(cls, layer_idx: int, shard_idx: int, data_dir: str) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Loads a specific layer shard."""
        layer_dir = os.path.join(data_dir, f"layer_{layer_idx:02d}")
        
        inputs = torch.load(os.path.join(layer_dir, f"inputs_{shard_idx:04d}.pt"), map_location='cpu')
        targets = torch.load(os.path.join(layer_dir, f"targets_{shard_idx:04d}.pt"), map_location='cpu')
        
        mask_path = os.path.join(layer_dir, f"attention_mask_{shard_idx:04d}.pt")
        attention_mask = None
        if os.path.exists(mask_path):
            attention_mask = torch.load(mask_path, map_location='cpu')
            
        return inputs, targets, attention_mask

    @classmethod
    def get_num_shards(cls, layer_idx: int, data_dir: str) -> int:
        """Counts the number of shards for a given layer."""
        layer_dir = os.path.join(data_dir, f"layer_{layer_idx:02d}")
        metadata_path = os.path.join(layer_dir, "metadata.json")
        
        if not os.path.exists(metadata_path):
            return 0
            
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
            
        return metadata.get("num_shards", 0)

    @classmethod
    def get_num_layers(cls, data_dir: str) -> int:
        """Counts the number of layers stored in the data directory."""
        if not os.path.exists(data_dir):
            return 0
            
        layer_dirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d)) and d.startswith("layer_")]
        return len(layer_dirs)
