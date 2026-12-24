import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple, Union

def _torch_load_cpu(path: str, mmap_mode: bool = False):
    """Load tensor/dict on CPU, optionally using mmap to keep inactive data on disk."""
    if mmap_mode:
        try:
            return torch.load(path, map_location='cpu', mmap=True)
        except (TypeError, RuntimeError):
            pass
    return torch.load(path, map_location='cpu')


class LatentLayerDataset(Dataset):
    """
    Dataset for loading latent representations for a single layer.
    Supports single file and sharded formats, with optional lazy/mmap offloading.
    """
    def __init__(
        self,
        data_dir: str,
        layer_idx: int,
        max_samples: Optional[int] = None,
        target_layer_idx: Optional[int] = None,
        lazy_load: bool = False,
    ):
        self.data_dir = data_dir
        self.layer_idx = layer_idx
        self.target_layer_idx = layer_idx if target_layer_idx is None else target_layer_idx
        self.layer_dir = os.path.join(data_dir, f"layer_{layer_idx:02d}")
        self.max_samples = max_samples
        self.lazy_load = lazy_load
        self._target_dataset = (
            LatentLayerDataset(data_dir, self.target_layer_idx, max_samples=max_samples, lazy_load=lazy_load)
            if self.target_layer_idx != self.layer_idx
            else None
        )
        
        if not os.path.exists(self.layer_dir):
            raise ValueError(f"Layer directory {self.layer_dir} does not exist.")
            
        metadata_path = os.path.join(self.layer_dir, "metadata.json")
        if not os.path.exists(metadata_path):
            raise ValueError(f"Metadata file {metadata_path} not found.")
            
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
            
        self.num_shards = self.metadata.get("num_shards", 0)
        self.total_samples = self.metadata.get("num_samples", 0)
        
        if self.max_samples is not None:
            self.total_samples = min(self.total_samples, self.max_samples)
            
        self.is_sharded = self.num_shards > 0
        self.inputs = None
        self.targets = None
        self.attention_mask = None
        self.cached_shard_idx = -1
        self.cached_inputs = None
        self.cached_targets = None
        self.cached_mask = None
        
        if not self.is_sharded:
            if not self.lazy_load:
                self._load_single_file()
        else:
            # Setup shard mapping
            self.samples_per_shard = self.metadata.get("samples_per_shard", [])
            if not self.samples_per_shard:
                raise ValueError("Sharded datasets require samples_per_shard in metadata.")
                
            self.shard_offsets = [0]
            for count in self.samples_per_shard[:-1]:
                self.shard_offsets.append(self.shard_offsets[-1] + count)

    def _load_single_file(self):
        if self.inputs is not None:
            return
        self.inputs = _torch_load_cpu(os.path.join(self.layer_dir, "inputs.pt"), mmap_mode=self.lazy_load)
        self.targets = _torch_load_cpu(os.path.join(self.layer_dir, "targets.pt"), mmap_mode=self.lazy_load)
        mask_path = os.path.join(self.layer_dir, "attention_mask.pt")
        if os.path.exists(mask_path):
            self.attention_mask = _torch_load_cpu(mask_path, mmap_mode=self.lazy_load)
        else:
            self.attention_mask = None

    def unload(self):
        """Release cached tensors from RAM so inactive layers remain only on disk/Drive."""
        self.inputs = None
        self.targets = None
        self.attention_mask = None
        self.cached_shard_idx = -1
        self.cached_inputs = None
        self.cached_targets = None
        self.cached_mask = None
        if self._target_dataset is not None:
            self._target_dataset.unload()

    def _load_shard(self, shard_idx: int):
        if shard_idx == self.cached_shard_idx:
            return
            
        self.cached_inputs = _torch_load_cpu(
            os.path.join(self.layer_dir, f"inputs_{shard_idx:04d}.pt"), mmap_mode=self.lazy_load
        )
        self.cached_targets = _torch_load_cpu(
            os.path.join(self.layer_dir, f"targets_{shard_idx:04d}.pt"), mmap_mode=self.lazy_load
        )
        
        mask_path = os.path.join(self.layer_dir, f"attention_mask_{shard_idx:04d}.pt")
        if os.path.exists(mask_path):
            self.cached_mask = _torch_load_cpu(mask_path, mmap_mode=self.lazy_load)
        else:
            self.cached_mask = None
            
        self.cached_shard_idx = shard_idx

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if idx < 0 or idx >= self.total_samples:
            raise IndexError("Index out of bounds")
            
        if not self.is_sharded:
            self._load_single_file()
            item = {
                "input": self.inputs[idx].clone() if self.lazy_load else self.inputs[idx],
                "target": (
                    self._target_dataset[idx]["target"]
                    if self._target_dataset is not None
                    else (self.targets[idx].clone() if self.lazy_load else self.targets[idx])
                ),
            }
            if self.attention_mask is not None:
                item["attention_mask"] = self.attention_mask[idx].clone() if self.lazy_load else self.attention_mask[idx]
            return item
            
        shard_idx = 0
        local_idx = idx
        for i, offset in enumerate(self.shard_offsets):
            if idx >= offset and (i == len(self.shard_offsets) - 1 or idx < self.shard_offsets[i+1]):
                shard_idx = i
                local_idx = idx - offset
                break
                
        self._load_shard(shard_idx)
        
        item = {
            "input": self.cached_inputs[local_idx].clone() if self.lazy_load else self.cached_inputs[local_idx],
            "target": (
                self._target_dataset[idx]["target"]
                if self._target_dataset is not None
                else (self.cached_targets[local_idx].clone() if self.lazy_load else self.cached_targets[local_idx])
            ),
        }
        if self.cached_mask is not None:
            item["attention_mask"] = self.cached_mask[local_idx].clone() if self.lazy_load else self.cached_mask[local_idx]
            
        return item


class LatentMultiLayerDataset(Dataset):
    """
    Wraps multiple LatentLayerDataset for sequential/full student training.
    """
    def __init__(
        self,
        data_dir: str,
        num_layers: int,
        max_samples: Optional[int] = None,
        final_target_layer_idx: Optional[int] = None,
        offload_layers: bool = False,
    ):
        self.offload_layers = offload_layers
        self.layers = []
        for i in range(num_layers):
            target_idx = final_target_layer_idx if (i == num_layers - 1 and final_target_layer_idx is not None) else None
            self.layers.append(
                LatentLayerDataset(
                    data_dir,
                    i,
                    max_samples,
                    target_layer_idx=target_idx,
                    lazy_load=offload_layers,
                )
            )
            
        if len(self.layers) > 0:
            self.total_samples = len(self.layers[0])
            for layer in self.layers:
                assert len(layer) == self.total_samples, "All layers must have same sample count"
        else:
            self.total_samples = 0

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, idx: int) -> Dict[str, List[torch.Tensor]]:
        inputs = []
        targets = []
        attention_masks = []
        
        for layer in self.layers:
            item = layer[idx]
            inputs.append(item["input"])
            targets.append(item["target"])
            if "attention_mask" in item:
                attention_masks.append(item["attention_mask"])
                
        result = {
            "input": inputs,
            "target": targets
        }
        if attention_masks:
            result["attention_mask"] = attention_masks
            
        return result


def create_dataloader(
    dataset: Dataset, 
    batch_size: int, 
    shuffle: bool = True, 
    num_workers: int = 4, 
    pin_memory: bool = True
) -> DataLoader:
    """Creates a DataLoader for latent datasets."""
    drop_last = bool(shuffle and len(dataset) >= batch_size)
    effective_workers = min(num_workers, os.cpu_count() or 0)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=effective_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=drop_last,
    )


def random_split_dataset(dataset: Dataset, val_split: float = 0.1, seed: int = 42) -> Tuple[Dataset, Dataset]:
    """Splits a dataset into training and validation sets."""
    total = len(dataset)
    val_size = int(total * val_split)
    train_size = total - val_size
    
    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.random_split(
        dataset, [train_size, val_size], generator=generator
    )
