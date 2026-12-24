"""
Extraction module for latent representations from the teacher model.
"""
import logging
from typing import List, Tuple
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .interface import TeacherInterface

# Assuming data.storage exists in the project context
# If not, it will be injected later
try:
    from data.storage import LatentStorage
except ImportError:
    # Dummy placeholder just in case
    class LatentStorage:
        def __init__(self, output_dir, layer_idx, hidden_dim, seq_len):
            pass
        def save_batch(self, inputs, targets):
            pass

logger = logging.getLogger(__name__)

class RepresentationExtractor:
    def __init__(
        self, 
        teacher: TeacherInterface, 
        ae_encoder: nn.Module, 
        device: torch.device, 
        mixed_precision: bool = True
    ):
        self.teacher = teacher
        self.ae_encoder = ae_encoder
        self.device = device
        self.mixed_precision = mixed_precision
        
        self.ae_encoder.eval()
        self.ae_encoder.to(self.device)
        
    def extract_embedding_for_ae_training(self) -> torch.Tensor:
        """
        Returns embedding matrix for AutoEncoder training.
        Returns:
            torch.Tensor of shape [vocab_size, teacher_hidden_dim]
        """
        embeds = self.teacher.get_embedding_matrix()
        assert embeds.dim() == 2, f"Expected 2D embedding matrix, got {embeds.dim()}D"
        return embeds
        
    def extract_latents_from_batch(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Extract latent representations for all layers in a batch.
        Args:
            input_ids: [B, S]
            attention_mask: [B, S]
        Returns:
            latents: List of tensors [Z_0, Z_1, ..., Z_L], each [B, S, latent_dim]
            attention_mask: [B, S]
        """
        batch_size, seq_len = input_ids.shape
        
        with torch.no_grad():
            # 1. Get hidden states from teacher: [H_0, H_1, ..., H_L]
            hidden_states = self.teacher.get_hidden_states(input_ids, attention_mask)
            
            latents = []
            
            # 2. Apply AE encoder to each: [Z_0, Z_1, ..., Z_L]
            for h in hidden_states:
                # Move to AE device
                h = h.to(self.device)
                
                # Apply autocast if mixed_precision
                with torch.cuda.amp.autocast(enabled=self.mixed_precision):
                    z = self.ae_encoder(h)
                
                # Assert shapes
                assert z.shape[:2] == (batch_size, seq_len), f"Expected batch size {batch_size} and seq len {seq_len}, got {z.shape[:2]}"
                
                latents.append(z)
                
                # Delete h to free up memory
                del h
                
            # Clear CUDA cache if using GPU
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
                
            return latents, attention_mask.to(self.device)
            
    def extract_and_save_dataset(
        self, 
        dataloader: DataLoader, 
        output_dir: str, 
        shard_size: int = 1000
    ):
        """
        Extract latents and save dataset.
        """
        num_layers = self.teacher.get_num_layers()
        latent_dim = None # We will infer this from the first batch
        seq_len = None
        
        storages = {}
        
        logger.info(f"Starting extraction for {num_layers} layers...")
        
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Extracting latents")):
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            
            # Memory optimization: process batch
            latents, _ = self.extract_latents_from_batch(input_ids, attention_mask)
            
            if latent_dim is None:
                latent_dim = latents[0].shape[-1]
                seq_len = latents[0].shape[1]
                
                # Initialize storage for each layer
                for l in range(1, num_layers + 1):
                    storages[l] = LatentStorage(
                        output_dir=output_dir,
                        layer_idx=l,
                        hidden_dim=latent_dim,
                        seq_len=seq_len
                    )
            
            # 3. For each layer, create (Z_{l-1}, Z_l) pairs as (input, target)
            for l in range(1, num_layers + 1):
                # Move to CPU before accumulating
                z_in = latents[l-1].cpu()
                z_tgt = latents[l].cpu()
                
                # Save to disk
                storages[l].save_batch(z_in, z_tgt)
                
            # Cleanup
            del latents
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
                
            if (batch_idx + 1) % 100 == 0:
                if self.device.type == "cuda":
                    mem_allocated = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
                    logger.info(f"Batch {batch_idx+1}. GPU memory allocated: {mem_allocated:.2f} GB")
