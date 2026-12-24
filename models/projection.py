"""
Baseline projection models.
"""
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Dict, Any

from .autoencoder import AEConfig, MLPAutoencoder, LinearAutoencoder


@dataclass
class ProjectionConfig:
    teacher_hidden_dim: int = 4096
    student_dim: int = 256
    num_layers: int = 12


class LinearProjection(nn.Module):
    """Simple linear projection for Baseline 1."""
    def __init__(self, config: ProjectionConfig):
        super().__init__()
        self.config = config
        self.proj = nn.Linear(config.teacher_hidden_dim, config.student_dim)
        
    @property
    def teacher_hidden_dim(self) -> int:
        return self.config.teacher_hidden_dim
        
    @property
    def student_dim(self) -> int:
        return self.config.student_dim
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, S, teacher_hidden_dim]
        Returns:
            [B, S, student_dim]
        """
        assert x.size(-1) == self.teacher_hidden_dim
        out = self.proj(x)
        assert out.size(-1) == self.student_dim
        return out


class PerLayerAE(nn.Module):
    """Maintains separate AEs per layer for Baseline 2."""
    def __init__(self, config: ProjectionConfig, ae_config: AEConfig):
        super().__init__()
        self.config = config
        self.ae_config = ae_config
        
        self.encoders = nn.ModuleDict()
        for i in range(config.num_layers):
            if ae_config.ae_type == 'linear':
                ae = LinearAutoencoder(ae_config)
            elif ae_config.ae_type == 'mlp':
                ae = MLPAutoencoder(ae_config)
            else:
                raise ValueError(f"Unknown ae_type: {ae_config.ae_type}")
                
            self.encoders[str(i)] = ae.get_encoder()
            
    def forward(self, hidden_states: Dict[int, torch.Tensor]) -> Dict[int, torch.Tensor]:
        """
        Args:
            hidden_states: dict mapping layer index to tensor [B, S, teacher_hidden_dim]
        Returns:
            dict mapping layer index to tensor [B, S, student_dim]
        """
        projected = {}
        for layer_idx, x in hidden_states.items():
            assert x.size(-1) == self.config.teacher_hidden_dim
            encoder = self.encoders[str(layer_idx)]
            out = encoder(x)
            assert out.size(-1) == self.config.student_dim
            projected[layer_idx] = out
        return projected
