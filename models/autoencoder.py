"""
Autoencoder for compressing teacher hidden states to latent space.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import List, Optional, Type
from abc import ABC, abstractmethod


@dataclass
class AEConfig:
    teacher_hidden_dim: int = 4096
    latent_dim: int = 256
    intermediate_dims: List[int] = field(default_factory=lambda: [1024])
    ae_type: str = 'mlp'  # 'linear' or 'mlp'
    activation: str = 'gelu'
    dropout: float = 0.0
    use_batch_norm: bool = False


class AELoss(nn.Module):
    """Loss function for autoencoder combining MSE and Cosine Similarity."""
    def __init__(self, mse_weight: float = 1.0, cosine_weight: float = 0.0):
        super().__init__()
        self.mse_weight = mse_weight
        self.cosine_weight = cosine_weight
        self.mse_loss = nn.MSELoss()
        
    def forward(self, reconstructed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            reconstructed: [B, S, teacher_hidden_dim]
            target: [B, S, teacher_hidden_dim]
        Returns:
            Scalar loss
        """
        assert reconstructed.shape == target.shape
        loss = 0.0
        if self.mse_weight > 0:
            loss = loss + self.mse_weight * self.mse_loss(reconstructed, target)
        if self.cosine_weight > 0:
            # Flatten B and S dims for cosine similarity computation
            rec_flat = reconstructed.view(-1, reconstructed.size(-1))
            tgt_flat = target.view(-1, target.size(-1))
            cos_sim = F.cosine_similarity(rec_flat, tgt_flat, dim=-1).mean()
            loss = loss + self.cosine_weight * (1.0 - cos_sim)
        return loss


class BaseAutoencoder(nn.Module, ABC):
    """Abstract base class for autoencoders."""
    def __init__(self, config: AEConfig):
        super().__init__()
        self.config = config

    @property
    def teacher_hidden_dim(self) -> int:
        return self.config.teacher_hidden_dim
        
    @property
    def latent_dim(self) -> int:
        return self.config.latent_dim

    @abstractmethod
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode teacher hidden states to latent space."""
        pass

    @abstractmethod
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent states back to teacher hidden dimension."""
        pass
        
    def get_encoder(self) -> nn.Module:
        """Returns the encoder module."""
        raise NotImplementedError
        
    def freeze_encoder(self):
        """Freeze encoder parameters."""
        for param in self.get_encoder().parameters():
            param.requires_grad = False
            
    def get_decoder(self) -> nn.Module:
        """Returns the decoder module."""
        raise NotImplementedError
            
    def freeze_decoder(self):
        """Freeze decoder parameters."""
        for param in self.get_decoder().parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, S, teacher_hidden_dim]
        Returns:
            [B, S, teacher_hidden_dim]
        """
        assert x.size(-1) == self.teacher_hidden_dim
        z = self.encode(x)
        assert z.size(-1) == self.latent_dim
        out = self.decode(z)
        assert out.size(-1) == self.teacher_hidden_dim
        return out
        
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LinearAutoencoder(BaseAutoencoder):
    """Single linear layer encoder/decoder."""
    def __init__(self, config: AEConfig):
        super().__init__(config)
        self.encoder = nn.Linear(config.teacher_hidden_dim, config.latent_dim)
        self.decoder = nn.Linear(config.latent_dim, config.teacher_hidden_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, S, teacher_hidden_dim]
        Returns:
            [B, S, latent_dim]
        """
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: [B, S, latent_dim]
        Returns:
            [B, S, teacher_hidden_dim]
        """
        return self.decoder(z)
        
    def get_encoder(self) -> nn.Module:
        return self.encoder
        
    def get_decoder(self) -> nn.Module:
        return self.decoder


def get_activation(name: str) -> nn.Module:
    if name.lower() == 'relu':
        return nn.ReLU()
    elif name.lower() == 'gelu':
        return nn.GELU()
    else:
        raise ValueError(f"Unsupported activation: {name}")


class MLPAutoencoder(BaseAutoencoder):
    """Multi-layer MLP encoder/decoder."""
    def __init__(self, config: AEConfig):
        super().__init__(config)
        
        # Build encoder
        enc_layers = []
        in_dim = config.teacher_hidden_dim
        for hidden_dim in config.intermediate_dims:
            enc_layers.append(nn.Linear(in_dim, hidden_dim))
            if config.use_batch_norm:
                enc_layers.append(nn.BatchNorm1d(hidden_dim))
            enc_layers.append(get_activation(config.activation))
            if config.dropout > 0:
                enc_layers.append(nn.Dropout(config.dropout))
            in_dim = hidden_dim
        enc_layers.append(nn.Linear(in_dim, config.latent_dim))
        self.encoder = nn.Sequential(*enc_layers)
        
        # Build decoder
        dec_layers = []
        in_dim = config.latent_dim
        for hidden_dim in reversed(config.intermediate_dims):
            dec_layers.append(nn.Linear(in_dim, hidden_dim))
            if config.use_batch_norm:
                dec_layers.append(nn.BatchNorm1d(hidden_dim))
            dec_layers.append(get_activation(config.activation))
            if config.dropout > 0:
                dec_layers.append(nn.Dropout(config.dropout))
            in_dim = hidden_dim
        dec_layers.append(nn.Linear(in_dim, config.teacher_hidden_dim))
        self.decoder = nn.Sequential(*dec_layers)
        
    def _apply_sequential_with_bn(self, module: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
        """Applies sequential module handling BatchNorm1d on 3D tensors."""
        for layer in module:
            if isinstance(layer, nn.BatchNorm1d):
                # BatchNorm1d expects [B, C, S], our x is [B, S, C]
                x = x.transpose(1, 2)
                x = layer(x)
                x = x.transpose(1, 2)
            else:
                x = layer(x)
        return x

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self._apply_sequential_with_bn(self.encoder, x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self._apply_sequential_with_bn(self.decoder, z)
        
    def get_encoder(self) -> nn.Module:
        return self.encoder
        
    def get_decoder(self) -> nn.Module:
        return self.decoder
