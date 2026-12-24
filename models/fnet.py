"""
FNet-based student model components.
"""
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Optional, List, Dict, Union


@dataclass
class FNetConfig:
    latent_dim: int = 256
    ffn_dim: int = 1024  # Default 4 * latent_dim
    num_layers: int = 6
    dropout: float = 0.1
    activation: str = 'gelu'
    layer_norm_type: str = 'pre'  # 'pre' or 'post'
    fourier_type: str = 'fft2d'  # 'fft2d' or 'fft_seq'
    max_seq_len: int = 512


class FourierMixing(nn.Module):
    """Fourier transform token mixing."""
    def __init__(self, config: FNetConfig):
        super().__init__()
        self.fourier_type = config.fourier_type
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, S, latent_dim]
        Returns:
            [B, S, latent_dim]
        """
        # cuFFT requires float32 for non-power-of-two sizes and half-precision safety
        x_fp32 = x.float()
        if self.fourier_type == 'fft2d':
            # Apply FFT along seq (dim=-2) and hidden (dim=-1) dims
            return torch.fft.fft2(x_fp32, dim=(-2, -1)).real.to(x.dtype)
        elif self.fourier_type == 'fft_seq':
            # Apply FFT only along seq dim (dim=-2)
            return torch.fft.fft(x_fp32, dim=-2).real.to(x.dtype)
        else:
            raise ValueError(f"Unknown fourier_type: {self.fourier_type}")


class FNetFeedForward(nn.Module):
    """FeedForward network for FNet."""
    def __init__(self, config: FNetConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.latent_dim, config.ffn_dim)
        if config.activation.lower() == 'gelu':
            self.activation = nn.GELU()
        elif config.activation.lower() == 'relu':
            self.activation = nn.ReLU()
        else:
            raise ValueError(f"Unknown activation: {config.activation}")
            
        self.dropout1 = nn.Dropout(config.dropout)
        self.fc2 = nn.Linear(config.ffn_dim, config.latent_dim)
        self.dropout2 = nn.Dropout(config.dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, S, latent_dim]
        Returns:
            [B, S, latent_dim]
        """
        out = self.fc1(x)
        out = self.activation(out)
        out = self.dropout1(out)
        out = self.fc2(out)
        out = self.dropout2(out)
        return out


class FNetLayer(nn.Module):
    """A single FNet layer."""
    def __init__(self, config: FNetConfig):
        super().__init__()
        self.config = config
        self.mixing = FourierMixing(config)
        self.ffn = FNetFeedForward(config)
        
        self.norm1 = nn.LayerNorm(config.latent_dim)
        self.norm2 = nn.LayerNorm(config.latent_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, S, latent_dim]
        Returns:
            [B, S, latent_dim]
        """
        assert x.size(-1) == self.config.latent_dim
        
        if self.config.layer_norm_type == 'pre':
            # Pre-norm
            residual = x
            x = self.norm1(x)
            x = self.mixing(x)
            x = x + residual
            
            residual = x
            x = self.norm2(x)
            x = self.ffn(x)
            x = x + residual
        else:
            # Post-norm
            residual = x
            x = self.mixing(x)
            x = self.norm1(x + residual)
            
            residual = x
            x = self.ffn(x)
            x = self.norm2(x + residual)
            
        assert x.size(-1) == self.config.latent_dim
        return x


class FNetStudent(nn.Module):
    """Full FNet student model (stack of FNet layers)."""
    def __init__(self, config: FNetConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([FNetLayer(config) for _ in range(config.num_layers)])
        
    @property
    def latent_dim(self) -> int:
        return self.config.latent_dim
        
    def forward(self, x: torch.Tensor, return_all_layers: bool = False) -> Union[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x: [B, S, latent_dim]
            return_all_layers: if True, returns a list of outputs for each layer
        Returns:
            [B, S, latent_dim] or List[torch.Tensor]
        """
        assert x.size(-1) == self.config.latent_dim
        
        all_hidden_states = []
        hidden_state = x
        
        for layer in self.layers:
            hidden_state = layer(hidden_state)
            if return_all_layers:
                all_hidden_states.append(hidden_state)
                
        if return_all_layers:
            return all_hidden_states
        return hidden_state
        
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SingleFNetLayer(nn.Module):
    """Wrapper for a single FNet layer for independent training."""
    def __init__(self, config: FNetConfig):
        super().__init__()
        self.layer = FNetLayer(config)
        self.config = config
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, S, latent_dim]
        Returns:
            [B, S, latent_dim]
        """
        assert x.size(-1) == self.config.latent_dim
        out = self.layer(x)
        assert out.size(-1) == self.config.latent_dim
        return out
        
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
