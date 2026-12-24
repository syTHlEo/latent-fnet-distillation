"""
FNet-Wavelet composite student model.

Each composite layer is: FNet (Fourier mixing) → Wavelet Network.
The Wavelet Network uses a dual basis architecture:
  - Primary: Mexican Hat wavelets
  - Auxiliary: Gaussian 1st derivative wavelets
  - Learnable sigmoid gate for per-dimension blending

Layers are connected via learnable weighted aggregation so that layer n
receives a weighted sum of layers 0..n-1 as input.
"""
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import List, Optional, Union

from .fnet import FNetConfig, FNetLayer
from .wavelet import WaveletConfig, WaveletLayer


@dataclass
class FNetWaveletConfig:
    """Configuration for the FNet-Wavelet composite student."""
    latent_dim: int = 256
    num_layers: int = 6

    # FNet sub-layer config
    fnet_ffn_dim: int = 1024
    fnet_dropout: float = 0.1
    fnet_activation: str = 'gelu'
    fnet_layer_norm_type: str = 'pre'
    fourier_type: str = 'fft_seq'
    max_seq_len: int = 512

    # Wavelet sub-layer config
    wavelet_ffn_dim: int = 1024
    num_wavelets_primary: int = 24   # Mexican Hat
    num_wavelets_aux: int = 8        # Gaussian 1st derivative
    wavelet_dropout: float = 0.1
    num_wavelets: Optional[int] = None
    wavelet_type: Optional[str] = None

    # Aggregation config
    init_decay: float = 1.0  # Decay for weight initialisation

    def __post_init__(self):
        if self.num_wavelets is not None:
            self.num_wavelets_primary = max(1, int(self.num_wavelets * 0.75))
            self.num_wavelets_aux = max(1, self.num_wavelets - self.num_wavelets_primary)


class CrossLayerAggregation(nn.Module):
    """Learnable weighted aggregation of all preceding layer outputs.

    For layer n, the input is:
        x_n = sum_{k=0}^{n-1} w_{n,k} * output_k

    where w_{n,k} = softmax(raw_logits_{n,:n})[k]

    Each layer has its own independent set of logits, initialised with
    exponential decay favouring more recent outputs.
    """

    def __init__(self, num_layers: int, init_decay: float = 1.0):
        super().__init__()
        self.num_layers = num_layers
        # raw_logits[n, k]: unnormalized logit for layer n consuming output k
        raw = torch.zeros(num_layers, num_layers)
        for n in range(num_layers):
            for k in range(n):
                distance = n - 1 - k
                raw[n, k] = -init_decay * distance
        self.raw_logits = nn.Parameter(raw)

    def get_weights(self, layer_idx: int) -> torch.Tensor:
        """Return normalised weights for layer_idx over preceding outputs.

        Returns:
            1-D tensor of length layer_idx (sums to 1).
        """
        logits = self.raw_logits[layer_idx, :layer_idx]
        return torch.softmax(logits, dim=0)


class FNetWaveletBlock(nn.Module):
    """A single composite block: FNet layer → Wavelet layer.

    Args:
        fnet_config: Configuration for the FNet sub-layer.
        wavelet_config: Configuration for the Wavelet sub-layer.
    """

    def __init__(self, fnet_config: FNetConfig, wavelet_config: WaveletConfig):
        super().__init__()
        self.fnet_layer = FNetLayer(fnet_config)
        self.wavelet_layer = WaveletLayer(wavelet_config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: FNet mixing → Wavelet mixing.

        Args:
            x: [B, S, latent_dim]
        Returns:
            [B, S, latent_dim]
        """
        x = self.fnet_layer(x)
        x = self.wavelet_layer(x)
        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SingleFNetWaveletLayer(nn.Module):
    """Single composite FNet-Wavelet layer for independent layer distillation."""

    def __init__(self, fnet_config: FNetConfig, wavelet_config: WaveletConfig):
        super().__init__()
        self.block = FNetWaveletBlock(fnet_config, wavelet_config)
        self.fnet_config = fnet_config
        self.wavelet_config = wavelet_config

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

    def count_parameters(self) -> int:
        return self.block.count_parameters()


class FNetWaveletStudent(nn.Module):
    """Full FNet-Wavelet student model.

    Architecture:
    - Each layer is FNet → Wavelet Network (FNetWaveletBlock)
      with dual basis (Mexican Hat primary + Gaussian 1st derivative aux)
    - Layer n receives weighted sum of outputs from layers 0 to n-1
      via CrossLayerAggregation
    - Layer 0 receives only the raw input (Z_0)

    Args:
        config: FNetWaveletConfig instance.
    """

    def __init__(self, config: FNetWaveletConfig):
        super().__init__()
        self.config = config

        # Build FNet and Wavelet configs
        fnet_config = FNetConfig(
            latent_dim=config.latent_dim,
            ffn_dim=config.fnet_ffn_dim,
            num_layers=1,
            dropout=config.fnet_dropout,
            activation=config.fnet_activation,
            layer_norm_type=config.fnet_layer_norm_type,
            fourier_type=config.fourier_type,
            max_seq_len=config.max_seq_len,
        )
        wavelet_config = WaveletConfig(
            latent_dim=config.latent_dim,
            ffn_dim=config.wavelet_ffn_dim,
            num_wavelets_primary=config.num_wavelets_primary,
            num_wavelets_aux=config.num_wavelets_aux,
            dropout=config.wavelet_dropout,
        )

        # Stack of FNet-Wavelet blocks
        self.layers = nn.ModuleList([
            FNetWaveletBlock(fnet_config, wavelet_config)
            for _ in range(config.num_layers)
        ])

        # Cross-layer aggregation: +1 because index 0 is the raw input
        self.aggregation = CrossLayerAggregation(
            num_layers=config.num_layers + 1,
            init_decay=config.init_decay,
        )

    @property
    def latent_dim(self) -> int:
        return self.config.latent_dim

    def forward(
        self,
        x: torch.Tensor,
        return_all_layers: bool = False,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """Forward pass.

        Args:
            x: [B, S, latent_dim] — initial latent input (Z_0)
            return_all_layers: if True, return list of all layer outputs
        Returns:
            [B, S, latent_dim] or List[Tensor]
        """
        assert x.size(-1) == self.config.latent_dim

        # outputs[0] = raw input
        outputs: List[torch.Tensor] = [x]
        all_hidden = []

        for layer_idx, layer in enumerate(self.layers):
            agg_idx = layer_idx + 1  # index in aggregation

            # Weighted sum of all previous outputs (layers 0 to layer_idx)
            weights = self.aggregation.get_weights(agg_idx)  # [agg_idx]
            layer_input = torch.zeros_like(x)
            for k, w in enumerate(weights):
                layer_input = layer_input + w * outputs[k]

            # Forward through FNet → Wavelet
            h = layer(layer_input)
            outputs.append(h)

            if return_all_layers:
                all_hidden.append(h)

        if return_all_layers:
            return all_hidden
        return outputs[-1]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
