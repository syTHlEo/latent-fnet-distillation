"""Wavelet Network module for PyTorch.

Implements a dual wavelet basis architecture for token mixing in latent space:
  - **Primary bank**: Mexican Hat (Ricker) wavelets
  - **Auxiliary bank**: Gaussian 1st derivative wavelets
  - **Learnable gate**: sigmoid-based per-dimension blending

The architecture follows a structure analogous to FNet's Fourier mixing
but uses adaptive wavelet transforms with learnable translation, scale,
and gating parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ======================================================================== #
#  Configuration                                                           #
# ======================================================================== #


@dataclass
class WaveletConfig:
    """Configuration for the Wavelet Network.

    Attributes:
        latent_dim: Dimensionality of the latent representations.
        num_wavelets_primary: Number of Mexican Hat wavelet basis functions.
        num_wavelets_aux: Number of Gaussian 1st derivative basis functions.
        dropout: Dropout probability applied in the feed-forward network.
        ffn_dim: Hidden dimensionality of the position-wise feed-forward
            network.
        num_wavelets: Deprecated legacy parameter (auto-splits 3:1).
        wavelet_type: Deprecated legacy parameter.
    """

    latent_dim: int = 256
    num_wavelets_primary: int = 24
    num_wavelets_aux: int = 8
    dropout: float = 0.1
    ffn_dim: int = 1024
    num_wavelets: Optional[int] = None
    wavelet_type: Optional[str] = None

    def __post_init__(self):
        if self.num_wavelets is not None:
            self.num_wavelets_primary = max(1, int(self.num_wavelets * 0.75))
            self.num_wavelets_aux = max(1, self.num_wavelets - self.num_wavelets_primary)


# ======================================================================== #
#  Legacy single-wavelet basis (kept for checkpoint compatibility)         #
# ======================================================================== #


class WaveletBasis(nn.Module):
    """Legacy single-wavelet basis bank.

    Retained so that older checkpoints trained with a single wavelet type
    can still be loaded.  New code should use :class:`DualWaveletBasis`.
    """

    _SUPPORTED_WAVELETS = {"morlet", "mexican_hat", "shannon"}

    def __init__(
        self,
        num_wavelets: int = 32,
        wavelet_type: str = "morlet",
    ) -> None:
        super().__init__()
        if wavelet_type not in self._SUPPORTED_WAVELETS:
            raise ValueError(
                f"Unsupported wavelet_type '{wavelet_type}'. "
                f"Choose from {sorted(self._SUPPORTED_WAVELETS)}."
            )
        self.num_wavelets = num_wavelets
        self.wavelet_type = wavelet_type
        self.translation = nn.Parameter(torch.randn(num_wavelets))
        self.scale_raw = nn.Parameter(torch.ones(num_wavelets))

    # --- Mother wavelet implementations (static, reusable) ---------------

    @staticmethod
    def _morlet(t: Tensor) -> Tensor:
        r"""Morlet wavelet: ψ(t) = exp(-t²/2) · cos(5t)."""
        return torch.exp(-0.5 * t * t) * torch.cos(5.0 * t)

    @staticmethod
    def _mexican_hat(t: Tensor) -> Tensor:
        r"""Mexican-hat (Ricker) wavelet: ψ(t) = (1 - t²) · exp(-t²/2)."""
        return (1.0 - t * t) * torch.exp(-0.5 * t * t)

    @staticmethod
    def _shannon(t: Tensor) -> Tensor:
        r"""Approximate Shannon wavelet: ψ(t) = sinc(t/π) · cos(1.5·t)."""
        return torch.sinc(t / math.pi) * torch.cos(1.5 * t)

    @staticmethod
    def _gaussian_first_derivative(t: Tensor) -> Tensor:
        r"""Gaussian 1st derivative wavelet: ψ(t) = -t · exp(-t²/2)."""
        return -t * torch.exp(-0.5 * t * t)

    def _wavelet_fn(self, t: Tensor) -> Tensor:
        if self.wavelet_type == "morlet":
            return self._morlet(t)
        if self.wavelet_type == "mexican_hat":
            return self._mexican_hat(t)
        return self._shannon(t)

    def forward(self, x: Tensor) -> Tensor:
        scale = F.softplus(self.scale_raw)
        ndim = x.ndim
        view_shape = [1] * ndim + [self.num_wavelets]
        b = self.translation.view(view_shape)
        a = scale.view(view_shape)
        x_expanded = x.unsqueeze(-1)
        t = (x_expanded - b) / a
        psi = self._wavelet_fn(t)
        return psi.sum(dim=-1)


# ======================================================================== #
#  Dual Wavelet Basis (new default)                                        #
# ======================================================================== #


class DualWaveletBasis(nn.Module):
    """Dual wavelet basis bank with learnable gating.

    Combines a **primary** Mexican Hat wavelet bank and an **auxiliary**
    Gaussian 1st derivative wavelet bank via a per-dimension sigmoid gate:

        output = gate · primary_sum + (1 - gate) · aux_sum

    where:
        gate = σ(gate_logit)          — shape ``(latent_dim,)``
        primary_sum = Σ_i ψ_mh((x - b_i^p) / a_i^p)
        aux_sum     = Σ_j ψ_g1((x - b_j^a) / a_j^a)

    Mother wavelets:
        ψ_mh(t) = (1 - t²) · exp(-t²/2)      (Mexican Hat / Ricker)
        ψ_g1(t) = -t · exp(-t²/2)             (Gaussian 1st derivative)

    Args:
        num_wavelets_primary: Number of Mexican Hat basis functions.
        num_wavelets_aux: Number of Gaussian 1st derivative basis functions.
        latent_dim: Feature dimension for the per-dimension gate.
    """

    def __init__(
        self,
        num_wavelets_primary: int = 24,
        num_wavelets_aux: int = 8,
        latent_dim: int = 256,
    ) -> None:
        super().__init__()
        self.num_wavelets_primary = num_wavelets_primary
        self.num_wavelets_aux = num_wavelets_aux
        self.latent_dim = latent_dim

        # --- Primary bank (Mexican Hat) ---
        self.primary_translation = nn.Parameter(
            torch.randn(num_wavelets_primary)
        )
        self.primary_scale_raw = nn.Parameter(
            torch.ones(num_wavelets_primary)
        )

        # --- Auxiliary bank (Gaussian 1st derivative) ---
        self.aux_translation = nn.Parameter(torch.randn(num_wavelets_aux))
        self.aux_scale_raw = nn.Parameter(torch.ones(num_wavelets_aux))

        # --- Learnable gate: initialised so σ(logit) ≈ 0.7 ---
        # σ(0.847) ≈ 0.70 → ~70 % weight on primary (Mexican Hat)
        self.gate_logit = nn.Parameter(
            torch.full((latent_dim,), 0.847)
        )

    # ------------------------------------------------------------------
    # Wavelet functions
    # ------------------------------------------------------------------

    @staticmethod
    def _mexican_hat(t: Tensor) -> Tensor:
        r"""ψ_mh(t) = (1 - t²) · exp(-t²/2)."""
        return (1.0 - t * t) * torch.exp(-0.5 * t * t)

    @staticmethod
    def _gaussian_first_derivative(t: Tensor) -> Tensor:
        r"""ψ_g1(t) = -t · exp(-t²/2)."""
        return -t * torch.exp(-0.5 * t * t)

    # ------------------------------------------------------------------
    # Shared helper
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_bank(
        x: Tensor,
        translation: Tensor,
        scale_raw: Tensor,
        wavelet_fn,
    ) -> Tensor:
        """Evaluate a single wavelet bank and sum across the wavelet dim.

        Args:
            x: Input tensor of arbitrary shape.
            translation: Translation parameters ``(W,)``.
            scale_raw: Raw scale parameters ``(W,)`` (softplus-ed internally).
            wavelet_fn: Callable ``(Tensor) -> Tensor`` implementing ψ(t).

        Returns:
            Tensor of the same shape as *x*.
        """
        num_w = translation.size(0)
        scale = F.softplus(scale_raw)  # (W,)

        view_shape = [1] * x.ndim + [num_w]
        b = translation.view(view_shape)  # (..., W)
        a = scale.view(view_shape)        # (..., W)

        t = (x.unsqueeze(-1) - b) / a    # (..., W)
        psi = wavelet_fn(t)              # (..., W)
        return psi.sum(dim=-1)           # same shape as x

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: Tensor) -> Tensor:
        """Compute the gated dual-wavelet response.

        Args:
            x: Input tensor.  Its last dimension **must** equal
               ``latent_dim`` so that the per-dimension gate can be
               broadcast correctly.

        Returns:
            Tensor of the same shape as *x*.
        """
        # Primary (Mexican Hat)
        primary = self._apply_bank(
            x,
            self.primary_translation,
            self.primary_scale_raw,
            self._mexican_hat,
        )

        # Auxiliary (Gaussian 1st derivative)
        aux = self._apply_bank(
            x,
            self.aux_translation,
            self.aux_scale_raw,
            self._gaussian_first_derivative,
        )

        # Per-dimension gate  —  shape broadcastable to (..., latent_dim)
        gate = torch.sigmoid(self.gate_logit)  # (latent_dim,)

        return gate * primary + (1.0 - gate) * aux


# ======================================================================== #
#  Wavelet Layer                                                           #
# ======================================================================== #


class WaveletLayer(nn.Module):
    """Single Wavelet-mixing layer.

    Architecture (pre-norm with residual connections):

    1. **Token mixing** – a :class:`DualWaveletBasis` is applied after a
       learnable linear projection, blending Mexican Hat (primary) and
       Gaussian 1st derivative (auxiliary) responses via a learned gate.
    2. **Feed-forward network** – a two-layer MLP identical in spirit to
       the FFN used in FNet / Transformer blocks.

    Both sub-layers use pre-LayerNorm and residual connections::

        x = x + WaveletMix(LayerNorm(x))
        x = x + FFN(LayerNorm(x))

    Args:
        config: A :class:`WaveletConfig` instance.

    Shape:
        - Input:  ``(B, S, latent_dim)``
        - Output: ``(B, S, latent_dim)``
    """

    def __init__(self, config: WaveletConfig) -> None:
        super().__init__()
        self.config = config

        # --- Token mixing (dual wavelet) sub-layer ---
        self.norm1 = nn.LayerNorm(config.latent_dim)
        self.wavelet_basis = DualWaveletBasis(
            num_wavelets_primary=config.num_wavelets_primary,
            num_wavelets_aux=config.num_wavelets_aux,
            latent_dim=config.latent_dim,
        )
        # Linear projections around the wavelet mixing step.
        self.proj_in = nn.Linear(config.latent_dim, config.latent_dim)
        self.proj_out = nn.Linear(config.latent_dim, config.latent_dim)

        # --- Feed-forward sub-layer ---
        self.norm2 = nn.LayerNorm(config.latent_dim)
        self.ffn = nn.Sequential(
            nn.Linear(config.latent_dim, config.ffn_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ffn_dim, config.latent_dim),
            nn.Dropout(config.dropout),
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _wavelet_mix(self, x: Tensor) -> Tensor:
        """Apply dual-wavelet token mixing.

        Args:
            x: Input tensor of shape ``(B, S, D)``.

        Returns:
            Mixed tensor of shape ``(B, S, D)``.
        """
        x = self.proj_in(x)          # (B, S, D)
        x = self.wavelet_basis(x)    # (B, S, D)
        x = self.proj_out(x)         # (B, S, D)
        return x

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape ``(B, S, latent_dim)``.

        Returns:
            Output tensor of shape ``(B, S, latent_dim)``.
        """
        # --- Wavelet token-mixing sub-layer (pre-norm + residual) ---
        x = x + self._wavelet_mix(self.norm1(x))

        # --- FFN sub-layer (pre-norm + residual) ---
        x = x + self.ffn(self.norm2(x))

        return x
