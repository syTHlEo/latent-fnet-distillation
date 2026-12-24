import torch
import torch.nn as nn
import math
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class MoEStudentConfig:
    latent_dim: int = 256
    # embed_dim controls the intermediate dimension of the MoE distillation.
    # Kept moderate (256 or 512) to avoid materializing huge per-token matrices.
    embed_dim: int = 256
    rnn_hidden_dim: int = 512
    rnn_num_layers: int = 2
    num_distillation_layers: int = 6


# ---------------------------------------------------------------------------
# NonLinearRNN — GRU-based replacement for the former MKM module
# ---------------------------------------------------------------------------

class NonLinearRNN(nn.Module):
    """Small-scale GRU-based RNN generating the B(x) transformation matrix.
    
    Input tokens at each sequence position are fed through the GRU,
    and the final hidden state (after a linear projection) is reshaped
    into the [embed_dim, embed_dim] matrix.
    """

    def __init__(self, input_dim: int, output_dim: int, config: MoEStudentConfig):
        super().__init__()
        self.rnn = nn.GRU(
            input_size=input_dim,
            hidden_size=config.rnn_hidden_dim,
            num_layers=config.rnn_num_layers,
            batch_first=True,
            dropout=0.0 if config.rnn_num_layers == 1 else 0.1,
        )
        self.proj = nn.Linear(config.rnn_hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, S, input_dim]
        Returns:
            [B, S, output_dim]
        """
        rnn_out, _ = self.rnn(x)       # [B, S, rnn_hidden_dim]
        return self.proj(rnn_out)       # [B, S, output_dim]


# ---------------------------------------------------------------------------
# Cross-layer weighted aggregation
# ---------------------------------------------------------------------------

class LearnableDecayAggregation(nn.Module):
    """Per-layer learnable weighted aggregation of all preceding layer outputs.
    
    For the n-th distillation layer, the effective input is:
        x_n = sum_{k=0}^{n-1}  w_{n,k} * output_k
    
    where  w_{n,k} = softmax( raw_logits_{n,:n} )[k]
    
    The raw logits are **initialised** so that more-recent layers have higher
    weight (exponential decay controlled by ``init_decay``), but they are
    fully learnable parameters so the network can adjust them during training.
    
    Each layer ``n`` has its *own* set of logits, meaning
    w_{n, k}  and  w_{m, k}  are independent — satisfying the requirement
    that the weight a given layer's output receives differs depending on
    which later layer is consuming it.
    """

    def __init__(self, num_layers: int, init_decay: float = 1.0):
        super().__init__()
        self.num_layers = num_layers
        # raw_logits[n, k] is the unnormalized logit for layer n consuming
        # the output of layer k.  Only entries k < n are semantically used.
        # We allocate a full [num_layers, num_layers] matrix for simplicity
        # and mask during forward.
        raw = torch.zeros(num_layers, num_layers)
        for n in range(num_layers):
            for k in range(n):
                # Distance from the consuming layer.  k closer to n ⇒ larger logit.
                distance = n - 1 - k          # 0 for the immediately-preceding layer
                raw[n, k] = -init_decay * distance
        self.raw_logits = nn.Parameter(raw)

    def get_weights(self, layer_idx: int) -> torch.Tensor:
        """Return normalised weights [layer_idx] over preceding layers.
        
        Returns:
            1-D tensor of length ``layer_idx`` (sums to 1).
        """
        logits = self.raw_logits[layer_idx, :layer_idx]   # [layer_idx]
        return torch.softmax(logits, dim=0)


# ---------------------------------------------------------------------------
# Single MoE distillation layer  (A(x) * B(x) * C(x) * x)
# ---------------------------------------------------------------------------

class MoEDistillationLayer(nn.Module):
    """Distills a teacher layer via the functional form:
    
        f(x) = A(x) · B(x) · C(x) · x
    
    where:
        x : latent vector input  [B, S, latent_dim]
        C(x): MLP  → matrix [embed_dim, latent_dim]
        B(x): NonLinearRNN → matrix [embed_dim, embed_dim]
        A(x): MLP  → matrix [latent_dim, embed_dim]
    """

    def __init__(self, config: MoEStudentConfig):
        super().__init__()
        self.config = config

        # C(x): simple MLP → [embed_dim * latent_dim]
        self.net_c = nn.Sequential(
            nn.Linear(config.latent_dim, config.latent_dim * 2),
            nn.GELU(),
            nn.Linear(config.latent_dim * 2, config.embed_dim * config.latent_dim),
        )

        # B(x): NonLinearRNN → [embed_dim * embed_dim]
        self.net_b = NonLinearRNN(
            input_dim=config.latent_dim,
            output_dim=config.embed_dim * config.embed_dim,
            config=config,
        )

        # A(x): simple MLP → [latent_dim * embed_dim]
        self.net_a = nn.Sequential(
            nn.Linear(config.latent_dim, config.latent_dim * 2),
            nn.GELU(),
            nn.Linear(config.latent_dim * 2, config.latent_dim * config.embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, S, latent_dim]
        Returns:
            [B, S, latent_dim]
        """
        B, S, L = x.shape
        E = self.config.embed_dim

        C_x = self.net_c(x).view(B, S, E, L)     # [B, S, E, L]
        B_x = self.net_b(x).view(B, S, E, E)     # [B, S, E, E]
        A_x = self.net_a(x).view(B, S, L, E)     # [B, S, L, E]

        # Efficient sequential matmul:  A(x) · B(x) · C(x) · x
        x_col = x.unsqueeze(-1)                    # [B, S, L, 1]
        v1 = torch.matmul(C_x, x_col)             # [B, S, E, 1]
        v2 = torch.matmul(B_x, v1)                # [B, S, E, 1]
        v3 = torch.matmul(A_x, v2)                # [B, S, L, 1]

        return v3.squeeze(-1)                      # [B, S, L]


# ---------------------------------------------------------------------------
# Full MoE Student  (stack of MoEDistillationLayers with cross-layer agg.)
# ---------------------------------------------------------------------------

class MoEStudent(nn.Module):
    """Full MoE-based student model.
    
    Stacks ``num_distillation_layers`` MoEDistillationLayers and connects
    them via ``LearnableDecayAggregation`` so that each layer's input is a
    learnable weighted sum of *all* preceding layer outputs (with
    exponentially-decaying initialisation favouring the most recent output).
    """

    def __init__(self, config: MoEStudentConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            [MoEDistillationLayer(config) for _ in range(config.num_distillation_layers)]
        )
        # +1 because layer 0's input is the raw input (index 0),
        # then layer outputs occupy indices 1 … num_distillation_layers.
        # The aggregation needs to cover consuming layers 1..N-1
        # (layer 0 always receives only the raw input).
        self.aggregation = LearnableDecayAggregation(
            num_layers=config.num_distillation_layers + 1,
            init_decay=1.0,
        )

    @property
    def latent_dim(self) -> int:
        return self.config.latent_dim

    def forward(
        self,
        x: torch.Tensor,
        return_all_layers: bool = False,
    ):
        """
        Args:
            x: [B, S, latent_dim]  — initial latent input (Z_0)
            return_all_layers: if True, return list of all layer outputs
        Returns:
            [B, S, latent_dim]  or  List[Tensor]
        """
        # outputs[0] = raw input  (layer 0 output in aggregation indexing)
        outputs: List[torch.Tensor] = [x]
        all_hidden = []

        for layer_idx, layer in enumerate(self.layers):
            agg_idx = layer_idx + 1          # index in LearnableDecayAggregation
            # Weighted sum of all previous outputs
            weights = self.aggregation.get_weights(agg_idx)  # [agg_idx]  = [layer_idx+1]
            layer_input = torch.zeros_like(x)
            for k, w in enumerate(weights):
                layer_input = layer_input + w * outputs[k]

            h = layer(layer_input)
            outputs.append(h)
            if return_all_layers:
                all_hidden.append(h)

        if return_all_layers:
            return all_hidden
        return outputs[-1]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
