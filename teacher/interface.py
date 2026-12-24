"""
Abstract interface and concrete implementations for teacher models.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
import gc
import hashlib
import math
import os
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gguf_downloader import (
    GGUFDownloadResult,
    find_gguf_shards,
    is_git_repo_url,
    is_remote_url,
    resolve_gguf_path,
)

logger = logging.getLogger(__name__)


class TeacherInterface(ABC):
    @abstractmethod
    def get_embedding_matrix(self) -> torch.Tensor:
        """Returns the embedding matrix [vocab_size, teacher_hidden_dim]"""
        ...
    
    @abstractmethod  
    def get_hidden_states(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> List[torch.Tensor]:
        """Returns hidden states for all layers.
        Returns list of tensors [H_0, H_1, ..., H_L]
        where H_0 is embedding output and H_l is layer l output.
        Each tensor has shape [B, S, teacher_hidden_dim]
        """
        ...
    
    @abstractmethod
    def get_num_layers(self) -> int:
        """Returns number of transformer layers (not counting embedding)"""
        ...
    
    @abstractmethod
    def get_hidden_dim(self) -> int:
        """Returns teacher hidden dimension"""
        ...
    
    @property
    @abstractmethod
    def device(self) -> torch.device:
        ...


class HuggingFaceTeacher(TeacherInterface):
    def __init__(self, model_name_or_path: str, torch_dtype: Optional[torch.dtype] = None, device: str = "cpu"):
        from transformers import AutoModelForCausalLM, AutoConfig
        
        self._device = torch.device(device)
        self.config = AutoConfig.from_pretrained(model_name_or_path)
        
        # Ensure model outputs hidden states
        self.config.output_hidden_states = True
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, 
            config=self.config,
            torch_dtype=torch_dtype if torch_dtype else torch.float32,
            low_cpu_mem_usage=True
        ).to(self._device)
        
        self.model.eval()
        
    def get_embedding_matrix(self) -> torch.Tensor:
        """Returns the embedding matrix [vocab_size, teacher_hidden_dim]"""
        with torch.no_grad():
            embeddings = self.model.get_input_embeddings().weight.detach()
            assert embeddings.dim() == 2
            return embeddings
            
    def get_hidden_states(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> List[torch.Tensor]:
        """Returns hidden states for all layers [H_0, H_1, ..., H_L]"""
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids.to(self.device),
                attention_mask=attention_mask.to(self.device),
                output_hidden_states=True
            )
            hidden_states = list(outputs.hidden_states)
            
            # Assert shapes
            batch_size, seq_len = input_ids.shape
            hidden_dim = self.get_hidden_dim()
            for hs in hidden_states:
                assert hs.shape == (batch_size, seq_len, hidden_dim)
                
            return hidden_states
            
    def get_num_layers(self) -> int:
        return self.config.num_hidden_layers
        
    def get_hidden_dim(self) -> int:
        return self.config.hidden_size
        
    @property
    def device(self) -> torch.device:
        return self._device


# ============================================================================ #
#  GGUF Dequantization and Pure-PyTorch Transformer Stack                      #
# ============================================================================ #


def _dequantize_q8_0(data: np.ndarray, shape: Tuple[int, ...]) -> torch.Tensor:
    """Dequantize GGML Q8_0 blocks into float32 tensor."""
    # Block size: 32 elements. Each block: 2 bytes fp16 (scale) + 32 bytes int8
    # Total block bytes: 34 bytes
    block_size = 32
    num_blocks = data.size // 34
    raw = data.reshape((num_blocks, 34))
    
    # Scales: first 2 bytes as float16
    scales = np.frombuffer(raw[:, :2].tobytes(), dtype=np.float16).astype(np.float32)
    # Quants: remaining 32 bytes as int8
    quants = raw[:, 2:].astype(np.int8).astype(np.float32)
    
    dequant = quants * scales[:, None]
    return torch.from_numpy(dequant.reshape(shape).astype(np.float32))


def _dequantize_q4_0(data: np.ndarray, shape: Tuple[int, ...]) -> torch.Tensor:
    """Dequantize GGML Q4_0 blocks into float32 tensor."""
    # Block size: 32 elements. Each block: 2 bytes fp16 (scale) + 16 bytes (32 nibbles)
    # Total block bytes: 18 bytes
    block_size = 32
    num_blocks = data.size // 18
    raw = data.reshape((num_blocks, 18))
    
    scales = np.frombuffer(raw[:, :2].tobytes(), dtype=np.float16).astype(np.float32)
    nibble_bytes = raw[:, 2:]
    
    low_nibbles = (nibble_bytes & 0x0F).astype(np.int8) - 8
    high_nibbles = ((nibble_bytes >> 4) & 0x0F).astype(np.int8) - 8
    
    # Interleave low and high nibbles
    combined = np.empty((num_blocks, block_size), dtype=np.float32)
    combined[:, 0::2] = low_nibbles.astype(np.float32)
    combined[:, 1::2] = high_nibbles.astype(np.float32)
    
    dequant = combined * scales[:, None]
    return torch.from_numpy(dequant.reshape(shape).astype(np.float32))


def _dequantize_tensor(tensor_data: np.ndarray, tensor_type: int, shape: Tuple[int, ...]) -> torch.Tensor:
    """Dequantize raw GGUF tensor data into float32 PyTorch tensor."""
    t_type = int(tensor_type)
    # GGML type constants: 0=F32, 1=F16, 2=Q4_0, 8=Q8_0, 30=BF16
    if t_type == 0:  # F32
        arr = tensor_data.view(np.float32).reshape(shape)
        return torch.from_numpy(arr.copy())
    elif t_type == 1:  # F16
        arr = tensor_data.view(np.float16).astype(np.float32).reshape(shape)
        return torch.from_numpy(arr.copy())
    elif t_type == 8:  # Q8_0
        return _dequantize_q8_0(tensor_data, shape)
    elif t_type == 2:  # Q4_0
        return _dequantize_q4_0(tensor_data, shape)
    elif t_type == 30:  # BF16
        raw_u16 = tensor_data.view(np.uint16).reshape(shape)
        # Shift 16 bits to become float32 upper bits
        u32 = raw_u16.astype(np.uint32) << 16
        arr = u32.view(np.float32)
        return torch.from_numpy(arr.copy())
    else:
        # Try gguf's built-in dequantizer (supports K-quants such as Q4_K, Q5_K, Q6_K, IQ*, etc.)
        try:
            import gguf
            if hasattr(gguf, "quants") and hasattr(gguf.quants, "dequantize"):
                dequant = gguf.quants.dequantize(tensor_data, tensor_type)
                return torch.from_numpy(np.array(dequant, dtype=np.float32).reshape(shape))
        except Exception:
            pass

        # Fallback for directly castable types
        try:
            return torch.from_numpy(tensor_data.astype(np.float32).reshape(shape))
        except Exception as e:
            raise NotImplementedError(
                f"Unsupported GGML tensor quantization type: {tensor_type}. "
                f"Supported types: F32 (0), F16 (1), Q4_0 (2), Q8_0 (8), BF16 (30), or types supported by gguf.quants."
            ) from e


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        variance = x_fp32.pow(2).mean(-1, keepdim=True)
        normed = (x_fp32 * torch.rsqrt(variance + self.eps)).to(x.dtype)
        return normed * self.weight


class _RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 4096, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x shape: [B, num_heads, S, head_dim]; cos/sin shape: [S, rope_dim]
    rope_dim = cos.shape[-1]
    cos_b = cos.to(dtype=x.dtype).unsqueeze(0).unsqueeze(1)  # [1, 1, S, rope_dim]
    sin_b = sin.to(dtype=x.dtype).unsqueeze(0).unsqueeze(1)  # [1, 1, S, rope_dim]
    if rope_dim < x.shape[-1]:
        x_rot = (x[..., :rope_dim] * cos_b) + (_rotate_half(x[..., :rope_dim]) * sin_b)
        return torch.cat((x_rot, x[..., rope_dim:]), dim=-1)
    return (x * cos_b) + (_rotate_half(x) * sin_b)


class _GGUFMoEFFN(nn.Module):
    """Sparse Mixture-of-Experts SwiGLU FFN reconstructed from GGUF expert tensors."""

    def __init__(
        self,
        hidden_dim: int,
        num_experts: int,
        num_experts_per_tok: int,
        expert_intermediate_dim: int,
        shared_intermediate_dim: Optional[int] = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = min(num_experts_per_tok, num_experts)

        self.router = nn.Linear(hidden_dim, num_experts, bias=False)
        self.gate_exps = nn.Parameter(torch.empty(num_experts, expert_intermediate_dim, hidden_dim))
        self.up_exps = nn.Parameter(torch.empty(num_experts, expert_intermediate_dim, hidden_dim))
        self.down_exps = nn.Parameter(torch.empty(num_experts, hidden_dim, expert_intermediate_dim))

        if shared_intermediate_dim and shared_intermediate_dim > 0:
            self.shared_gate = nn.Linear(hidden_dim, shared_intermediate_dim, bias=False)
            self.shared_up = nn.Linear(hidden_dim, shared_intermediate_dim, bias=False)
            self.shared_down = nn.Linear(shared_intermediate_dim, hidden_dim, bias=False)
        else:
            self.shared_gate = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        x_flat = x.view(-1, D)  # [N, D]
        logits = self.router(x_flat)  # [N, E]
        probs = F.softmax(logits.float(), dim=-1)
        topk_weights, topk_indices = torch.topk(probs, self.top_k, dim=-1)  # [N, K]
        topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)).to(x.dtype)

        out = torch.zeros_like(x_flat)
        for expert_idx in range(self.num_experts):
            token_mask = (topk_indices == expert_idx)  # [N, K]
            if not token_mask.any():
                continue
            token_ids, slot_ids = torch.where(token_mask)
            x_e = x_flat[token_ids]
            gate = F.silu(F.linear(x_e, self.gate_exps[expert_idx]))
            up = F.linear(x_e, self.up_exps[expert_idx])
            y_e = F.linear(gate * up, self.down_exps[expert_idx])
            w_e = topk_weights[token_ids, slot_ids].unsqueeze(-1)
            out.index_add_(0, token_ids, y_e * w_e)

        if self.shared_gate is not None:
            s_gate = F.silu(self.shared_gate(x_flat))
            s_up = self.shared_up(x_flat)
            out = out + self.shared_down(s_gate * s_up)

        return out.view(B, S, D)


class _GGUFTransformerLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        intermediate_dim: int,
        rms_norm_eps: float = 1e-5,
        qkv_bias: bool = False,
        use_qk_norm: bool = False,
        moe_ffn: Optional[_GGUFMoEFFN] = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.intermediate_dim = intermediate_dim
        self.num_kv_groups = max(1, num_heads // num_kv_heads)

        self.attn_norm = _RMSNorm(hidden_dim, eps=rms_norm_eps)
        self.ffn_norm = _RMSNorm(hidden_dim, eps=rms_norm_eps)

        self.q_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_dim, bias=False)

        self.q_norm = _RMSNorm(head_dim, eps=rms_norm_eps) if use_qk_norm else None
        self.k_norm = _RMSNorm(head_dim, eps=rms_norm_eps) if use_qk_norm else None

        self.moe_ffn = moe_ffn
        if moe_ffn is None:
            self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
            self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
            self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)
        else:
            self.gate_proj = None
            self.up_proj = None
            self.down_proj = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, _ = x.shape

        # Attention sublayer
        normed = self.attn_norm(x)
        q = self.q_proj(normed).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(normed).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(normed).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        q = _apply_rotary_pos_emb(q, cos, sin)
        k = _apply_rotary_pos_emb(k, cos, sin)

        # Expand KV if GQA
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Causal mask
        causal_mask = torch.triu(torch.full((S, S), float("-inf"), device=x.device, dtype=torch.float32), diagonal=1)
        scores = scores + causal_mask.unsqueeze(0).unsqueeze(1)

        if attention_mask is not None:
            # attention_mask: [B, S] -> [B, 1, 1, S]
            pad_mask = (1.0 - attention_mask.unsqueeze(1).unsqueeze(2).float()) * -10000.0
            scores = scores + pad_mask

        attn_weights = F.softmax(scores, dim=-1).to(v.dtype)
        attn_out = torch.matmul(attn_weights, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, self.num_heads * self.head_dim)
        x = x + self.o_proj(attn_out)

        # FFN sublayer (MoE or Dense SwiGLU)
        normed_ffn = self.ffn_norm(x)
        if self.moe_ffn is not None:
            x = x + self.moe_ffn(normed_ffn)
        else:
            gate = F.silu(self.gate_proj(normed_ffn))
            up = self.up_proj(normed_ffn)
            x = x + self.down_proj(gate * up)

        return x


class _GGUFTransformerStack(nn.Module):
    """PyTorch stack reconstructed from GGUF weights to evaluate per-layer hidden states."""
    def __init__(
        self,
        num_layers: int,
        hidden_dim: int,
        num_heads: int,
        num_kv_heads: int,
        intermediate_dim: int,
        vocab_size: int,
        rms_norm_eps: float = 1e-5,
        head_dim: Optional[int] = None,
        rope_base: float = 10000.0,
        rope_dim: Optional[int] = None,
        layers: Optional[nn.ModuleList] = None,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        resolved_head_dim = head_dim or (hidden_dim // num_heads)
        resolved_rope_dim = rope_dim or resolved_head_dim

        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.rope = _RotaryEmbedding(resolved_rope_dim, base=rope_base)
        self.layers = layers if layers is not None else nn.ModuleList([
            _GGUFTransformerLayer(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=resolved_head_dim,
                intermediate_dim=intermediate_dim,
                rms_norm_eps=rms_norm_eps,
            )
            for _ in range(num_layers)
        ])
        self.final_norm = _RMSNorm(hidden_dim, eps=rms_norm_eps)
        self.has_final_norm = True

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        B, S = input_ids.shape
        h = self.embedding(input_ids)
        cos, sin = self.rope(S, input_ids.device, dtype=h.dtype)

        hidden_states = [h]
        for idx, layer in enumerate(self.layers):
            h = layer(h, cos, sin, attention_mask=attention_mask)
            if idx == len(self.layers) - 1 and self.has_final_norm:
                hidden_states.append(self.final_norm(h))
            else:
                hidden_states.append(h)

        return hidden_states


# ============================================================================ #
#  GGUFTeacher Implementation                                                  #
# ============================================================================ #


class GGUFTeacher(TeacherInterface):
    """GGUF teacher model interface for layer-wise distillation.

    Follows a two-stage ``Download -> Execute`` pipeline:
    1. **Download**: Resolve ``gguf_path`` (Git repository URL, direct ``.gguf``
       URL, or local path) into a local ``.gguf`` file via
       :func:`teacher.gguf_downloader.resolve_gguf_path`.
    2. **Execute**: Parse and dequantize the GGUF weights via ``gguf`` into a
       modular PyTorch transformer stack to evaluate exact per-layer hidden
       states ``[H_0, H_1, ..., H_L]``.

    Args:
        gguf_path: Local path to a ``.gguf`` file/directory, a Git repository
            URL, or a direct HTTP(S) ``.gguf`` download URL.
        device: Device to run the PyTorch forward pass on ('cpu' or 'cuda').
        torch_dtype: Desired computation dtype (torch.float32 or torch.float16).
        gguf_filename: Optional ``.gguf`` filename or glob when downloading from
            a Git repository.
        gguf_revision: Optional Git branch, tag, or commit hash.
        cache_dir: Local directory for downloaded GGUF files.
        force_download: Re-download even if a cached file already exists.
    """

    def __init__(
        self,
        gguf_path: str,
        device: str = "cpu",
        torch_dtype: Optional[torch.dtype] = None,
        gguf_filename: Optional[str] = None,
        gguf_revision: Optional[str] = None,
        cache_dir: str = "checkpoints/gguf",
        force_download: bool = False,
        shard_paths: Optional[List[str]] = None,
        embedding_only: bool = False,
        offload_layers: bool = True,
        offload_dir: Optional[str] = None,
    ):
        self.gguf_source = gguf_path
        self._device = torch.device(device)
        self.torch_dtype = torch_dtype or torch.float32
        self.embedding_only = embedding_only
        self.offload_layers = bool(offload_layers)
        self._cache_dir = cache_dir
        self._offload_dir_arg = offload_dir
        self.offload_dir: Optional[str] = None
        self._cached_embedding: Optional[torch.Tensor] = None
        self.stack: Optional[_GGUFTransformerStack] = None
        self._tensors: Dict[str, Any] = {}
        self._readers: List[Any] = []
        self._rope: Optional[_RotaryEmbedding] = None
        self._has_final_norm: bool = True
        self._model_params_meta: Dict[str, Any] = {}

        # Stage 1: Download / resolve GGUF file locally
        logger.info(f"[Step 1/2] Resolving/downloading GGUF from: {gguf_path}")
        self.download_result: GGUFDownloadResult = resolve_gguf_path(
            source=gguf_path,
            cache_dir=cache_dir,
            filename=gguf_filename,
            revision=gguf_revision,
            force_download=force_download,
        )
        self.gguf_path = self.download_result.local_path
        self.repo_dir = self.download_result.repo_dir
        self.shard_paths = shard_paths or self.download_result.shard_paths or find_gguf_shards(self.gguf_path)

        # Stage 2: Load & prepare PyTorch stack for execution
        logger.info(
            f"[Step 2/2] Loading GGUF model ({len(self.shard_paths)} file(s)) for execution: {self.gguf_path}"
        )
        self._load_gguf_model()

    @classmethod
    def from_url(
        cls,
        gguf_url: str,
        device: str = "cpu",
        torch_dtype: Optional[torch.dtype] = None,
        gguf_filename: Optional[str] = None,
        gguf_revision: Optional[str] = None,
        cache_dir: str = "checkpoints/gguf",
        force_download: bool = False,
    ) -> "GGUFTeacher":
        """Download a GGUF model from *gguf_url* (Git or HTTP) and instantiate GGUFTeacher."""
        return cls(
            gguf_path=gguf_url,
            device=device,
            torch_dtype=torch_dtype,
            gguf_filename=gguf_filename,
            gguf_revision=gguf_revision,
            cache_dir=cache_dir,
            force_download=force_download,
        )

    @classmethod
    def from_config(
        cls,
        teacher_cfg: Dict[str, Any],
        device: str = "cpu",
        torch_dtype: Optional[torch.dtype] = None,
    ) -> "GGUFTeacher":
        """Download and execute a GGUF teacher configured in YAML/dict settings."""
        source = teacher_cfg.get("gguf_url") or teacher_cfg.get("checkpoint_path")
        return cls(
            gguf_path=source,
            device=device,
            torch_dtype=torch_dtype,
            gguf_filename=teacher_cfg.get("gguf_filename"),
            gguf_revision=teacher_cfg.get("gguf_revision"),
            cache_dir=teacher_cfg.get("gguf_cache_dir", "checkpoints/gguf"),
            force_download=bool(teacher_cfg.get("force_download", False)),
            offload_layers=bool(teacher_cfg.get("offload_layers", True)),
            offload_dir=teacher_cfg.get("offload_dir"),
        )

    def _load_gguf_model(self) -> None:
        """Parse GGUF file(s) (single or multi-shard) and initialize the PyTorch stack."""
        try:
            import gguf
        except ImportError:
            raise ImportError(
                "The 'gguf' package is required to load GGUF teacher models. "
                "Install it via: pip install gguf"
            )

        logger.info(f"Loading GGUF model from {len(self.shard_paths)} shard(s): {self.gguf_path}...")
        readers = [gguf.GGUFReader(p) for p in self.shard_paths]
        primary_reader = readers[0]

        # 1. Parse metadata fields from primary shard
        meta: Dict[str, Any] = {}
        for field in primary_reader.fields.values():
            name = field.name
            if hasattr(field, "contents"):
                try:
                    val = field.contents()
                except Exception:
                    val = field.parts[field.data[0]] if field.data else None
            else:
                val = field.parts[field.data[0]] if field.data else None
            if hasattr(val, "tolist"):
                val = val.tolist()
            if isinstance(val, list) and len(val) == 1:
                val = val[0]
            if isinstance(val, (bytes, bytearray)):
                val = val.decode("utf-8", errors="replace")
            elif (
                isinstance(val, list)
                and val
                and all(isinstance(x, int) and 0 <= x < 256 for x in val)
                and getattr(field, "types", None)
                and field.types[0] == getattr(gguf, "GGUFValueType", object).STRING
            ):
                val = bytes(val).decode("utf-8", errors="replace")
            meta[name] = val

        # Detect architecture prefix
        arch = str(meta.get("general.architecture", "llama")).lower()
        
        # Helper to query metadata with fallback keys
        def _get_meta(*keys, default=None):
            for k in keys:
                if k in meta:
                    return meta[k]
                prefixed = f"{arch}.{k}"
                if prefixed in meta:
                    return meta[prefixed]
            return default

        self.num_layers = int(_get_meta("block_count", "num_hidden_layers", default=32))
        self.hidden_dim = int(_get_meta("embedding_length", "hidden_size", default=4096))
        self.num_heads = int(_get_meta("attention.head_count", "num_attention_heads", default=32))
        self.num_kv_heads = int(_get_meta("attention.head_count_kv", "num_key_value_heads", default=self.num_heads))
        self.intermediate_dim = int(_get_meta("feed_forward_length", "intermediate_size", default=11008))
        self.rms_norm_eps = float(_get_meta("attention.layer_norm_rms_epsilon", default=1e-5))
        head_dim = int(_get_meta("attention.key_length", default=self.hidden_dim // self.num_heads))
        rope_base = float(_get_meta("rope.freq_base", default=10000.0))
        rope_dim = int(_get_meta("rope.dimension_count", default=head_dim))

        num_experts = int(_get_meta("expert_count", default=0))
        num_experts_per_tok = int(_get_meta("expert_used_count", default=2))
        expert_intermediate_dim = int(_get_meta("expert_feed_forward_length", default=self.intermediate_dim))
        shared_intermediate_dim = int(_get_meta("expert_shared_feed_forward_length", default=0))

        # Collect tensor index across all shards
        tensors: Dict[str, Any] = {}
        for reader in readers:
            for tensor in reader.tensors:
                tensors[tensor.name] = tensor

        if "token_embd.weight" in tensors:
            emb_tensor = tensors["token_embd.weight"]
            # GGUF shapes are listed in reverse order (e.g., [hidden_dim, vocab_size])
            shape = tuple(emb_tensor.shape[::-1])
            self.vocab_size = shape[0]
        else:
            self.vocab_size = int(_get_meta("vocab_size", default=32000))

        # Fast path for AE training: only extract token embedding matrix
        if self.embedding_only:
            if "token_embd.weight" not in tensors:
                raise KeyError("Tensor 'token_embd.weight' not found in GGUF shards.")
            t = tensors["token_embd.weight"]
            pt_shape = tuple(t.shape[::-1])
            emb_w = _dequantize_tensor(t.data, t.tensor_type, pt_shape)
            self._cached_embedding = emb_w.to(device=self._device, dtype=self.torch_dtype)
            logger.info(
                f"Extracted GGUF embedding matrix only: {tuple(self._cached_embedding.shape)} "
                f"(arch={arch}, layers={self.num_layers})"
            )
            return

        logger.info(
            f"GGUF architecture: {arch}, layers: {self.num_layers}, "
            f"hidden_dim: {self.hidden_dim}, heads: {self.num_heads} (KV: {self.num_kv_heads}), "
            f"vocab: {self.vocab_size}, experts: {num_experts}, shards: {len(self.shard_paths)}"
        )

        self._readers = readers
        self._tensors = tensors
        self._model_params_meta = {
            "head_dim": head_dim,
            "rope_base": rope_base,
            "rope_dim": rope_dim,
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "expert_intermediate_dim": expert_intermediate_dim,
            "shared_intermediate_dim": shared_intermediate_dim,
        }

        if self.offload_layers:
            model_id_hash = hashlib.sha256(os.path.abspath(self.gguf_path).encode("utf-8")).hexdigest()[:12]
            if self._offload_dir_arg:
                self.offload_dir = self._offload_dir_arg
            elif os.path.isdir("/content/drive/MyDrive"):
                self.offload_dir = os.path.join("/content/drive/MyDrive", "latent-fnet-distillation-offload", "teacher", model_id_hash)
            else:
                self.offload_dir = os.path.join(self._cache_dir, "offload", model_id_hash)
            os.makedirs(self.offload_dir, exist_ok=True)
            self._rope = _RotaryEmbedding(rope_dim, base=rope_base).to(device=self._device, dtype=self.torch_dtype)
            self._prepare_offloaded_base_tensors()
            logger.info(
                f"Active-layer-only RAM mode enabled: inactive teacher layers stored at {self.offload_dir}"
            )
            return

        # 2. Build per-layer modules in memory (when offload_layers=False)
        layer_modules = nn.ModuleList([self._build_layer_module(l) for l in range(self.num_layers)])

        self.stack = _GGUFTransformerStack(
            num_layers=self.num_layers,
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            intermediate_dim=self.intermediate_dim,
            vocab_size=self.vocab_size,
            rms_norm_eps=self.rms_norm_eps,
            head_dim=head_dim,
            rope_base=rope_base,
            rope_dim=rope_dim,
            layers=layer_modules,
        )

        # Convert stack to target dtype before populating weights to save RAM
        self.stack.to(dtype=self.torch_dtype)

        # 3. Populate weights from GGUF tensors (cast per tensor to avoid full fp32 duplication)
        self._populate_weights(tensors)

        self.stack.to(device=self._device)
        self.stack.eval()
        for param in self.stack.parameters():
            param.requires_grad = False

    def _get_gguf_weight(self, name: str) -> Optional[torch.Tensor]:
        if name not in self._tensors:
            return None
        t = self._tensors[name]
        pt_shape = tuple(t.shape[::-1])
        w = _dequantize_tensor(t.data, t.tensor_type, pt_shape)
        return w.to(dtype=self.torch_dtype)

    def _copy_if_present(self, param: Optional[torch.Tensor], name: str) -> bool:
        if param is None:
            return False
        w = self._get_gguf_weight(name)
        if w is None:
            return False
        if param.shape != w.shape:
            logger.warning(f"Shape mismatch for {name}: expected {tuple(param.shape)}, got {tuple(w.shape)}")
            return False
        param.data.copy_(w)
        return True

    def _build_layer_module(self, layer_idx: int) -> _GGUFTransformerLayer:
        """Construct a single _GGUFTransformerLayer matching the GGUF tensor layout."""
        prefix = f"blk.{layer_idx}."
        meta = self._model_params_meta
        has_qkv_bias = f"{prefix}attn_q.bias" in self._tensors
        has_qk_norm = f"{prefix}attn_q_norm.weight" in self._tensors

        moe_ffn = None
        if f"{prefix}ffn_gate_inp.weight" in self._tensors:
            gate_inp_shape = tuple(self._tensors[f"{prefix}ffn_gate_inp.weight"].shape[::-1])
            layer_experts = gate_inp_shape[0] if len(gate_inp_shape) >= 2 else meta["num_experts"]
            layer_exp_dim = meta["expert_intermediate_dim"]
            if f"{prefix}ffn_gate_exps.weight" in self._tensors:
                exp_shape = tuple(self._tensors[f"{prefix}ffn_gate_exps.weight"].shape[::-1])
                if len(exp_shape) == 3:
                    layer_experts, layer_exp_dim, _ = exp_shape
            layer_shared_dim = meta["shared_intermediate_dim"]
            if f"{prefix}ffn_gate_shexp.weight" in self._tensors:
                sh_shape = tuple(self._tensors[f"{prefix}ffn_gate_shexp.weight"].shape[::-1])
                layer_shared_dim = sh_shape[0]
            moe_ffn = _GGUFMoEFFN(
                hidden_dim=self.hidden_dim,
                num_experts=layer_experts,
                num_experts_per_tok=meta["num_experts_per_tok"],
                expert_intermediate_dim=layer_exp_dim,
                shared_intermediate_dim=layer_shared_dim,
            )

        return _GGUFTransformerLayer(
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=meta["head_dim"],
            intermediate_dim=self.intermediate_dim,
            rms_norm_eps=self.rms_norm_eps,
            qkv_bias=has_qkv_bias,
            use_qk_norm=has_qk_norm,
            moe_ffn=moe_ffn,
        )

    def _populate_single_layer(self, layer: _GGUFTransformerLayer, layer_idx: int) -> None:
        """Populate weights for a single transformer layer from GGUF tensors."""
        prefix = f"blk.{layer_idx}."
        self._copy_if_present(layer.attn_norm.weight, f"{prefix}attn_norm.weight")
        self._copy_if_present(layer.ffn_norm.weight, f"{prefix}ffn_norm.weight")

        self._copy_if_present(layer.q_proj.weight, f"{prefix}attn_q.weight")
        self._copy_if_present(layer.k_proj.weight, f"{prefix}attn_k.weight")
        self._copy_if_present(layer.v_proj.weight, f"{prefix}attn_v.weight")
        self._copy_if_present(layer.o_proj.weight, f"{prefix}attn_output.weight")

        if layer.q_proj.bias is not None:
            self._copy_if_present(layer.q_proj.bias, f"{prefix}attn_q.bias")
        if layer.k_proj.bias is not None:
            self._copy_if_present(layer.k_proj.bias, f"{prefix}attn_k.bias")
        if layer.v_proj.bias is not None:
            self._copy_if_present(layer.v_proj.bias, f"{prefix}attn_v.bias")

        if layer.q_norm is not None:
            self._copy_if_present(layer.q_norm.weight, f"{prefix}attn_q_norm.weight")
        if layer.k_norm is not None:
            self._copy_if_present(layer.k_norm.weight, f"{prefix}attn_k_norm.weight")

        if layer.moe_ffn is not None:
            self._copy_if_present(layer.moe_ffn.router.weight, f"{prefix}ffn_gate_inp.weight")
            if not self._copy_if_present(layer.moe_ffn.gate_exps, f"{prefix}ffn_gate_exps.weight"):
                for e in range(layer.moe_ffn.num_experts):
                    if (w := self._get_gguf_weight(f"{prefix}ffn_gate.{e}.weight")) is not None:
                        layer.moe_ffn.gate_exps.data[e].copy_(w)
            if not self._copy_if_present(layer.moe_ffn.up_exps, f"{prefix}ffn_up_exps.weight"):
                for e in range(layer.moe_ffn.num_experts):
                    if (w := self._get_gguf_weight(f"{prefix}ffn_up.{e}.weight")) is not None:
                        layer.moe_ffn.up_exps.data[e].copy_(w)
            if not self._copy_if_present(layer.moe_ffn.down_exps, f"{prefix}ffn_down_exps.weight"):
                for e in range(layer.moe_ffn.num_experts):
                    if (w := self._get_gguf_weight(f"{prefix}ffn_down.{e}.weight")) is not None:
                        layer.moe_ffn.down_exps.data[e].copy_(w)
            if layer.moe_ffn.shared_gate is not None:
                self._copy_if_present(layer.moe_ffn.shared_gate.weight, f"{prefix}ffn_gate_shexp.weight")
                self._copy_if_present(layer.moe_ffn.shared_up.weight, f"{prefix}ffn_up_shexp.weight")
                self._copy_if_present(layer.moe_ffn.shared_down.weight, f"{prefix}ffn_down_shexp.weight")
        else:
            self._copy_if_present(layer.gate_proj.weight, f"{prefix}ffn_gate.weight")
            self._copy_if_present(layer.up_proj.weight, f"{prefix}ffn_up.weight")
            self._copy_if_present(layer.down_proj.weight, f"{prefix}ffn_down.weight")

    @staticmethod
    def _atomic_torch_save(obj: Any, path: str) -> None:
        tmp_path = f"{path}.tmp"
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)

    def _prepare_offloaded_base_tensors(self) -> None:
        assert self.offload_dir is not None
        emb_path = os.path.join(self.offload_dir, "embedding.pt")
        if not os.path.exists(emb_path) and "token_embd.weight" in self._tensors:
            emb_w = self._get_gguf_weight("token_embd.weight")
            if emb_w is not None:
                self._atomic_torch_save(emb_w, emb_path)
                del emb_w

        norm_path = os.path.join(self.offload_dir, "final_norm.pt")
        if "output_norm.weight" in self._tensors:
            self._has_final_norm = True
            if not os.path.exists(norm_path):
                norm_w = self._get_gguf_weight("output_norm.weight")
                if norm_w is not None:
                    self._atomic_torch_save(norm_w, norm_path)
                    del norm_w
        else:
            self._has_final_norm = False
        gc.collect()

    def _load_offloaded_layer(self, layer_idx: int) -> _GGUFTransformerLayer:
        """Load only the requested layer into RAM/device; persist to Drive cache on first load."""
        assert self.offload_dir is not None
        layer = self._build_layer_module(layer_idx).to(dtype=self.torch_dtype)
        layer_path = os.path.join(self.offload_dir, f"layer_{layer_idx:02d}.pt")
        if os.path.exists(layer_path):
            state_dict = torch.load(layer_path, map_location="cpu")
            layer.load_state_dict(state_dict)
            del state_dict
        else:
            self._populate_single_layer(layer, layer_idx)
            self._atomic_torch_save(layer.state_dict(), layer_path)
        layer.to(device=self._device)
        layer.eval()
        for param in layer.parameters():
            param.requires_grad = False
        return layer

    def _populate_weights(self, tensors: Dict[str, Any]) -> None:
        """Map GGUF tensors to PyTorch module parameters."""
        # Embedding
        emb_w = self._get_gguf_weight("token_embd.weight")
        if emb_w is not None:
            self.stack.embedding.weight.data.copy_(emb_w)
            self._cached_embedding = emb_w.clone().to(device=self._device, dtype=self.torch_dtype)

        # Final norm
        self.stack.has_final_norm = self._copy_if_present(self.stack.final_norm.weight, "output_norm.weight")

        # Per-layer weights
        for l in range(self.num_layers):
            self._populate_single_layer(self.stack.layers[l], l)

    def get_embedding_matrix(self) -> torch.Tensor:
        """Returns the embedding matrix [vocab_size, teacher_hidden_dim]."""
        if self._cached_embedding is not None:
            return self._cached_embedding
        if self.offload_layers and self.offload_dir:
            emb_path = os.path.join(self.offload_dir, "embedding.pt")
            if os.path.exists(emb_path):
                return torch.load(emb_path, map_location=self._device).to(dtype=self.torch_dtype)
            emb_w = self._get_gguf_weight("token_embd.weight")
            if emb_w is not None:
                return emb_w.to(device=self._device, dtype=self.torch_dtype)
        return self.stack.embedding.weight.detach().to(self._device)

    def get_hidden_states(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> List[torch.Tensor]:
        """Returns hidden states for all layers [H_0, H_1, ..., H_L].
        Each tensor has shape [B, S, teacher_hidden_dim].
        When offload_layers=True, only the active layer is held in RAM at a time.
        """
        with torch.no_grad():
            if self.offload_layers and self.stack is None:
                inp = input_ids.to(self._device)
                mask = attention_mask.to(self._device) if attention_mask is not None else None

                emb_w = self.get_embedding_matrix()
                h = F.embedding(inp, emb_w)
                del emb_w
                hidden_states: List[torch.Tensor] = [h.cpu()]
                if self._device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()

                B, S = input_ids.shape
                cos, sin = self._rope(S, self._device, dtype=h.dtype)

                for l in range(self.num_layers):
                    layer_mod = self._load_offloaded_layer(l)
                    h = layer_mod(h.to(self._device), cos, sin, attention_mask=mask)
                    del layer_mod

                    if l == self.num_layers - 1 and self._has_final_norm:
                        norm_path = os.path.join(self.offload_dir, "final_norm.pt")
                        if os.path.exists(norm_path):
                            final_norm = _RMSNorm(self.hidden_dim, eps=self.rms_norm_eps).to(
                                device=self._device, dtype=self.torch_dtype
                            )
                            final_norm.weight.data.copy_(torch.load(norm_path, map_location=self._device))
                            h = final_norm(h)
                            del final_norm

                    hidden_states.append(h.cpu())
                    if self._device.type == "cuda":
                        torch.cuda.empty_cache()
                    gc.collect()
            else:
                inp = input_ids.to(self.device)
                mask = attention_mask.to(self.device) if attention_mask is not None else None
                hidden_states = self.stack(inp, attention_mask=mask)

            batch_size, seq_len = input_ids.shape
            hidden_dim = self.get_hidden_dim()
            for hs in hidden_states:
                assert hs.shape == (batch_size, seq_len, hidden_dim), (
                    f"Expected shape ({batch_size}, {seq_len}, {hidden_dim}), got {hs.shape}"
                )

            return hidden_states

    def get_num_layers(self) -> int:
        return self.num_layers

    def get_hidden_dim(self) -> int:
        return self.hidden_dim

    @property
    def device(self) -> torch.device:
        return self._device


# ============================================================================ #
#  DummyTeacher for testing and mock execution                                 #
# ============================================================================ #


class DummyTeacher(TeacherInterface):
    def __init__(self, vocab_size: int = 32000, hidden_dim: int = 4096, num_layers: int = 32, max_seq_len: int = 2048, device: str = "cpu"):
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self._device = torch.device(device)
        
        torch.manual_seed(42)
        self.embedding = torch.randn(vocab_size, hidden_dim, device=self._device)
        
    def get_embedding_matrix(self) -> torch.Tensor:
        return self.embedding
        
    def get_hidden_states(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> List[torch.Tensor]:
        batch_size, seq_len = input_ids.shape
        assert seq_len <= self.max_seq_len
        
        torch.manual_seed(input_ids.sum().item())
        hidden_states = []
        for _ in range(self.num_layers + 1):
            hs = torch.randn(batch_size, seq_len, self.hidden_dim, device=self._device)
            hidden_states.append(hs)
            
        return hidden_states
        
    def get_num_layers(self) -> int:
        return self.num_layers
        
    def get_hidden_dim(self) -> int:
        return self.hidden_dim
        
    @property
    def device(self) -> torch.device:
        return self._device


# ============================================================================ #
#  Teacher Factory (Download -> Execute)                                       #
# ============================================================================ #


def _is_gguf_source(value: Optional[str]) -> bool:
    """Return True if *value* looks like a GGUF file path or remote GGUF/Git URL."""
    if not value:
        return False
    s = str(value).strip()
    return s.lower().endswith(".gguf") or is_remote_url(s) or is_git_repo_url(s)


def _resolve_torch_dtype(dtype_spec: Optional[Union[str, torch.dtype]], device: str) -> Optional[torch.dtype]:
    """Resolve optional string/dtype config into a torch.dtype."""
    if dtype_spec is None or isinstance(dtype_spec, torch.dtype):
        return dtype_spec
    s = str(dtype_spec).strip().lower()
    if s == "auto":
        return torch.float16 if str(device).startswith("cuda") else torch.float32
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if s not in mapping:
        raise ValueError(f"Unsupported torch_dtype: {dtype_spec}")
    return mapping[s]


def create_teacher(
    config: Optional[Dict[str, Any]] = None,
    teacher_model: Optional[str] = None,
    gguf_url: Optional[str] = None,
    gguf_filename: Optional[str] = None,
    gguf_revision: Optional[str] = None,
    gguf_cache_dir: Optional[str] = None,
    force_download: Optional[bool] = None,
    device: str = "cpu",
    torch_dtype: Optional[torch.dtype] = None,
    use_dummy: bool = False,
    embedding_only: bool = False,
) -> TeacherInterface:
    """Build a teacher instance using the ``Download -> Execute`` flow for GGUF.

    Resolution priority for GGUF sources:
    1. ``gguf_url`` argument
    2. ``teacher_model`` argument (if it is a URL, Git repo, or ``.gguf`` path)
    3. ``teacher.gguf_url`` in config (specified via Git)
    4. ``teacher.checkpoint_path`` / ``teacher_model`` in config
    """
    cfg = config or {}
    teacher_cfg = cfg.get("teacher", cfg) if isinstance(cfg, dict) else {}
    model_type = str(teacher_cfg.get("model_type", "generic")).lower()
    resolved_dtype = _resolve_torch_dtype(
        torch_dtype if torch_dtype is not None else teacher_cfg.get("torch_dtype"),
        device=str(device),
    )

    if use_dummy or model_type == "dummy" or teacher_model == "dummy":
        return DummyTeacher(
            hidden_dim=teacher_cfg.get("teacher_hidden_dim", 4096),
            num_layers=teacher_cfg.get("num_layers", 12) or 12,
            device=str(device),
        )

    configured_gguf_url = teacher_cfg.get("gguf_url")
    configured_ckpt = teacher_cfg.get("checkpoint_path") or cfg.get("teacher_model")

    explicit_gguf_source = (
        gguf_url
        or (teacher_model if _is_gguf_source(teacher_model) else None)
        or configured_gguf_url
    )
    fallback_source = teacher_model or configured_ckpt

    if model_type == "gguf" or explicit_gguf_source is not None or _is_gguf_source(fallback_source):
        source = explicit_gguf_source or fallback_source
        cache_dir = gguf_cache_dir or teacher_cfg.get("gguf_cache_dir", "checkpoints/gguf")
        filename = gguf_filename or teacher_cfg.get("gguf_filename")
        revision = gguf_revision or teacher_cfg.get("gguf_revision")
        should_force = bool(
            force_download if force_download is not None else teacher_cfg.get("force_download", False)
        )

        # Stage 1: Download GGUF (from Git repo / HTTP URL / local path)
        download_result = resolve_gguf_path(
            source=source,
            cache_dir=cache_dir,
            filename=filename,
            revision=revision,
            force_download=should_force,
        )

        # Stage 2: Load & Execute GGUFTeacher on the downloaded local file(s)
        teacher = GGUFTeacher(
            gguf_path=download_result.local_path,
            device=str(device),
            torch_dtype=resolved_dtype,
            shard_paths=download_result.shard_paths,
            embedding_only=embedding_only,
            offload_layers=bool(teacher_cfg.get("offload_layers", True)),
            offload_dir=teacher_cfg.get("offload_dir"),
        )
        teacher.download_result = download_result
        teacher.repo_dir = download_result.repo_dir
        teacher.gguf_source = source
        return teacher

    if not fallback_source:
        raise ValueError(
            "No teacher model source provided. Set 'teacher.gguf_url' or "
            "'teacher.checkpoint_path' in config, or pass --gguf-url / --teacher-model."
        )

    return HuggingFaceTeacher(
        model_name_or_path=fallback_source,
        torch_dtype=resolved_dtype,
        device=str(device),
    )
