"""
Tokenizer JSON loader for autoencoder compression.

Reads a tokenizer vocabulary from a JSON file (HuggingFace tokenizer.json
format or a plain {token: id} mapping) and converts the vocabulary entries
into a dense embedding matrix that the autoencoder can compress.

Supported JSON formats
----------------------
1. HuggingFace ``tokenizer.json`` – the vocab is extracted from
   ``model.vocab`` (BPE) or ``model.vocab`` list, depending on the
   tokenizer type.
2. Plain JSON dict  ``{"token": id, ...}`` – keys are tokens, values are
   integer IDs.
"""

import hashlib
import json
import logging
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def resolve_tokenizer_file(
    path_or_url: Union[str, Path],
    cache_dir: Union[str, Path] = "checkpoints/gguf/tokenizers",
) -> Path:
    """Resolve a local tokenizer JSON path or download it from an HTTP(S) URL."""
    raw = str(path_or_url).strip()
    if raw.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(raw)
        parts = [p for p in parsed.path.split("/") if p]
        if "huggingface.co" in parsed.netloc.lower() and len(parts) >= 5 and parts[2] == "blob":
            owner, repo, _, rev = parts[:4]
            rest = "/".join(parts[4:])
            raw = f"https://huggingface.co/{owner}/{repo}/resolve/{rev}/{rest}"
        elif "github.com" in parsed.netloc.lower() and len(parts) >= 5 and parts[2] == "blob":
            owner, repo, _, rev = parts[:4]
            rest = "/".join(parts[4:])
            raw = f"https://raw.githubusercontent.com/{owner}/{repo}/{rev}/{rest}"

        url_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        filename = Path(urllib.parse.urlparse(raw).path).name or "tokenizer.json"
        target_dir = Path(cache_dir) / f"tok_{url_hash}"
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / filename

        if target_path.exists() and target_path.stat().st_size > 0:
            logger.info(f"Using cached tokenizer file: {target_path}")
            return target_path

        logger.info(f"Downloading tokenizer from {raw} -> {target_path}")
        part_path = target_dir / f"{filename}.part"
        req = urllib.request.Request(raw, headers={"User-Agent": "latent-fnet-distillation/0.1"})
        try:
            with urllib.request.urlopen(req) as resp, open(part_path, "wb") as f:
                f.write(resp.read())
            part_path.replace(target_path)
        except Exception:
            if part_path.exists():
                part_path.unlink()
            raise
        return target_path

    path = Path(raw)
    if not path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {path}")
    return path


def load_tokenizer_json(
    path: Union[str, Path],
) -> Tuple[Dict[str, int], int]:
    """Load a tokenizer JSON file (local path or URL) and return (token→id mapping, vocab_size).

    Args:
        path: Local path or HTTP(S) URL to the tokenizer JSON file.

    Returns:
        A tuple of (vocab dict, vocab_size).
    """
    path = resolve_tokenizer_file(path)

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # ----- HuggingFace tokenizer.json format -----
    if isinstance(data, dict) and "model" in data:
        model_section = data["model"]
        model_type = model_section.get("type", "").lower()

        if "vocab" in model_section:
            vocab_raw = model_section["vocab"]
            if isinstance(vocab_raw, dict):
                # BPE-style: {"token": id, ...}
                vocab = {str(k): int(v) for k, v in vocab_raw.items()}
            elif isinstance(vocab_raw, list):
                # Unigram/SentencePiece-style: [[token, score], ...]
                vocab = {str(entry[0]): i for i, entry in enumerate(vocab_raw)}
            else:
                raise ValueError(
                    f"Unsupported vocab format in tokenizer.json: {type(vocab_raw)}"
                )
        else:
            raise ValueError("No 'vocab' key found in tokenizer.json model section.")

        # Include added_tokens if present
        if "added_tokens" in data:
            for tok_entry in data["added_tokens"]:
                token = tok_entry.get("content", tok_entry.get("token", ""))
                tok_id = tok_entry.get("id")
                if token and tok_id is not None:
                    vocab[str(token)] = int(tok_id)

    # ----- Plain dict format -----
    elif isinstance(data, dict):
        vocab = {str(k): int(v) for k, v in data.items()}

    else:
        raise ValueError(
            f"Unsupported JSON structure. Expected dict, got {type(data)}"
        )

    vocab_size = max(vocab.values()) + 1
    logger.info(
        f"Loaded tokenizer from {path}: {len(vocab)} tokens, vocab_size={vocab_size}"
    )
    return vocab, vocab_size


def tokenizer_vocab_to_embeddings(
    vocab: Dict[str, int],
    vocab_size: int,
    embedding_dim: int,
    pretrained_embeddings: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Convert tokenizer vocabulary into an embedding matrix.

    If *pretrained_embeddings* is provided (e.g. from a teacher model), it is
    used directly.  Otherwise a character-level hash embedding is built so
    that the autoencoder has *some* meaningful signal to compress even without
    a teacher.

    Args:
        vocab:  Token → ID mapping.
        vocab_size:  Total vocabulary size (max ID + 1).
        embedding_dim:  Desired embedding dimensionality.
        pretrained_embeddings:  Optional ``[vocab_size, embedding_dim]`` tensor.

    Returns:
        Embedding matrix of shape ``[vocab_size, embedding_dim]``.
    """
    if pretrained_embeddings is not None:
        assert pretrained_embeddings.shape == (vocab_size, embedding_dim), (
            f"Shape mismatch: expected ({vocab_size}, {embedding_dim}), "
            f"got {pretrained_embeddings.shape}"
        )
        return pretrained_embeddings.float()

    # Build a deterministic hash-based embedding from the token strings.
    embeddings = torch.zeros(vocab_size, embedding_dim)
    for token, idx in vocab.items():
        # Deterministic pseudo-random vector seeded by the token string
        gen = torch.Generator()
        gen.manual_seed(hash(token) & 0x7FFF_FFFF_FFFF_FFFF)
        embeddings[idx] = torch.randn(embedding_dim, generator=gen)

    # Normalise rows to unit length
    norms = embeddings.norm(dim=1, keepdim=True).clamp(min=1e-8)
    embeddings = embeddings / norms

    return embeddings
