import argparse
import json
import os
import sys
import torch
from tqdm import tqdm

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.autoencoder import MLPAutoencoder, LinearAutoencoder, AEConfig
from data.storage import LatentStorage
from teacher.interface import create_teacher, GGUFTeacher, DummyTeacher
from training.utils import load_config, log_gpu_memory, DriveBackupManager


_DEFAULT_SAMPLE_TEXTS = [
    "Knowledge distillation transfers representations from a teacher network to a compact student.",
    "Fourier mixing transforms token sequences efficiently without quadratic attention.",
    "Wavelet basis functions capture multi-scale structure in latent space.",
    "Layer-wise surface alignment stabilizes autoregressive student training.",
]


def _resolve_tokenizer(args, config, teacher):
    """Resolve tokenizer for HuggingFace or GGUF teacher models."""
    if isinstance(teacher, DummyTeacher) or args.use_dummy_teacher:
        return None

    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    from data.tokenizer_loader import resolve_tokenizer_file

    teacher_cfg = config.get('teacher', {})
    cache_dir = (
        getattr(args, 'gguf_cache_dir', None)
        or teacher_cfg.get('gguf_cache_dir', 'checkpoints/gguf')
    )
    tokenizer_source = (
        args.tokenizer
        or teacher_cfg.get('tokenizer_path')
        or config.get('tokenizer')
    )

    if not tokenizer_source and isinstance(teacher, GGUFTeacher):
        candidate_dirs = []
        if getattr(teacher, 'repo_dir', None):
            candidate_dirs.append(teacher.repo_dir)
        candidate_dirs.append(os.path.dirname(teacher.gguf_path))
        for d in candidate_dirs:
            if d and (
                os.path.exists(os.path.join(d, 'tokenizer.json'))
                or os.path.exists(os.path.join(d, 'tokenizer_config.json'))
            ):
                tokenizer_source = d
                break

    if not tokenizer_source and not isinstance(teacher, GGUFTeacher):
        tokenizer_source = (
            args.teacher_model
            or teacher_cfg.get('checkpoint_path')
            or config.get('teacher_model', 'bert-base-uncased')
        )

    if tokenizer_source:
        src_str = str(tokenizer_source).strip()
        if src_str.lower().endswith('.json') or (src_str.startswith(('http://', 'https://')) and '.json' in src_str.lower()):
            local_json = resolve_tokenizer_file(
                src_str,
                cache_dir=os.path.join(cache_dir, 'tokenizers'),
            )
            tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(local_json))
        else:
            tokenizer = AutoTokenizer.from_pretrained(src_str, trust_remote_code=True)

        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            elif tokenizer.unk_token is not None:
                tokenizer.pad_token = tokenizer.unk_token
            else:
                # Reuse token ID 0 instead of adding a new token beyond teacher.vocab_size
                tok0 = tokenizer.convert_ids_to_tokens(0)
                if tok0 is not None:
                    tokenizer.pad_token = tok0
                else:
                    tokenizer.pad_token_id = 0
        return tokenizer

    print(
        "Warning: No tokenizer specified or found in GGUF directory. "
        "Using deterministic byte-level token IDs (set teacher.tokenizer_path or --tokenizer for real tokenization)."
    )
    return None


def _tokenize_fallback(texts, vocab_size: int, seq_len: int, device: torch.device):
    """Minimal fixed-length tokenization fallback when no HuggingFace tokenizer is provided."""
    input_ids = torch.zeros((len(texts), seq_len), dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(texts), seq_len), dtype=torch.long, device=device)
    for idx, text in enumerate(texts):
        ids = [b % vocab_size for b in text.encode('utf-8')[:seq_len]]
        if not ids:
            ids = [0]
        input_ids[idx, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        attention_mask[idx, :len(ids)] = 1
    return input_ids, attention_mask


def _load_texts(dataset_path, split: str, max_samples: int):
    """Load text samples from local file, HuggingFace dataset, or built-in sample sentences."""
    if not dataset_path:
        return [_DEFAULT_SAMPLE_TEXTS[i % len(_DEFAULT_SAMPLE_TEXTS)] for i in range(max_samples)]

    if os.path.exists(dataset_path):
        texts = []
        if dataset_path.endswith('.jsonl'):
            with open(dataset_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    texts.append(obj.get('text') or obj.get('content') or str(obj))
                    if len(texts) >= max_samples:
                        break
        elif dataset_path.endswith('.json'):
            with open(dataset_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for item in data[:max_samples]:
                texts.append(item.get('text', str(item)) if isinstance(item, dict) else str(item))
        else:
            with open(dataset_path, 'r', encoding='utf-8') as f:
                for line in f:
                    s = line.strip()
                    if s:
                        texts.append(s)
                        if len(texts) >= max_samples:
                            break
        return texts or _DEFAULT_SAMPLE_TEXTS[:1] * max_samples

    from datasets import load_dataset
    ds = load_dataset(dataset_path, split=split)
    texts = []
    for row in ds:
        txt = row.get('text') or row.get('content') or row.get('sentence')
        if txt:
            texts.append(str(txt))
        if len(texts) >= max_samples:
            break
    return texts or _DEFAULT_SAMPLE_TEXTS[:1] * max_samples


def _load_autoencoder_for_extraction(args, config, teacher, device):
    """Build and optionally load the trained Autoencoder matching the teacher dimension."""
    ae_checkpoint = args.ae_checkpoint or config.get('autoencoder', {}).get('checkpoint_path')

    ae_cfg_path = getattr(args, 'ae_config', None)
    if not ae_cfg_path and ae_checkpoint:
        sibling_cfg = os.path.join(os.path.dirname(ae_checkpoint), 'ae_config.yaml')
        if os.path.exists(sibling_cfg):
            ae_cfg_path = sibling_cfg
    if not ae_cfg_path:
        ae_cfg_path = config.get('ae_config', 'configs/ae.yaml')

    ae_config_dict = load_config(ae_cfg_path) if os.path.exists(ae_cfg_path) else {}
    ae_model_cfg = ae_config_dict.get('model', ae_config_dict)
    ext_ae_cfg = config.get('autoencoder', {})

    teacher_dim = teacher.get_hidden_dim()
    if ae_checkpoint and os.path.exists(ae_checkpoint):
        configured_dim = ae_model_cfg.get('teacher_hidden_dim', teacher_dim)
    else:
        configured_dim = teacher_dim

    ae_config = AEConfig(
        teacher_hidden_dim=configured_dim,
        latent_dim=ae_model_cfg.get('latent_dim', ext_ae_cfg.get('latent_dim', 256)),
        intermediate_dims=ae_model_cfg.get('intermediate_dims', [1024]),
        ae_type=ae_model_cfg.get('ae_type', 'mlp'),
        activation=ae_model_cfg.get('activation', 'gelu'),
        dropout=ae_model_cfg.get('dropout', 0.0),
        use_batch_norm=ae_model_cfg.get('use_batch_norm', False),
    )

    ae_model = LinearAutoencoder(ae_config) if ae_config.ae_type == 'linear' else MLPAutoencoder(ae_config)

    if ae_checkpoint and os.path.exists(ae_checkpoint):
        raw_ckpt = torch.load(ae_checkpoint, map_location='cpu')
        state_dict = raw_ckpt.get('model_state_dict', raw_ckpt) if isinstance(raw_ckpt, dict) else raw_ckpt
        try:
            ae_model.load_state_dict(state_dict)
        except RuntimeError:
            ae_model.encoder.load_state_dict(state_dict)
        print(f"Loaded AE weights from {ae_checkpoint}")
    elif ae_checkpoint:
        print(f"Warning: AE checkpoint not found at {ae_checkpoint}; using untrained AE weights.")

    if ae_model.teacher_hidden_dim != teacher_dim:
        raise ValueError(
            f"AE teacher_hidden_dim ({ae_model.teacher_hidden_dim}) does not match "
            f"teacher hidden_dim ({teacher_dim}). Re-train AE using the same teacher model."
        )

    ae_model.to(device)
    ae_model.eval()
    for param in ae_model.parameters():
        param.requires_grad = False
    return ae_model, ae_config


def extract_latents(args):
    config = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    storage_cfg = config.get('storage', {})
    output_dir = args.output_dir or storage_cfg.get('output_dir') or config.get('output_dir', 'data/latent')
    os.makedirs(output_dir, exist_ok=True)
    drive_backup = DriveBackupManager.from_config(
        config=config,
        source_dir=output_dir,
        subdir='latent',
        drive_dir=getattr(args, 'drive_backup_dir', None),
        save_every_epochs=getattr(args, 'drive_save_every', None),
    )

    # 1. Download (if GGUF URL/Git) & Load teacher model
    print("Loading teacher model (Download -> Execute)...")
    teacher = create_teacher(
        config=config,
        teacher_model=args.teacher_model,
        gguf_url=args.gguf_url,
        gguf_filename=args.gguf_filename,
        gguf_revision=args.gguf_revision,
        gguf_cache_dir=args.gguf_cache_dir,
        force_download=True if args.force_download else None,
        device=str(device),
        use_dummy=args.use_dummy_teacher,
    )

    # 2. Load AE encoder
    print("Loading Autoencoder...")
    ae_model, _ = _load_autoencoder_for_extraction(args, config, teacher, device)

    # 3. Setup Dataset / Tokenizer
    print("Loading dataset and tokenizer...")
    tokenizer = _resolve_tokenizer(args, config, teacher)

    extraction_cfg = config.get('extraction', {})
    dataset_cfg = config.get('dataset', {})
    batch_size = args.batch_size or extraction_cfg.get('batch_size') or config.get('batch_size', 8)
    max_samples = args.max_samples or dataset_cfg.get('max_samples') or config.get('max_samples', 128)
    max_seq_len = extraction_cfg.get('max_seq_len', 128)
    shard_size = storage_cfg.get('shard_size', 10000)
    save_mask = storage_cfg.get('save_attention_mask', True)
    use_amp = bool(extraction_cfg.get('mixed_precision', config.get('fp16', False)) and device.type == 'cuda')

    dataset_path = args.dataset or dataset_cfg.get('path')
    texts = _load_texts(dataset_path, dataset_cfg.get('split', 'train'), max_samples)
    total_target = min(max_samples, len(texts))

    num_layers = teacher.get_num_layers()
    in_buffers = {l: [] for l in range(num_layers)}
    tgt_buffers = {l: [] for l in range(num_layers)}
    mask_buffer = []
    buffered_samples = 0
    shard_idx = 0

    def _flush_buffers(final: bool = False):
        nonlocal buffered_samples, shard_idx
        if buffered_samples == 0:
            return
        cat_mask = torch.cat(mask_buffer, dim=0) if (save_mask and mask_buffer) else None
        use_single_file = final and shard_idx == 0
        for l in range(num_layers):
            cat_in = torch.cat(in_buffers[l], dim=0)
            cat_tgt = torch.cat(tgt_buffers[l], dim=0)
            if use_single_file:
                LatentStorage.save_layer_data(l, cat_in, cat_tgt, cat_mask, output_dir)
            else:
                LatentStorage.save_layer_shard(l, shard_idx, cat_in, cat_tgt, cat_mask, output_dir)
            in_buffers[l].clear()
            tgt_buffers[l].clear()
        mask_buffer.clear()
        buffered_samples = 0
        shard_idx += 1

    print(f"Starting extraction: {total_target} samples, {num_layers} layers -> {output_dir}")
    progress_bar = tqdm(total=total_target)
    processed_samples = 0

    try:
        for start in range(0, total_target, batch_size):
            batch_texts = texts[start:start + batch_size]
            cur_bs = len(batch_texts)

            if isinstance(teacher, DummyTeacher):
                seq_len = min(max_seq_len, teacher.max_seq_len)
                input_ids = torch.randint(0, teacher.vocab_size, (cur_bs, seq_len), device=device)
                attention_mask = torch.ones((cur_bs, seq_len), dtype=torch.long, device=device)
            elif tokenizer is not None:
                inputs = tokenizer(
                    batch_texts,
                    padding='max_length',
                    truncation=True,
                    max_length=max_seq_len,
                    return_tensors="pt",
                ).to(device)
                input_ids = inputs['input_ids']
                attention_mask = inputs['attention_mask']
            else:
                vocab_size = getattr(teacher, 'vocab_size', 32000)
                input_ids, attention_mask = _tokenize_fallback(batch_texts, vocab_size, max_seq_len, device)

            hidden_states = teacher.get_hidden_states(input_ids, attention_mask)

            encoded_states = []
            for h in hidden_states:
                h = h.to(device)
                with torch.no_grad(), torch.cuda.amp.autocast(enabled=use_amp):
                    z = ae_model.encode(h.float() if not use_amp else h)
                encoded_states.append(z.cpu().float())

            for l in range(num_layers):
                in_buffers[l].append(encoded_states[l])
                tgt_buffers[l].append(encoded_states[l + 1])

            if save_mask:
                mask_buffer.append(attention_mask.cpu())

            buffered_samples += cur_bs
            processed_samples += cur_bs
            progress_bar.update(cur_bs)

            if buffered_samples >= shard_size:
                _flush_buffers(final=False)
                drive_backup.save_progress(
                    {
                        'stage': 'extract_latents',
                        'status': 'running',
                        'processed_samples': processed_samples,
                        'total_samples': total_target,
                        'shards_flushed': shard_idx,
                        'num_layers': num_layers,
                    },
                    force_sync=True,
                )
            elif drive_backup.should_sync():
                drive_backup.save_progress(
                    {
                        'stage': 'extract_latents',
                        'status': 'running',
                        'processed_samples': processed_samples,
                        'total_samples': total_target,
                        'shards_flushed': shard_idx,
                        'num_layers': num_layers,
                    },
                    force_sync=True,
                )

            if (start // batch_size + 1) % 10 == 0:
                print(f"Memory: {log_gpu_memory()}")
    except KeyboardInterrupt:
        _flush_buffers(final=False)
        drive_backup.save_progress(
            {
                'stage': 'extract_latents',
                'status': 'interrupted',
                'processed_samples': processed_samples,
                'total_samples': total_target,
                'shards_flushed': shard_idx,
            },
            force_sync=True,
        )
        progress_bar.close()
        raise

    _flush_buffers(final=True)
    progress_bar.close()
    drive_backup.save_progress(
        {
            'stage': 'extract_latents',
            'status': 'completed',
            'processed_samples': processed_samples,
            'total_samples': total_target,
            'shards_flushed': shard_idx,
            'num_layers': num_layers,
        },
        force_sync=True,
    )
    print(f"Extraction complete! Saved {num_layers} layers to {output_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/extraction.yaml')
    parser.add_argument('--ae-config', type=str, default=None, help='Optional AE config yaml path')
    parser.add_argument('--teacher-model', type=str, help='HuggingFace model ID, local .gguf path, or GGUF/Git URL')
    parser.add_argument('--gguf-url', type=str, default=None, help='Git repository URL or direct .gguf download URL (overrides configs/extraction.yaml)')
    parser.add_argument('--gguf-filename', type=str, default=None, help='Specific .gguf filename or glob pattern inside a Git repository')
    parser.add_argument('--gguf-revision', type=str, default=None, help='Git branch, tag, or commit hash')
    parser.add_argument('--gguf-cache-dir', type=str, default=None, help='Directory to cache downloaded GGUF files')
    parser.add_argument('--force-download', action='store_true', help='Force re-downloading the GGUF file even if cached')
    parser.add_argument('--tokenizer', type=str, default=None, help='Optional HuggingFace tokenizer path or repo ID')
    parser.add_argument('--ae-checkpoint', type=str)
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--output-dir', type=str)
    parser.add_argument('--max-samples', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--use-dummy-teacher', action='store_true')
    parser.add_argument('--drive-backup-dir', type=str, default=None, help='Google Drive directory for periodic progress backups')
    parser.add_argument('--drive-save-every', type=int, default=None, help='Sync interval parameter for Google Drive backups')

    args = parser.parse_args(argv)
    try:
        extract_latents(args)
    except KeyboardInterrupt:
        print("Extraction interrupted.")


if __name__ == '__main__':
    main()
