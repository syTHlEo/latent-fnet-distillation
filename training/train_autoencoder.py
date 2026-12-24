import argparse
import os
import sys
import json
import torch
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.autoencoder import MLPAutoencoder, LinearAutoencoder, AEConfig, AELoss
from data.tokenizer_loader import load_tokenizer_json, tokenizer_vocab_to_embeddings
from training.utils import (
    set_seed, setup_logging, load_config, save_config, 
    count_parameters, log_gpu_memory, get_optimizer, get_scheduler, 
    EarlyStopping, CheckpointManager, DriveBackupManager
)

def train_autoencoder(args):
    config = load_config(args.config)
    set_seed(config.get('seed', 42))

    model_cfg = config.get('model', config)
    train_cfg = config.get('training', config)
    log_cfg = config.get('logging', {})
    ckpt_cfg = config.get('checkpoint', {})
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = args.output_dir or ckpt_cfg.get('output_dir') or config.get('output_dir', 'outputs/ae')
    os.makedirs(output_dir, exist_ok=True)
    
    log_dir = log_cfg.get('log_dir', output_dir)
    logger = setup_logging(
        log_dir,
        backend=log_cfg.get('backend', 'tensorboard'),
    )
    drive_backup = DriveBackupManager.from_config(
        config=config,
        source_dir=output_dir,
        subdir='ae',
        drive_dir=getattr(args, 'drive_backup_dir', None),
        save_every_epochs=getattr(args, 'drive_save_every', None),
        extra_dirs=[log_dir],
    )
    
    # 1. Load tokenizer JSON and convert to embeddings
    tokenizer_path = args.tokenizer_json
    embedding_path = args.embedding_path  # optional pre-trained embeddings

    if tokenizer_path:
        print(f"Loading tokenizer from JSON: {tokenizer_path}...")
        vocab, vocab_size = load_tokenizer_json(tokenizer_path)

        # If a pre-trained embedding tensor is also provided, use it
        pretrained = None
        if embedding_path and os.path.exists(embedding_path):
            print(f"Loading pre-trained embeddings from {embedding_path}...")
            pretrained = torch.load(embedding_path).float()

        embedding_dim = config.get('model', {}).get('teacher_hidden_dim', 4096)
        if pretrained is not None:
            embedding_dim = pretrained.shape[-1]

        embeddings = tokenizer_vocab_to_embeddings(
            vocab, vocab_size, embedding_dim, pretrained_embeddings=pretrained
        )
        print(f"Tokenizer vocab size: {vocab_size}, embedding dim: {embedding_dim}")
    elif embedding_path:
        print(f"Loading embedding matrix from {embedding_path}...")
        embeddings = torch.load(embedding_path).float()
    else:
        ext_cfg = {}
        ext_cfg_path = getattr(args, 'extraction_config', None)
        if ext_cfg_path and os.path.exists(ext_cfg_path):
            ext_cfg = load_config(ext_cfg_path) or {}
        teacher_cfg = config.get('teacher') or ext_cfg.get('teacher') or {}
        has_teacher_source = bool(
            args.teacher_model
            or getattr(args, 'gguf_url', None)
            or teacher_cfg.get('gguf_url')
            or teacher_cfg.get('checkpoint_path')
        )
        if not has_teacher_source:
            raise ValueError(
                "Either --tokenizer-json, --embedding-path, --teacher-model, --gguf-url, "
                "or teacher.gguf_url in configs/extraction.yaml must be provided."
            )
        from teacher.interface import create_teacher
        print("Loading teacher embedding matrix (Download -> Execute)...")
        merged_cfg = {**ext_cfg, **config}
        if 'teacher' not in merged_cfg and teacher_cfg:
            merged_cfg['teacher'] = teacher_cfg
        teacher = create_teacher(
            config=merged_cfg,
            teacher_model=args.teacher_model,
            gguf_url=getattr(args, 'gguf_url', None),
            gguf_filename=getattr(args, 'gguf_filename', None),
            gguf_revision=getattr(args, 'gguf_revision', None),
            gguf_cache_dir=getattr(args, 'gguf_cache_dir', None),
            device='cpu',
            embedding_only=True,
        )
        embeddings = teacher.get_embedding_matrix().detach().cpu().float()
        print(f"Loaded teacher embedding matrix: {tuple(embeddings.shape)}")
    
    # 2. Create AE model
    input_dim = embeddings.shape[-1]
    latent_dim = args.latent_dim or model_cfg.get('latent_dim', config.get('latent_dim', min(256, input_dim // 2)))
    ae_type = model_cfg.get('ae_type', config.get('model_type', 'mlp'))

    ae_config = AEConfig(
        teacher_hidden_dim=input_dim,
        latent_dim=latent_dim,
        intermediate_dims=model_cfg.get('intermediate_dims', config.get('hidden_dims', [1024])),
        ae_type=ae_type,
        activation=model_cfg.get('activation', 'gelu'),
        dropout=model_cfg.get('dropout', 0.1),
        use_batch_norm=model_cfg.get('use_batch_norm', False),
    )

    # Persist resolved model dimensions alongside the checkpoint for downstream stages
    resolved_config = dict(config)
    resolved_model_cfg = dict(resolved_config.get('model', {}))
    resolved_model_cfg.update({
        'ae_type': ae_config.ae_type,
        'teacher_hidden_dim': ae_config.teacher_hidden_dim,
        'latent_dim': ae_config.latent_dim,
        'intermediate_dims': list(ae_config.intermediate_dims),
        'activation': ae_config.activation,
        'dropout': ae_config.dropout,
        'use_batch_norm': ae_config.use_batch_norm,
    })
    resolved_config['model'] = resolved_model_cfg
    save_config(resolved_config, os.path.join(output_dir, 'ae_config.yaml'))

    if ae_config.ae_type == 'linear':
        model = LinearAutoencoder(ae_config)
    else:
        model = MLPAutoencoder(ae_config)
        
    model.to(device)
    total_params, trainable_params = count_parameters(model)
    print(f"Model parameters: {total_params} total, {trainable_params} trainable")
    print(f"AEConfig: {ae_config}")
    
    # 3. Split data
    val_split = train_cfg.get('val_split', 0.1)
    dataset_size = embeddings.size(0)
    val_size = int(dataset_size * val_split)
    train_size = dataset_size - val_size
    
    indices = torch.randperm(dataset_size)
    train_embeddings = embeddings[indices[:train_size]]
    val_embeddings = embeddings[indices[train_size:]]
    
    batch_size = train_cfg.get('batch_size', 512)
    train_loader = DataLoader(TensorDataset(train_embeddings), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_embeddings), batch_size=batch_size, shuffle=False)
    
    # Setup training
    epochs = train_cfg.get('num_epochs', train_cfg.get('epochs', 50))
    grad_acc_steps = train_cfg.get('gradient_accumulation_steps', 1)
    optimizer = get_optimizer(model, train_cfg)
    num_training_steps = max(1, len(train_loader) * epochs // grad_acc_steps)
    scheduler = get_scheduler(optimizer, train_cfg, num_training_steps)

    use_fp16 = bool(train_cfg.get('mixed_precision', train_cfg.get('fp16', False)) and device.type == 'cuda')
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)
    early_stopping = EarlyStopping(patience=train_cfg.get('early_stopping_patience', train_cfg.get('patience', 10)))
    chkpt_mgr = CheckpointManager(output_dir)

    criterion = AELoss(
        mse_weight=train_cfg.get('mse_weight', 1.0),
        cosine_weight=train_cfg.get('cosine_weight', 0.1),
    )

    # Training Loop
    start_epoch = 0
    global_step = 0
    val_loss = 0.0
    epoch = 0
    resume_path = getattr(args, 'resume', None) or ckpt_cfg.get('resume_from')
    if resume_path and os.path.exists(resume_path):
        ckpt = chkpt_mgr.load(resume_path)
        model.load_state_dict(ckpt.get('model_state_dict', ckpt))
        if 'optimizer_state_dict' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt.get('epoch', -1) + 1
        global_step = ckpt.get('step', 0)
        if isinstance(ckpt.get('metrics'), dict) and 'val_loss' in ckpt['metrics']:
            chkpt_mgr.best_metric = ckpt['metrics']['val_loss']
            early_stopping.best_loss = ckpt['metrics']['val_loss']
        print(f"Resumed AE training from {resume_path} at epoch {start_epoch}, step {global_step}")

    try:
        for epoch in range(start_epoch, epochs):
            model.train()
            train_loss = 0.0

            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            for i, (batch,) in enumerate(progress_bar):
                batch = batch.to(device)

                with torch.cuda.amp.autocast(enabled=use_fp16):
                    reconstructed = model(batch)
                    loss = criterion(reconstructed, batch)
                    step_loss = loss / grad_acc_steps

                scaler.scale(step_loss).backward()

                if (i + 1) % grad_acc_steps == 0 or (i + 1) == len(train_loader):
                    max_grad_norm = train_cfg.get('max_grad_norm', 1.0)
                    if max_grad_norm and max_grad_norm > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    logger.log_scalar("train/total", loss.item(), global_step)
                    logger.log_scalar("train/lr", scheduler.get_last_lr()[0], global_step)

                train_loss += loss.item()
                progress_bar.set_postfix({'loss': loss.item()})

                if drive_backup.should_sync():
                    chkpt_mgr.save(model, optimizer, scheduler, epoch, global_step, {'train_loss': loss.item()}, os.path.join(output_dir, "last.pt"))
                    drive_backup.save_progress(
                        {'stage': 'train_autoencoder', 'status': 'running', 'epoch': epoch + 1, 'total_epochs': epochs, 'step': global_step, 'train_loss': loss.item()},
                        force_sync=True,
                    )

            # Validation
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for (batch,) in val_loader:
                    batch = batch.to(device)
                    with torch.cuda.amp.autocast(enabled=use_fp16):
                        reconstructed = model(batch)
                        loss = criterion(reconstructed, batch)
                    val_loss += loss.item()

            if len(val_loader) > 0:
                val_loss /= len(val_loader)
            else:
                val_loss = train_loss / max(len(train_loader), 1)

            logger.log_scalar("val/total", val_loss, global_step)
            print(f"Epoch {epoch+1} - Val Loss: {val_loss:.4f} - GPU Memory: {log_gpu_memory()}")

            # Checkpointing
            metrics = {'val_loss': val_loss}
            chkpt_mgr.save(model, optimizer, scheduler, epoch, global_step, metrics, os.path.join(output_dir, "last.pt"))
            chkpt_mgr.save_best(model, metrics, os.path.join(output_dir, "best.pt"))
            drive_backup.save_progress(
                {
                    'stage': 'train_autoencoder',
                    'status': 'running',
                    'epoch': epoch + 1,
                    'total_epochs': epochs,
                    'step': global_step,
                    'val_loss': val_loss,
                    'best_val_loss': chkpt_mgr.best_metric,
                },
                epoch=epoch,
            )

            if early_stopping(val_loss):
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
    except KeyboardInterrupt:
        print("Training interrupted. Saving current state to Google Drive...")
        chkpt_mgr.save(model, optimizer, scheduler, epoch, global_step, {'val_loss': val_loss}, os.path.join(output_dir, "last.pt"))
        drive_backup.save_progress(
            {'stage': 'train_autoencoder', 'status': 'interrupted', 'step': global_step, 'val_loss': val_loss},
            force_sync=True,
        )
        raise
            
    # Save final models
    print("Saving final models...")
    torch.save(model.state_dict(), os.path.join(output_dir, 'ae_full.pt'))
    torch.save(model.encoder.state_dict(), os.path.join(output_dir, 'ae_encoder.pt'))
    torch.save(model.decoder.state_dict(), os.path.join(output_dir, 'ae_decoder.pt'))
    
    with open(os.path.join(output_dir, 'training_log.json'), 'w') as f:
        json.dump({'final_val_loss': val_loss}, f)
        
    logger.close()
    drive_backup.save_progress(
        {'stage': 'train_autoencoder', 'status': 'completed', 'step': global_step, 'final_val_loss': val_loss},
        force_sync=True,
    )
    print("Training complete!")

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/ae.yaml')
    parser.add_argument('--extraction-config', type=str, default='configs/extraction.yaml', help='Optional extraction config containing teacher.gguf_url')
    parser.add_argument('--tokenizer-json', type=str, help='Path to tokenizer JSON file (HuggingFace tokenizer.json or plain vocab dict)')
    parser.add_argument('--embedding-path', type=str, help='Path to pre-trained embedding .pt file (optional, used with or without --tokenizer-json)')
    parser.add_argument('--teacher-model', type=str, help='Teacher model (HuggingFace ID, local .gguf, or GGUF/Git URL)')
    parser.add_argument('--gguf-url', type=str, default=None, help='Git repository URL or direct .gguf download URL')
    parser.add_argument('--gguf-filename', type=str, default=None, help='Specific .gguf filename or glob inside Git repo')
    parser.add_argument('--gguf-revision', type=str, default=None, help='Git branch, tag, or commit hash')
    parser.add_argument('--gguf-cache-dir', type=str, default=None, help='Directory to cache downloaded GGUF files')
    parser.add_argument('--latent-dim', type=int)
    parser.add_argument('--output-dir', type=str)
    parser.add_argument('--resume', type=str)
    parser.add_argument('--drive-backup-dir', type=str, default=None, help='Google Drive directory for periodic progress backups')
    parser.add_argument('--drive-save-every', type=int, default=None, help='Sync checkpoints to Google Drive every N epochs')
    args = parser.parse_args(argv)
    
    try:
        train_autoencoder(args)
    except KeyboardInterrupt:
        print("Training interrupted. Saving current state...")


if __name__ == '__main__':
    main()
