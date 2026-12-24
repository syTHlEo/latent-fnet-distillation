"""
Master Two-Phase Training Pipeline for Latent FNet-Wavelet Distillation.

Orchestrates the complete distillation pipeline:
  Phase 1: Independent layer distillation combined with f(X) surface gradient descent
           and Hessian inflection point search for every layer.
  Phase 2: Full chained end-to-end student distillation with Cross-Layer Aggregation,
           initialized with the pre-trained weights from Phase 1.
"""

import argparse
import gc
import os
import sys
import torch
from types import SimpleNamespace

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from data.storage import LatentStorage
from training.train_layer import train_layer
from training.train_student import train_student
from training.utils import load_config, set_seed, DriveBackupManager


def run_pipeline(args):
    config = load_config(args.config)
    set_seed(config.get('seed', 42))

    base_output_dir = args.output_dir or config.get('checkpoint', {}).get('output_dir', 'checkpoints/pipeline')
    layer_checkpoints_dir = os.path.join(base_output_dir, 'layers')
    full_student_dir = os.path.join(base_output_dir, 'full_student')
    os.makedirs(layer_checkpoints_dir, exist_ok=True)
    os.makedirs(full_student_dir, exist_ok=True)
    pipeline_backup = DriveBackupManager.from_config(
        config=config,
        source_dir=base_output_dir,
        subdir='pipeline',
        drive_dir=getattr(args, 'drive_backup_dir', None),
        save_every_epochs=getattr(args, 'drive_save_every', None),
    )
    child_drive_dir = str(pipeline_backup.target_dir) if pipeline_backup.active and pipeline_backup.target_dir else None

    model_cfg = config.get('model', {})
    latent_dir = args.latent_dir or config.get('latent_data', {}).get('data_dir', 'data/latent')
    detected_layers = LatentStorage.get_num_layers(latent_dir)
    if (not args.skip_phase1 or not args.skip_phase2) and detected_layers == 0:
        raise ValueError(
            f"No extracted latent layer data found in '{latent_dir}'. "
            "Run training/extract_latents.py first before running train_pipeline.py."
        )
    if args.num_layers is not None:
        num_layers = args.num_layers
    elif detected_layers > 0:
        num_layers = detected_layers
    else:
        num_layers = model_cfg.get('num_layers', 6)

    print("=" * 70)
    print("🚀 STARTING TWO-PHASE DISTILLATION PIPELINE")
    print(f"Total layers: {num_layers}")
    print(f"Latent directory: {latent_dir}")
    print(f"Layer checkpoint dir: {layer_checkpoints_dir}")
    print(f"Full student output dir: {full_student_dir}")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # PHASE 1: Independent Layer + Surface Gradient Descent Training (All Layers)
    # -------------------------------------------------------------------------
    if not args.skip_phase1:
        print("\n" + "=" * 70)
        print("📍 PHASE 1: Independent Layer + Surface Gradient Descent Training")
        print("   - FNet-Wavelet Block per layer")
        print("   - f(X) surface fixed-point convergence search")
        print("   - Distance-weighted MSE approximation")
        print("   - Periodic Hessian second-derivative zero search & data refinement")
        print("=" * 70)

        for layer_idx in range(num_layers):
            layer_model_file = os.path.join(layer_checkpoints_dir, f"layer_{layer_idx}_model.pt")
            layer_metrics_file = os.path.join(layer_checkpoints_dir, f"layer_{layer_idx}_metrics.json")
            if getattr(args, 'resume', False) and os.path.exists(layer_model_file) and os.path.exists(layer_metrics_file):
                print(f"\n>>> [Phase 1] Skipping completed Layer {layer_idx + 1}/{num_layers} (Index: {layer_idx}) <<<")
                continue

            print(f"\n>>> [Phase 1] Training Layer {layer_idx + 1}/{num_layers} (Index: {layer_idx}) <<<")
            target_layer_idx = (
                detected_layers - 1
                if (layer_idx == num_layers - 1 and detected_layers > 0)
                else layer_idx
            )
            layer_last_file = os.path.join(layer_checkpoints_dir, f"layer_{layer_idx}_last.pt")
            layer_args = SimpleNamespace(
                config=args.config,
                layer_index=layer_idx,
                target_layer_index=target_layer_idx,
                latent_dir=latent_dir,
                output_dir=layer_checkpoints_dir,
                use_surface_training=not args.disable_surface,
                ae_checkpoint=args.ae_checkpoint,
                ae_config=args.ae_config,
                teacher_model=args.teacher_model,
                resume=layer_last_file if (getattr(args, 'resume', False) and os.path.exists(layer_last_file)) else None,
                drive_backup_dir=child_drive_dir,
                drive_subdir='layers',
                drive_save_every=getattr(args, 'drive_save_every', None),
            )
            train_layer(layer_args)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            pipeline_backup.save_progress(
                {
                    'stage': 'pipeline_phase1',
                    'status': 'running',
                    'completed_layers': layer_idx + 1,
                    'total_layers': num_layers,
                },
                force_sync=True,
            )

        print(f"\n✅ Phase 1 complete! All {num_layers} layer models saved to: {layer_checkpoints_dir}")
    else:
        print("\n⏩ Skipping Phase 1 as requested.")

    # -------------------------------------------------------------------------
    # PHASE 2: Full Chained Student End-to-End Distillation
    # -------------------------------------------------------------------------
    if not args.skip_phase2:
        print("\n" + "=" * 70)
        print("📍 PHASE 2: Full Chained End-to-End Student Distillation")
        print("   - Loading pre-trained weights from Phase 1")
        print("   - Cross-Layer Aggregation learning (Layer n <- weighted sum of 0..n-1)")
        print(f"   - Mode: {args.mode}")
        print("=" * 70)

        student_last_file = os.path.join(full_student_dir, 'student_last.pt')
        student_args = SimpleNamespace(
            config=args.config,
            latent_dir=latent_dir,
            mode=args.mode,
            output_dir=full_student_dir,
            resume=student_last_file if (getattr(args, 'resume', False) and os.path.exists(student_last_file)) else None,
            load_pretrained_layers=layer_checkpoints_dir,
            num_layers=num_layers,
            drive_backup_dir=child_drive_dir,
            drive_subdir='full_student',
            drive_save_every=getattr(args, 'drive_save_every', None),
            offload_layers=getattr(args, 'offload_layers', None),
            offload_dir=getattr(args, 'offload_dir', None),
        )
        train_student(student_args)
        pipeline_backup.save_progress(
            {
                'stage': 'pipeline_phase2',
                'status': 'completed',
                'total_layers': num_layers,
                'mode': args.mode,
            },
            force_sync=True,
        )

        print(f"\n✅ Phase 2 complete! Final full student model saved to: {full_student_dir}")
    else:
        print("\n⏩ Skipping Phase 2 as requested.")

    print("\n" + "=" * 70)
    print("🎉 TWO-PHASE DISTILLATION PIPELINE FINISHED SUCCESSFULLY!")
    print("=" * 70)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run complete two-phase distillation pipeline")
    parser.add_argument('--config', type=str, default='configs/student.yaml')
    parser.add_argument('--latent-dir', type=str, required=True, help='Path to extracted latent representations')
    parser.add_argument('--ae-checkpoint', type=str, required=True, help='Path to trained AutoEncoder checkpoint')
    parser.add_argument('--ae-config', type=str, default=None, help='Path to AutoEncoder config (defaults to ae_config.yaml next to checkpoint)')
    parser.add_argument('--teacher-model', type=str, default=None, help='Teacher model identifier or dummy')
    parser.add_argument('--output-dir', type=str, default='checkpoints/pipeline', help='Output directory')
    parser.add_argument('--num-layers', type=int, default=None, help='Number of layers (overrides config)')
    parser.add_argument('--mode', type=str, choices=['autoregressive', 'teacher_forced'], default='autoregressive',
                        help='Training mode for Phase 2 full student training')
    parser.add_argument('--disable-surface', action='store_true', help='Disable surface GD during Phase 1')
    parser.add_argument('--skip-phase1', action='store_true', help='Skip Phase 1 and go straight to Phase 2')
    parser.add_argument('--skip-phase2', action='store_true', help='Run only Phase 1')
    parser.add_argument('--resume', action='store_true', help='Resume pipeline from completed layers and latest checkpoints')
    parser.add_argument('--drive-backup-dir', type=str, default=None, help='Google Drive directory for periodic progress backups')
    parser.add_argument('--drive-save-every', type=int, default=None, help='Sync checkpoints to Google Drive every N epochs')
    parser.add_argument('--offload-layers', action='store_true', default=None, help='Keep only active layer in RAM and offload others to Drive/disk')
    parser.add_argument('--no-offload-layers', action='store_false', dest='offload_layers', help='Disable layer offloading')
    parser.add_argument('--offload-dir', type=str, default=None, help='Directory on Drive/disk to store offloaded layers')

    args = parser.parse_args(argv)
    try:
        run_pipeline(args)
    except KeyboardInterrupt:
        print("\nPipeline execution interrupted.")
        sys.exit(1)


if __name__ == '__main__':
    main()
