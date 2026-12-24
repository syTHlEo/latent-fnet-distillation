"""Unified CLI entry point for latent-fnet-distillation.

Allows running the entire end-to-end distillation workflow (AE training,
latent extraction, two-phase student distillation, and evaluation) with a
single command after ``pip install -e .``, as well as dispatching individual
stage subcommands.
"""

import argparse
import os
import sys
from types import SimpleNamespace
from typing import List, Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def _resolve_config_path(path: Optional[str]) -> Optional[str]:
    """Return *path* from CWD if it exists, otherwise fall back to package root."""
    if not path:
        return path
    if os.path.exists(path):
        return path
    pkg_candidate = os.path.join(_PROJECT_ROOT, path)
    if os.path.exists(pkg_candidate):
        return pkg_candidate
    return path


def _build_full_pipeline_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="latent-fnet",
        description=(
            "Run the complete Latent FNet-Wavelet Distillation pipeline in one command "
            "(Train AE -> Extract Latents -> Two-Phase Student Training -> Evaluate)."
        ),
        epilog=(
            "Subcommands (for running individual stages):\n"
            "  run             Run full end-to-end pipeline (default)\n"
            "  train-ae        Train the shared Autoencoder\n"
            "  extract         Extract teacher latent representations\n"
            "  train-pipeline  Run two-phase layer + full student distillation\n"
            "  train-layer     Train a single student layer\n"
            "  train-student   Train the full chained student model\n"
            "  eval            Evaluate trained models\n"
            "  download-gguf   Download a GGUF teacher model\n\n"
            "Examples:\n"
            "  latent-fnet\n"
            "  latent-fnet --use-dummy-teacher --max-samples 32\n"
            "  latent-fnet --teacher-model path/to/model.gguf --mode autoregressive\n"
            "  latent-fnet train-ae --config configs/ae.yaml\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Config files
    parser.add_argument("--ae-config", type=str, default="configs/ae.yaml", help="Autoencoder config YAML path")
    parser.add_argument("--extraction-config", type=str, default="configs/extraction.yaml", help="Extraction config YAML path")
    parser.add_argument("--student-config", type=str, default="configs/student.yaml", help="Student/pipeline config YAML path")

    # Teacher & data options
    parser.add_argument("--teacher-model", type=str, default=None, help="Teacher model (HuggingFace ID, local .gguf, GGUF/Git URL, or 'dummy')")
    parser.add_argument("--gguf-url", type=str, default=None, help="Git repository URL or direct .gguf download URL")
    parser.add_argument("--gguf-filename", type=str, default=None, help="Specific .gguf filename or glob inside Git repo")
    parser.add_argument("--gguf-revision", type=str, default=None, help="Git branch, tag, or commit hash")
    parser.add_argument("--gguf-cache-dir", type=str, default=None, help="Directory to cache downloaded GGUF files")
    parser.add_argument("--force-download", action="store_true", help="Force re-downloading the GGUF file even if cached")
    parser.add_argument("--use-dummy-teacher", action="store_true", help="Use synthetic DummyTeacher for quick testing")
    parser.add_argument("--tokenizer-json", type=str, default=None, help="Path to tokenizer JSON for AE training")
    parser.add_argument("--embedding-path", type=str, default=None, help="Path to pre-trained embedding .pt file for AE training")
    parser.add_argument("--tokenizer", type=str, default=None, help="HuggingFace tokenizer path or repo ID for extraction")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset path or HuggingFace dataset name for extraction")
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples to extract")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size override for extraction/evaluation")

    # Model & training options
    parser.add_argument("--latent-dim", type=int, default=None, help="Latent dimension override for AE")
    parser.add_argument("--num-layers", type=int, default=None, help="Number of student layers override")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["autoregressive", "teacher_forced"],
        default="autoregressive",
        help="Training mode for Phase 2 full student training",
    )
    parser.add_argument("--disable-surface", action="store_true", help="Disable surface GD during Phase 1")

    # Output directories
    parser.add_argument("--ae-output-dir", type=str, default="checkpoints/ae", help="Autoencoder checkpoint directory")
    parser.add_argument("--latent-dir", type=str, default="data/latent", help="Extracted latent data directory")
    parser.add_argument("--pipeline-output-dir", type=str, default="checkpoints/pipeline", help="Distillation pipeline output directory")
    parser.add_argument("--eval-output-dir", type=str, default="eval_results", help="Evaluation results directory")

    # Stage control & resume
    parser.add_argument("--skip-ae", action="store_true", help="Skip Step 1 (Autoencoder training)")
    parser.add_argument("--skip-extract", action="store_true", help="Skip Step 2 (Latent extraction)")
    parser.add_argument("--skip-pipeline", action="store_true", help="Skip Step 3 (Two-phase distillation pipeline)")
    parser.add_argument("--skip-eval", action="store_true", help="Skip Step 4 (Final student evaluation)")
    parser.add_argument("--skip-phase1", action="store_true", help="Skip Phase 1 inside Step 3")
    parser.add_argument("--skip-phase2", action="store_true", help="Skip Phase 2 inside Step 3")
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoints/extracted latents")

    # Colab / Drive backup & offloading
    parser.add_argument("--drive-backup-dir", type=str, default=None, help="Google Drive directory for periodic progress backups")
    parser.add_argument("--drive-save-every", type=int, default=None, help="Sync checkpoints to Google Drive every N epochs")
    parser.add_argument("--offload-layers", action="store_true", default=None, help="Keep only active layer in RAM and offload others")
    parser.add_argument("--no-offload-layers", action="store_false", dest="offload_layers", help="Disable layer offloading")
    parser.add_argument("--offload-dir", type=str, default=None, help="Directory on Drive/disk to store offloaded layers")
    return parser


def _run_end_to_end(args: argparse.Namespace) -> None:
    from data.storage import LatentStorage
    from evaluate import main as evaluate_main
    from training.extract_latents import extract_latents
    from training.train_autoencoder import train_autoencoder
    from training.train_pipeline import run_pipeline

    ae_config_path = _resolve_config_path(args.ae_config)
    extraction_config_path = _resolve_config_path(args.extraction_config)
    student_config_path = _resolve_config_path(args.student_config)

    effective_teacher_model = "dummy" if args.use_dummy_teacher else args.teacher_model
    ae_checkpoint_path = os.path.join(args.ae_output_dir, "ae_full.pt")
    ae_last_path = os.path.join(args.ae_output_dir, "last.pt")
    resolved_ae_cfg_path = os.path.join(args.ae_output_dir, "ae_config.yaml")

    print("=" * 70)
    print("LATENT FNET-WAVELET DISTILLATION: END-TO-END RUN")
    print("=" * 70)

    # Step 1: Autoencoder Training
    if args.skip_ae:
        print("\n[Step 1/4] Skipping Autoencoder training (--skip-ae).")
    elif args.resume and os.path.exists(ae_checkpoint_path):
        print(f"\n[Step 1/4] Found existing AE checkpoint at {ae_checkpoint_path}; skipping AE training.")
    else:
        print("\n[Step 1/4] Training Autoencoder...")
        ae_args = SimpleNamespace(
            config=ae_config_path,
            extraction_config=extraction_config_path,
            tokenizer_json=args.tokenizer_json,
            embedding_path=args.embedding_path,
            teacher_model=effective_teacher_model,
            gguf_url=args.gguf_url,
            gguf_filename=args.gguf_filename,
            gguf_revision=args.gguf_revision,
            gguf_cache_dir=args.gguf_cache_dir,
            latent_dim=args.latent_dim,
            output_dir=args.ae_output_dir,
            resume=ae_last_path if (args.resume and os.path.exists(ae_last_path)) else None,
            drive_backup_dir=args.drive_backup_dir,
            drive_save_every=args.drive_save_every,
        )
        train_autoencoder(ae_args)

    ae_cfg_for_downstream = resolved_ae_cfg_path if os.path.exists(resolved_ae_cfg_path) else ae_config_path

    # Step 2: Latent Extraction
    if args.skip_extract:
        print("\n[Step 2/4] Skipping Latent extraction (--skip-extract).")
    elif args.resume and LatentStorage.get_num_layers(args.latent_dir) > 0:
        print(f"\n[Step 2/4] Found existing latent data in {args.latent_dir}; skipping extraction.")
    else:
        print("\n[Step 2/4] Extracting Teacher Latent Representations...")
        extract_args = SimpleNamespace(
            config=extraction_config_path,
            ae_config=ae_cfg_for_downstream,
            teacher_model=effective_teacher_model,
            gguf_url=args.gguf_url,
            gguf_filename=args.gguf_filename,
            gguf_revision=args.gguf_revision,
            gguf_cache_dir=args.gguf_cache_dir,
            force_download=args.force_download,
            tokenizer=args.tokenizer,
            ae_checkpoint=ae_checkpoint_path,
            dataset=args.dataset,
            output_dir=args.latent_dir,
            max_samples=args.max_samples,
            batch_size=args.batch_size,
            use_dummy_teacher=args.use_dummy_teacher,
            drive_backup_dir=args.drive_backup_dir,
            drive_save_every=args.drive_save_every,
        )
        extract_latents(extract_args)

    # Step 3: Two-Phase Distillation Pipeline
    if args.skip_pipeline:
        print("\n[Step 3/4] Skipping Distillation Pipeline (--skip-pipeline).")
    else:
        print("\n[Step 3/4] Running Two-Phase Distillation Pipeline...")
        pipeline_args = SimpleNamespace(
            config=student_config_path,
            latent_dir=args.latent_dir,
            ae_checkpoint=ae_checkpoint_path,
            ae_config=ae_cfg_for_downstream,
            teacher_model=effective_teacher_model,
            output_dir=args.pipeline_output_dir,
            num_layers=args.num_layers,
            mode=args.mode,
            disable_surface=args.disable_surface,
            skip_phase1=args.skip_phase1,
            skip_phase2=args.skip_phase2,
            resume=args.resume,
            drive_backup_dir=args.drive_backup_dir,
            drive_save_every=args.drive_save_every,
            offload_layers=args.offload_layers,
            offload_dir=args.offload_dir,
        )
        run_pipeline(pipeline_args)

    # Step 4: Evaluation
    if args.skip_eval:
        print("\n[Step 4/4] Skipping Evaluation (--skip-eval).")
    else:
        full_student_dir = os.path.join(args.pipeline_output_dir, "full_student")
        student_ckpt = os.path.join(full_student_dir, "student_full.pt")
        if not os.path.exists(student_ckpt):
            fallback_ckpt = os.path.join(full_student_dir, "student_final.pt")
            if os.path.exists(fallback_ckpt):
                student_ckpt = fallback_ckpt

        if args.skip_phase2 and not os.path.exists(student_ckpt):
            print("\n[Step 4/4] Evaluating Layer Quality (Phase 2 skipped)...")
            eval_argv = [
                "--experiment", "layer_quality",
                "--config", student_config_path,
                "--student-layer-dir", os.path.join(args.pipeline_output_dir, "layers"),
                "--latent-dir", args.latent_dir,
                "--output-dir", args.eval_output_dir,
            ]
        else:
            print("\n[Step 4/4] Evaluating Full Student...")
            eval_argv = [
                "--experiment", "full_student",
                "--config", student_config_path,
                "--latent-dir", args.latent_dir,
                "--output-dir", args.eval_output_dir,
            ]
            if os.path.exists(student_ckpt):
                eval_argv.extend(["--student-checkpoint", student_ckpt])
        if args.batch_size is not None:
            eval_argv.extend(["--batch-size", str(args.batch_size)])
        evaluate_main(eval_argv)

    print("\n" + "=" * 70)
    print("ALL STAGES COMPLETED!")
    print("=" * 70)


def main(argv: Optional[List[str]] = None) -> None:
    args_list = list(sys.argv[1:] if argv is None else argv)

    if args_list:
        cmd = args_list[0]
        rest = args_list[1:]
        if cmd == "train-ae":
            from training.train_autoencoder import main as stage_main
            stage_main(rest)
            return
        if cmd == "extract":
            from training.extract_latents import main as stage_main
            stage_main(rest)
            return
        if cmd == "train-layer":
            from training.train_layer import main as stage_main
            stage_main(rest)
            return
        if cmd == "train-student":
            from training.train_student import main as stage_main
            stage_main(rest)
            return
        if cmd == "train-pipeline":
            from training.train_pipeline import main as stage_main
            stage_main(rest)
            return
        if cmd == "eval":
            from evaluate import main as stage_main
            stage_main(rest)
            return
        if cmd == "download-gguf":
            from teacher.gguf_downloader import main as stage_main
            sys.argv = ["latent-fnet download-gguf", *rest]
            stage_main()
            return
        if cmd == "run":
            args_list = rest

    parser = _build_full_pipeline_parser()
    parsed = parser.parse_args(args_list)
    try:
        _run_end_to_end(parsed)
    except KeyboardInterrupt:
        print("\nExecution interrupted by user.")
        sys.exit(1)


if __name__ == "__main__":
    main()
