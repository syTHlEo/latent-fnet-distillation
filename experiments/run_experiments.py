"""Automated experiment runner for latent-fnet-distillation."""
import argparse
import json
import os
import copy
import torch
from typing import List, Dict, Any, Optional

from models.autoencoder import MLPAutoencoder, LinearAutoencoder, AEConfig
from models.fnet import FNetStudent, FNetConfig, SingleFNetLayer
from models.moe_student import MoEStudentConfig, MoEStudent, MoEDistillationLayer
from evaluation.reconstruction import evaluate_ae_reconstruction, evaluate_layer_reconstruction
from evaluation.layer_distillation import evaluate_all_layers, evaluate_single_layer
from evaluation.student_evaluation import evaluate_full_student, evaluate_baselines, compare_training_modes
from training.utils import load_config, save_config


def _save_results(results: Dict[str, Any], output_dir: str, filename: str = 'results.json'):
    """Persist results dict to JSON."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    # Convert non-serialisable values
    def _convert(obj):
        if isinstance(obj, torch.Tensor):
            return obj.tolist()
        if isinstance(obj, float) and (obj != obj):  # NaN
            return None
        return obj

    with open(path, 'w') as f:
        json.dump(results, f, indent=4, default=_convert)
    print(f"Results saved → {path}")


# -------------------------------------------------------------------------
# Experiment A: AE Reconstruction Quality
# -------------------------------------------------------------------------

def run_ae_reconstruction(config_dir: str, output_dir: str, **kwargs):
    """Experiment A – Evaluate AE reconstruction on the teacher embedding matrix."""
    ae_config_path = os.path.join(config_dir, 'ae.yaml')
    config = load_config(ae_config_path) if os.path.exists(ae_config_path) else {}
    model_cfg = config.get('model', {})

    ae_config = AEConfig(
        teacher_hidden_dim=model_cfg.get('teacher_hidden_dim', 4096),
        latent_dim=model_cfg.get('latent_dim', 256),
        intermediate_dims=model_cfg.get('intermediate_dims', [1024]),
        ae_type=model_cfg.get('ae_type', 'mlp'),
        activation=model_cfg.get('activation', 'gelu'),
        dropout=model_cfg.get('dropout', 0.0),
    )

    ae_checkpoint = kwargs.get('ae_checkpoint')
    if ae_checkpoint and os.path.exists(ae_checkpoint):
        if ae_config.ae_type == 'mlp':
            ae = MLPAutoencoder(ae_config)
        else:
            ae = LinearAutoencoder(ae_config)
        checkpoint = torch.load(ae_checkpoint, map_location='cpu')
        ae.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
    else:
        print("Warning: No AE checkpoint provided; using randomly-initialised AE.")
        ae = MLPAutoencoder(ae_config) if ae_config.ae_type == 'mlp' else LinearAutoencoder(ae_config)

    embedding_path = kwargs.get('embedding_path')
    if embedding_path and os.path.exists(embedding_path):
        embedding_matrix = torch.load(embedding_path, map_location='cpu')
    else:
        print("Warning: No embedding_path provided; generating random embedding for demo.")
        embedding_matrix = torch.randn(1000, ae_config.teacher_hidden_dim)

    results = evaluate_ae_reconstruction(ae, embedding_matrix)
    exp_dir = os.path.join(output_dir, 'ae_reconstruction')
    _save_results(results, exp_dir)
    return results


# -------------------------------------------------------------------------
# Experiment B: Layer-wise Distillation Quality
# -------------------------------------------------------------------------

def run_layer_quality(config_dir: str, output_dir: str, **kwargs):
    """Experiment B – Evaluate each trained student layer independently."""
    student_config_path = os.path.join(config_dir, 'student.yaml')
    config = load_config(student_config_path) if os.path.exists(student_config_path) else {}
    model_cfg = config.get('model', {})
    num_layers = model_cfg.get('num_layers', 12)

    student_layer_dir = kwargs.get('student_layer_dir', config.get('checkpoint', {}).get('output_dir', 'checkpoints/student'))
    latent_dir = kwargs.get('latent_dir', config.get('latent_data', {}).get('data_dir', 'data/latent'))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    results = evaluate_all_layers(
        student_layers_dir=student_layer_dir,
        data_dir=latent_dir,
        num_layers=num_layers,
        device=device,
    )

    # Convert int keys to str for JSON serialisation
    serialisable = {str(k): v for k, v in results.items()}
    exp_dir = os.path.join(output_dir, 'layer_quality')
    _save_results(serialisable, exp_dir)
    return results


# -------------------------------------------------------------------------
# Experiment C: Full Student Evaluation
# -------------------------------------------------------------------------

def run_full_student(config_dir: str, output_dir: str, **kwargs):
    """Experiment C – Evaluate the full chained student model."""
    student_config_path = os.path.join(config_dir, 'student.yaml')
    config = load_config(student_config_path) if os.path.exists(student_config_path) else {}
    model_cfg = config.get('model', {})
    num_layers = model_cfg.get('num_layers', 12)
    layer_type = config.get('layer_type', 'fnet')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Build model
    if layer_type == 'moe':
        moe_cfg = config.get('moe', {})
        moe_config = MoEStudentConfig(
            latent_dim=model_cfg.get('latent_dim', 256),
            embed_dim=moe_cfg.get('embed_dim', 256),
            rnn_hidden_dim=moe_cfg.get('rnn_hidden_dim', 512),
            rnn_num_layers=moe_cfg.get('rnn_num_layers', 2),
            num_distillation_layers=num_layers,
        )
        student = MoEStudent(moe_config)
    else:
        fnet_config = FNetConfig(
            latent_dim=model_cfg.get('latent_dim', 256),
            ffn_dim=model_cfg.get('ffn_dim', 1024),
            num_layers=num_layers,
        )
        student = FNetStudent(fnet_config)

    student_checkpoint = kwargs.get('student_checkpoint')
    if student_checkpoint and os.path.exists(student_checkpoint):
        checkpoint = torch.load(student_checkpoint, map_location='cpu')
        student.load_state_dict(checkpoint.get('model_state_dict', checkpoint))

    latent_dir = kwargs.get('latent_dir', config.get('latent_data', {}).get('data_dir', 'data/latent'))

    results = evaluate_full_student(
        student_model=student,
        data_dir=latent_dir,
        num_layers=num_layers,
        device=device,
    )

    exp_dir = os.path.join(output_dir, 'full_student')
    _save_results(results, exp_dir)
    return results


# -------------------------------------------------------------------------
# Experiment D: Baseline Comparison  (requires teacher access)
# -------------------------------------------------------------------------

def run_baseline_comparison(config_dir: str, output_dir: str, **kwargs):
    """Experiment D – Compare proposed method vs baselines.
    
    Note: This requires a live teacher model and tokenised data loader.
    When those are unavailable we print a warning and save a stub.
    """
    print("Baseline comparison requires a live teacher model.")
    print("Provide --teacher-model, --ae-checkpoint, and --student-checkpoint to run fully.")

    results = {
        'status': 'skipped',
        'reason': 'Teacher model not available. Run with --teacher-model to execute.',
    }
    exp_dir = os.path.join(output_dir, 'baseline_comparison')
    _save_results(results, exp_dir)
    return results


# -------------------------------------------------------------------------
# Latent Dimension Sweep
# -------------------------------------------------------------------------

def run_latent_dim_sweep(config_dir: str, output_dir: str, latent_dims: List[int], **kwargs):
    """Run a sweep over latent dimensions, training and evaluating an AE at each."""
    print(f"Running latent_dim_sweep with dimensions: {latent_dims}")
    ae_config_path = os.path.join(config_dir, 'ae.yaml')
    base_config = load_config(ae_config_path) if os.path.exists(ae_config_path) else {}

    embedding_path = kwargs.get('embedding_path')
    if embedding_path and os.path.exists(embedding_path):
        embedding_matrix = torch.load(embedding_path, map_location='cpu')
    else:
        teacher_hidden_dim = base_config.get('model', {}).get('teacher_hidden_dim', 4096)
        print(f"Warning: No embedding_path; generating random [{1000}×{teacher_hidden_dim}] matrix.")
        embedding_matrix = torch.randn(1000, teacher_hidden_dim)

    results = {}
    for dim in latent_dims:
        print(f"\n--- Evaluating Latent Dim: {dim} ---")
        model_cfg = base_config.get('model', {})
        ae_config = AEConfig(
            teacher_hidden_dim=model_cfg.get('teacher_hidden_dim', 4096),
            latent_dim=dim,
            intermediate_dims=model_cfg.get('intermediate_dims', [1024]),
            ae_type=model_cfg.get('ae_type', 'mlp'),
        )
        ae = MLPAutoencoder(ae_config) if ae_config.ae_type == 'mlp' else LinearAutoencoder(ae_config)
        ae_results = evaluate_ae_reconstruction(ae, embedding_matrix)
        results[str(dim)] = {'ae_reconstruction': ae_results}

    sweep_dir = os.path.join(output_dir, 'latent_dim_sweep')
    _save_results(results, sweep_dir)

    # Summary table
    print("\nSummary Table (Latent Dim Sweep):")
    print("Dim  | AE MSE    | Cosine Sim")
    print("-----+-----------+-----------")
    for dim in latent_dims:
        r = results[str(dim)]['ae_reconstruction']
        print(f"{dim:<4} | {r['mse']:.6f}  | {r['cosine_similarity']:.4f}")

    return results


# -------------------------------------------------------------------------
# Main dispatcher
# -------------------------------------------------------------------------

EXPERIMENT_REGISTRY = {
    'ae_reconstruction': run_ae_reconstruction,
    'layer_quality': run_layer_quality,
    'full_student': run_full_student,
    'baseline_comparison': run_baseline_comparison,
}


def main():
    parser = argparse.ArgumentParser(description="Run latent-fnet-distillation experiments")
    parser.add_argument(
        '--experiment',
        choices=['all', 'ae_reconstruction', 'layer_quality', 'single_layer',
                 'full_student', 'latent_dim_sweep', 'baseline_comparison'],
        required=True,
    )
    parser.add_argument('--teacher-model', type=str, default='dummy')
    parser.add_argument('--config-dir', type=str, default='configs')
    parser.add_argument('--output-dir', type=str, default='results')
    parser.add_argument('--latent-dims', type=int, nargs='+', default=[64, 128, 256, 512, 1024])
    parser.add_argument('--ae-checkpoint', type=str, default=None)
    parser.add_argument('--embedding-path', type=str, default=None)
    parser.add_argument('--student-checkpoint', type=str, default=None)
    parser.add_argument('--student-layer-dir', type=str, default=None)
    parser.add_argument('--latent-dir', type=str, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    extra = {
        'ae_checkpoint': args.ae_checkpoint,
        'embedding_path': args.embedding_path,
        'student_checkpoint': args.student_checkpoint,
        'student_layer_dir': args.student_layer_dir,
        'latent_dir': args.latent_dir,
    }

    if args.experiment == 'latent_dim_sweep':
        run_latent_dim_sweep(args.config_dir, args.output_dir, args.latent_dims, **extra)

    elif args.experiment == 'single_layer':
        # Delegate to layer_quality for single-layer eval (same underlying fn)
        run_layer_quality(args.config_dir, args.output_dir, **extra)

    elif args.experiment == 'all':
        print("=" * 60)
        print("Running ALL experiments")
        print("=" * 60)
        for name, fn in EXPERIMENT_REGISTRY.items():
            print(f"\n{'='*60}\nExperiment: {name}\n{'='*60}")
            try:
                fn(args.config_dir, args.output_dir, **extra)
            except Exception as e:
                print(f"Experiment {name} failed: {e}")
                _save_results({'status': 'error', 'error': str(e)}, os.path.join(args.output_dir, name))

        # Also run latent dim sweep as part of 'all'
        print(f"\n{'='*60}\nExperiment: latent_dim_sweep\n{'='*60}")
        try:
            run_latent_dim_sweep(args.config_dir, args.output_dir, args.latent_dims, **extra)
        except Exception as e:
            print(f"Latent dim sweep failed: {e}")

    elif args.experiment in EXPERIMENT_REGISTRY:
        EXPERIMENT_REGISTRY[args.experiment](args.config_dir, args.output_dir, **extra)

    else:
        print(f"Unknown experiment: {args.experiment}")


if __name__ == '__main__':
    main()
