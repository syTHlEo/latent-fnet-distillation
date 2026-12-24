"""CLI entry point for evaluation."""
import argparse
import json
import os
import torch

from training.utils import load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate latent-fnet-distillation")
    parser.add_argument(
        '--experiment',
        choices=['ae_reconstruction', 'layer_quality', 'single_layer', 'full_student', 'baseline_comparison', 'compare_modes'],
        required=True,
    )
    parser.add_argument('--config', type=str, default='configs/student.yaml')
    parser.add_argument('--ae-checkpoint', type=str, default=None)
    parser.add_argument('--embedding-path', type=str, default=None)
    parser.add_argument('--teacher-model', type=str, default=None)
    parser.add_argument('--student-layer-dir', type=str, default=None)
    parser.add_argument('--latent-dir', type=str, default=None)
    parser.add_argument('--student-checkpoint', type=str, default=None)
    parser.add_argument('--student-checkpoint-tf', type=str, default=None, help='Teacher-forced student checkpoint (for compare_modes)')
    parser.add_argument('--student-checkpoint-ar', type=str, default=None, help='Autoregressive student checkpoint (for compare_modes)')
    parser.add_argument('--output-dir', type=str, default='eval_results')
    parser.add_argument('--batch-size', type=int, default=64)

    args = parser.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)

    config = load_config(args.config)
    model_cfg = config.get('model', {})
    num_layers = model_cfg.get('num_layers', 12)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Starting evaluation: {args.experiment}")

    # ------- AE Reconstruction -------
    if args.experiment == 'ae_reconstruction':
        from models.autoencoder import AEConfig, MLPAutoencoder, LinearAutoencoder
        from evaluation.reconstruction import evaluate_ae_reconstruction

        ae_config_dict = config
        if args.ae_checkpoint:
            sibling_ae_cfg = os.path.join(os.path.dirname(args.ae_checkpoint), 'ae_config.yaml')
            if os.path.exists(sibling_ae_cfg):
                ae_config_dict = load_config(sibling_ae_cfg)
        ae_cfg = ae_config_dict.get('model', {})
        ae_config = AEConfig(
            teacher_hidden_dim=ae_cfg.get('teacher_hidden_dim', 4096),
            latent_dim=ae_cfg.get('latent_dim', 256),
            intermediate_dims=ae_cfg.get('intermediate_dims', [1024]),
            ae_type=ae_cfg.get('ae_type', 'mlp'),
            activation=ae_cfg.get('activation', 'gelu'),
            dropout=ae_cfg.get('dropout', 0.0),
            use_batch_norm=ae_cfg.get('use_batch_norm', False),
        )
        ae = LinearAutoencoder(ae_config) if ae_config.ae_type == 'linear' else MLPAutoencoder(ae_config)
        if args.ae_checkpoint and os.path.exists(args.ae_checkpoint):
            chk = torch.load(args.ae_checkpoint, map_location='cpu')
            ae.load_state_dict(chk.get('model_state_dict', chk))

        if args.embedding_path and os.path.exists(args.embedding_path):
            emb = torch.load(args.embedding_path, map_location='cpu')
        else:
            print("Warning: No embedding; using random matrix.")
            emb = torch.randn(1000, ae_config.teacher_hidden_dim)

        results = evaluate_ae_reconstruction(ae, emb, batch_size=args.batch_size)

    # ------- Layer Quality -------
    elif args.experiment in ('layer_quality', 'single_layer'):
        from data.storage import LatentStorage
        from evaluation.layer_distillation import evaluate_all_layers

        student_layer_dir = args.student_layer_dir or config.get('checkpoint', {}).get('output_dir', 'checkpoints/student')
        latent_dir = args.latent_dir or config.get('latent_data', {}).get('data_dir', 'data/latent')
        detected_layers = LatentStorage.get_num_layers(latent_dir)
        eval_num_layers = detected_layers if detected_layers > 0 else num_layers

        results = evaluate_all_layers(
            student_layers_dir=student_layer_dir,
            data_dir=latent_dir,
            num_layers=eval_num_layers,
            batch_size=args.batch_size,
            device=device,
            config=config,
        )
        results = {str(k): v for k, v in results.items()}

    # ------- Full Student -------
    elif args.experiment == 'full_student':
        from data.storage import LatentStorage
        from evaluation.student_evaluation import evaluate_full_student
        from training.train_student import _build_student_model

        latent_dir = args.latent_dir or config.get('latent_data', {}).get('data_dir', 'data/latent')
        detected_layers = LatentStorage.get_num_layers(latent_dir)
        eval_num_layers = detected_layers if detected_layers > 0 else num_layers
        eval_config = {**config, 'model': {**model_cfg, 'num_layers': eval_num_layers}}
        student = _build_student_model(eval_config)

        if args.student_checkpoint and os.path.exists(args.student_checkpoint):
            chk = torch.load(args.student_checkpoint, map_location='cpu')
            student.load_state_dict(chk.get('model_state_dict', chk))

        results = evaluate_full_student(
            student_model=student,
            data_dir=latent_dir,
            num_layers=eval_num_layers,
            batch_size=args.batch_size,
            device=device,
        )

    # ------- Compare Training Modes -------
    elif args.experiment == 'compare_modes':
        from data.storage import LatentStorage
        from evaluation.student_evaluation import compare_training_modes
        from training.train_student import _build_student_model

        latent_dir = args.latent_dir or config.get('latent_data', {}).get('data_dir', 'data/latent')
        detected_layers = LatentStorage.get_num_layers(latent_dir)
        eval_num_layers = detected_layers if detected_layers > 0 else num_layers
        eval_config = {**config, 'model': {**model_cfg, 'num_layers': eval_num_layers}}
        tf_student = _build_student_model(eval_config)
        ar_student = _build_student_model(eval_config)

        if args.student_checkpoint_tf and os.path.exists(args.student_checkpoint_tf):
            chk = torch.load(args.student_checkpoint_tf, map_location='cpu')
            tf_student.load_state_dict(chk.get('model_state_dict', chk))
        if args.student_checkpoint_ar and os.path.exists(args.student_checkpoint_ar):
            chk = torch.load(args.student_checkpoint_ar, map_location='cpu')
            ar_student.load_state_dict(chk.get('model_state_dict', chk))

        results = compare_training_modes(
            teacher_forced_student=tf_student,
            autoregressive_student=ar_student,
            data_dir=latent_dir,
            num_layers=eval_num_layers,
            batch_size=args.batch_size,
            device=device,
        )

    else:
        results = {'error': f'Unknown experiment: {args.experiment}'}

    # Save results
    out_path = os.path.join(args.output_dir, f'{args.experiment}_results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=4, default=lambda x: x.tolist() if isinstance(x, torch.Tensor) else x)
    print(f"Results saved → {out_path}")
    print("Evaluation completed.")


if __name__ == '__main__':
    main()
