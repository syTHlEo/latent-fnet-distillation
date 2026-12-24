from setuptools import setup, find_packages

setup(
    name="latent-fnet-distillation",
    version="0.1.0",
    packages=find_packages(),
    py_modules=["evaluate"],
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "tensorboard>=2.13.0",
        "wandb>=0.15.0",
        "transformers>=4.30.0",
        "datasets>=2.14.0",
        "gguf>=0.6.0",
    ],
    entry_points={
        "console_scripts": [
            "latent-fnet=training.cli:main",
            "lfd=training.cli:main",
            "lfd-train-ae=training.train_autoencoder:main",
            "lfd-extract=training.extract_latents:main",
            "lfd-train-layer=training.train_layer:main",
            "lfd-train-student=training.train_student:main",
            "lfd-train-pipeline=training.train_pipeline:main",
            "lfd-eval=evaluate:main",
        ],
    },
)
