"""
Models for latent-fnet-distillation.
"""
from .autoencoder import (
    BaseAutoencoder,
    LinearAutoencoder,
    MLPAutoencoder,
    AEConfig,
    AELoss
)
from .fnet import (
    FNetConfig,
    FourierMixing,
    FNetFeedForward,
    FNetLayer,
    FNetStudent,
    SingleFNetLayer
)
from .fnet_wavelet import (
    FNetWaveletConfig,
    FNetWaveletBlock,
    SingleFNetWaveletLayer,
    FNetWaveletStudent,
    CrossLayerAggregation,
)
from .wavelet import (
    WaveletConfig,
    WaveletBasis,
    DualWaveletBasis,
    WaveletLayer,
)
from .projection import (
    ProjectionConfig,
    LinearProjection,
    PerLayerAE
)
from .fx_pipeline import (
    FXPipeline,
    SurfaceGradientTrainer,
    HessianZeroFinder,
)

from .moe_student import (
    MoEStudentConfig,
    MoEDistillationLayer,
    NonLinearRNN,
    LearnableDecayAggregation,
    MoEStudent,
)
