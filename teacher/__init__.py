"""
Teacher module for latent-fnet-distillation.
"""

from .gguf_downloader import (
    GGUFDownloadConfig,
    GGUFDownloadResult,
    GGUFDownloader,
    download_gguf_from_git,
    download_gguf_from_url,
    resolve_gguf_path,
)

__all__ = [
    "TeacherInterface",
    "HuggingFaceTeacher",
    "GGUFTeacher",
    "DummyTeacher",
    "create_teacher",
    "GGUFDownloadConfig",
    "GGUFDownloadResult",
    "GGUFDownloader",
    "download_gguf_from_git",
    "download_gguf_from_url",
    "resolve_gguf_path",
    "RepresentationExtractor",
]

_INTERFACE_EXPORTS = {
    "TeacherInterface",
    "HuggingFaceTeacher",
    "GGUFTeacher",
    "DummyTeacher",
    "create_teacher",
}


def __getattr__(name: str):
    """Lazily load heavy PyTorch/NumPy teacher modules so gguf_downloader runs standalone."""
    if name in _INTERFACE_EXPORTS:
        from . import interface
        return getattr(interface, name)
    if name == "RepresentationExtractor":
        from .extraction import RepresentationExtractor
        return RepresentationExtractor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
