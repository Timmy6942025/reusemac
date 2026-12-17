"""REUSEmac — NVIDIA NemotronLabs RE-USE speech enhancement on Apple Silicon.

Backends: PyTorch/MPS (reference), MLX (primary), Core ML (exported chunk model).
Everything runs offline on a single chunk of audio, so peak RAM is independent
of total file length.
"""

__version__ = "0.2.0"
__all__ = ["__version__"]
