"""Device selection for M4 Max (MPS), NVIDIA (CUDA), or CPU."""
from __future__ import annotations

import torch


def get_device(pref: str = "auto") -> torch.device:
    """Return the best available device.

    Args:
        pref: 'auto', 'mps', 'cuda', or 'cpu'.
    """
    pref = pref.lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")

    # auto
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def device_info(device: torch.device) -> str:
    if device.type == "mps":
        return "Apple Silicon GPU (Metal)"
    if device.type == "cuda":
        return f"NVIDIA CUDA: {torch.cuda.get_device_name(0)}"
    return "CPU"
