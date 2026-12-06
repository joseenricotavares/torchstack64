from __future__ import annotations

from typing import TYPE_CHECKING

from torchstack64.core import is_installed

if TYPE_CHECKING:
    import torch


def best_available() -> str:
    """The best accelerator PyTorch sees on this machine, or `"cpu"` (also when PyTorch is absent)."""
    if not is_installed("torch"):
        return "cpu"
    import torch

    found = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    if found is None:
        return "cpu"
    if found.type in ("cuda", "xpu"):
        return f"{found.type}:{torch.accelerator.current_device_index()}"
    return "mps" if found.type == "mps" else "cpu"


def why_unavailable(device: torch.device) -> str | None:
    """Why this machine cannot give `device`, or `None` when it can. Needs PyTorch."""
    import torch

    if device.type == "cuda":
        if not torch.cuda.is_available():
            return (
                f"PyTorch sees no CUDA GPU here (PyTorch {torch.__version__}). "
                "Use 'auto' or 'cpu', or install the CUDA build of PyTorch"
            )
        if device.index is not None and device.index >= torch.cuda.device_count():
            return f"there are {torch.cuda.device_count()} CUDA devices"
    elif device.type == "mps":
        if not torch.backends.mps.is_available():
            return "MPS is not available here"
    elif device.type == "xpu":
        if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            return "no XPU is available here"
    return None
