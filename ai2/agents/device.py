"""Choosing the torch device a model runs on."""

import torch

CPU = torch.device("cpu")


def resolve_device(requested: str | None = None) -> torch.device:
    """`requested` if given and usable, else the best accelerator: CUDA, then Apple MPS, then the CPU.

    SB3 2.5's own "auto" never picks MPS; PPO and RecurrentPPO were verified to train on it with the
    pinned stack. Asking explicitly for an accelerator that is not present is an error, not a fallback.
    """
    if requested is None or requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps") if torch.backends.mps.is_available() else CPU
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"device {requested!r} requested but CUDA is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError(f"device {requested!r} requested but MPS is not available")
    return device
