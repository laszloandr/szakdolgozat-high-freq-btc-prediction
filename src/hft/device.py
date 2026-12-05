"""The single place where the compute device is chosen (D8, requirement D7)."""

import torch


def get_device(name: str) -> torch.device:
    """Return the device for a config value: "cpu", "mps" or "auto" (MPS when available)."""
    if name == "cpu":
        return torch.device("cpu")
    if name not in ("mps", "auto"):
        raise ValueError(f"unknown device {name!r}; expected 'auto', 'cpu' or 'mps'")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if name == "mps":
        raise RuntimeError("device 'mps' requested but MPS is not available on this machine")
    return torch.device("cpu")
