import random

import numpy as np
import pytest
import torch

from hft.device import get_device
from hft.seed import set_seed


def test_cpu_device():
    assert get_device("cpu").type == "cpu"


def test_auto_falls_back_to_cpu_without_mps(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert get_device("auto").type == "cpu"


def test_auto_uses_mps_when_available(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert get_device("auto").type == "mps"


def test_requested_mps_unavailable_raises(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="MPS"):
        get_device("mps")


def test_unknown_device_raises():
    with pytest.raises(ValueError, match="cuda"):
        get_device("cuda")


def draws() -> tuple[float, float, float]:
    return random.random(), float(np.random.rand()), torch.rand(1).item()


def test_same_seed_same_draws_different_seed_different_draws():
    set_seed(3)
    first = draws()
    set_seed(3)
    assert draws() == first
    set_seed(4)
    assert draws() != first
