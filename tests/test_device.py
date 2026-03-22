"""Tests for device detection logic."""
from __future__ import annotations

from unittest.mock import patch

from qanalyse.device import get_device


def test_get_device_mps() -> None:
    """When MPS is available, get_device should return 'mps'."""
    with patch("torch.backends.mps.is_available", return_value=True):
        device = get_device()
    assert device == "mps"


def test_get_device_cpu_fallback() -> None:
    """When MPS is unavailable, get_device should return 'cpu'."""
    with patch("torch.backends.mps.is_available", return_value=False):
        device = get_device()
    assert device == "cpu"
