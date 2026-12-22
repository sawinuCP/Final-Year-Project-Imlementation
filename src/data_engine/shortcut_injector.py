"""Input-only sensor-artifact injection for controlled ID/OOD stress tests.

The transform never sees future labels. Whether this artifact is a useful
forecasting shortcut must be measured on the chosen dataset, not assumed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import yaml

__all__ = [
    "SyntheticShortcutInjector",
    "build_shortcut_injector",
    "correlation_with_target",
    "DEFAULT_SINE_HUM_CONFIG",
]

DEFAULT_SINE_HUM_CONFIG = "configs/shortcuts/sine_hum.yaml"
DEFAULT_BASELINE_DRIFT_CONFIG = "configs/shortcuts/baseline_drift.yaml"

# Canonical pilot defaults (mirrored in configs/shortcuts/sine_hum.yaml).
_DEFAULTS = {
    "shortcut_type": "sine_hum",
    "channel_idx": 0,
    "amplitude": 2.0,
    "freq": 0.1,
    "correlation_strength": 0.92,
    "ood_freq_multiplier": 3.0,
}


def correlation_with_target(shortcut: np.ndarray, target: np.ndarray) -> float:
    """Pearson correlation; returns 0.0 if either series has zero variance."""
    if shortcut.shape != target.shape:
        raise ValueError("shortcut and target must have the same shape")
    s = np.asarray(shortcut, dtype=np.float64).reshape(-1)
    t = np.asarray(target, dtype=np.float64).reshape(-1)
    if s.size == 0:
        return 0.0
    if np.std(s) < 1e-12 or np.std(t) < 1e-12:
        return 0.0
    return float(np.corrcoef(s, t)[0, 1])


def build_shortcut_injector(
    config_path: str | None = None,
) -> SyntheticShortcutInjector:
    """Load the active shortcut injector from YAML (project-relative path)."""
    path = _resolve_config_path(config_path or DEFAULT_SINE_HUM_CONFIG)
    injector = SyntheticShortcutInjector.from_yaml(path)
    injector.mask_target_history = os.environ.get("FYP_SENSOR_LOSS", "0") == "1"
    injector.shift_mode = os.environ.get("FYP_SHIFT_MODE", "inversion")
    injector.cue_mode = os.environ.get("FYP_CUE_MODE", "add")
    injector.circular_shift_steps = int(os.environ.get("FYP_CIRCULAR_SHIFT_STEPS", "48"))
    if injector.shift_mode not in ("inversion", "frequency_only", "lagged_inversion", "circular_shift"):
        raise ValueError("unsupported FYP_SHIFT_MODE")
    if injector.cue_mode not in ("add", "replace"):
        raise ValueError("FYP_CUE_MODE must be add or replace")
    return injector


class SyntheticShortcutInjector:
    """
    Observable-history artifact injector. ``target_idx`` selects a channel
    already present in the input window; it is not a future target.
    """

    def __init__(
        self,
        shortcut_type: str | None = None,
        channel_idx: int | None = None,
        amplitude: float | None = None,
        freq: float | None = None,
        correlation_strength: float | None = None,
        ood_freq_multiplier: float | None = None,
    ):
        self.shortcut_type = shortcut_type or _DEFAULTS["shortcut_type"]
        self.channel_idx = (
            _DEFAULTS["channel_idx"] if channel_idx is None else channel_idx
        )
        self.amplitude = amplitude if amplitude is not None else _DEFAULTS["amplitude"]
        self.freq = freq if freq is not None else _DEFAULTS["freq"]
        self.correlation_strength = (
            correlation_strength
            if correlation_strength is not None
            else _DEFAULTS["correlation_strength"]
        )
        self.ood_freq_multiplier = (
            ood_freq_multiplier
            if ood_freq_multiplier is not None
            else _DEFAULTS["ood_freq_multiplier"]
        )
        # OT is the last channel; the injected cue must occupy another channel.
        self.target_idx = -1
        self.mask_target_history = False
        self.shift_mode = "inversion"
        self.cue_mode = "add"
        self.circular_shift_steps = 48

    @classmethod
    def from_yaml(cls, config_path: str) -> SyntheticShortcutInjector:
        resolved = _resolve_config_path(config_path)
        path = Path(resolved)
        if not path.is_file():
            raise FileNotFoundError(f"Shortcut config not found: {config_path}")
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, dict) or "shortcut" not in raw:
            raise ValueError(f"Invalid shortcut YAML layout in {config_path}")
        return cls.from_config(raw["shortcut"])

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> SyntheticShortcutInjector:
        shortcut_type = cfg.get("type") or cfg.get("shortcut_type", _DEFAULTS["shortcut_type"])

        channel_idx = cfg.get("channel_idx")
        if channel_idx is None:
            channels = cfg.get("channels")
            channel_idx = int(channels[0]) if channels else _DEFAULTS["channel_idx"]
        else:
            channel_idx = int(channel_idx)

        train = cfg.get("train") or {}
        amplitude = cfg.get("amplitude", train.get("amplitude", _DEFAULTS["amplitude"]))

        freq = cfg.get("freq")
        if freq is None and train.get("omega") is not None:
            # Legacy: omega in rad/step -> freq in cycles/step for sin(2*pi*freq*t)
            freq = float(train["omega"]) / (2.0 * np.pi)
        if freq is None:
            freq = _DEFAULTS["freq"]

        correlation_strength = cfg.get(
            "correlation_strength",
            train.get("target_corr_min", _DEFAULTS["correlation_strength"]),
        )

        ood = cfg.get("ood_test") or {}
        ood_freq_multiplier = float(
            ood.get("omega_multiplier", _DEFAULTS["ood_freq_multiplier"])
        )

        return cls(
            shortcut_type=str(shortcut_type),
            channel_idx=channel_idx,
            amplitude=float(amplitude),
            freq=float(freq),
            correlation_strength=float(correlation_strength),
            ood_freq_multiplier=ood_freq_multiplier,
        )

    def inject_shortcut(
        self,
        x: torch.Tensor,
        is_ood: bool = False,
    ) -> torch.Tensor:
        if x.ndim != 3 or not torch.is_floating_point(x):
            raise ValueError("x must be a floating-point [batch, time, channels] tensor")
        x_mod = x.clone()
        b, seq_len, _d = x_mod.shape
        if not -_d <= self.channel_idx < _d:
            raise ValueError("shortcut channel is outside the input width")
        if self.channel_idx % _d == self.target_idx % _d:
            raise ValueError("shortcut channel must differ from the observed OT target channel")
        device = x.device
        target_signal = x[:, :, self.target_idx]

        t = torch.arange(seq_len, dtype=torch.float32, device=device).unsqueeze(0).repeat(b, 1)

        if self.shortcut_type == "sine_hum":
            if not is_ood or self.shift_mode == "circular_shift":
                phase_shift = target_signal * 0.5
                cue = self.amplitude * torch.sin(2.0 * np.pi * self.freq * t + phase_shift)
                shortcut = (self.correlation_strength * target_signal) + (
                    (1.0 - self.correlation_strength) * cue
                )
                if is_ood:
                    if self.cue_mode != "replace":
                        raise ValueError("circular_shift requires replace cue mode")
                    if not 1 <= self.circular_shift_steps < seq_len:
                        raise ValueError("circular shift steps must be between 1 and sequence length - 1")
                    shortcut = torch.roll(shortcut, shifts=self.circular_shift_steps, dims=1)
            else:
                shifted_freq = self.freq * self.ood_freq_multiplier
                cue = self.amplitude * torch.sin(
                    2.0 * np.pi * shifted_freq * t + (np.pi / 2.0)
                )
                if self.shift_mode == "lagged_inversion":
                    # A distinct temporal failure: invert a 24-step-old cue.
                    lag = min(24, seq_len - 1)
                    delayed = torch.cat((target_signal[:, :1].expand(-1, lag),
                                         target_signal[:, :-lag]), dim=1) if lag else target_signal
                    shortcut = -self.correlation_strength * delayed + cue
                else:
                    sign = -1.0 if self.shift_mode == "inversion" else 1.0
                    shortcut = (sign * self.correlation_strength * target_signal) + cue

            if self.cue_mode == "replace":
                x_mod[:, :, self.channel_idx] = shortcut
            else:
                x_mod[:, :, self.channel_idx] += shortcut

        elif self.shortcut_type == "baseline_drift":
            if not is_ood:
                drift = (self.amplitude / seq_len) * t * torch.sign(target_signal + 1e-4)
            else:
                drift = -(self.amplitude / seq_len) * t * torch.sign(target_signal + 1e-4)
            x_mod[:, :, self.channel_idx] += drift

        else:
            raise ValueError(f"Unknown shortcut_type: {self.shortcut_type}")

        if self.mask_target_history:
            x_mod[:, :, self.target_idx] = 0.0
        return x_mod


def _resolve_config_path(config_path: str) -> str:
    """Resolve config relative to repo root when cwd differs (e.g. scripts/)."""
    if os.path.isfile(config_path):
        return config_path
    root = Path(__file__).resolve().parents[2]
    candidate = root / config_path
    if candidate.is_file():
        return str(candidate)
    return config_path
