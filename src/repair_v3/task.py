"""ETTh1 shortcut task with a recoverable honest signal.

Every observed window has a noisy, slightly miscalibrated OT sensor, while HUFL
also carries a cleaner proxy of OT. A model can therefore learn to rely on HUFL
as a shortcut. At deployment the proxy breaks. Only past inputs are changed.
"""

from __future__ import annotations

import numpy as np
import torch

from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import SyntheticShortcutInjector

LOOKBACK = HORIZON = 96
CHANNELS = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")
CUE, TARGET = 0, 6
OT_NOISE = 0.3
SHORTCUT_BREAKS = ("sign_flip", "inversion", "lagged_inversion", "proxy_lost")
SENSOR_FAULTS = ("outage", "stuck", "offset", "drift", "noise", "spike")


def load_windows(flag: str, stride: int = 1):
    d = ETTh1Dataset(flag=flag)
    starts = np.arange(0, len(d), stride)
    x = torch.from_numpy(np.stack([d.data_x[i:i + LOOKBACK] for i in starts]))
    y = torch.from_numpy(np.stack([d.data_y[i + LOOKBACK:i + LOOKBACK + HORIZON] for i in starts]))
    return x, y


def observe(x: torch.Tensor, rng: torch.Generator, shift: str | None = None,
            ot_bias: float | None = None) -> torch.Tensor:
    """Turn clean history into what the sensors report; ``shift`` breaks the proxy.

    ``ot_bias`` is the spread of the OT sensor's per-window calibration error. The
    larger it is, the more a forecaster gains from leaning on the proxy. ``None``
    means the OT sensor is lost, so the proxy is the only strong evidence of OT.
    """
    injector = SyntheticShortcutInjector(channel_idx=CUE)
    if shift in (None, "proxy_lost"):
        out = injector.inject_shortcut(x) if shift is None else x.clone()
    elif shift == "sign_flip":                    # same cue, opposite sign, and no new frequency to give it away
        out = x.clone()
        out[..., CUE] -= injector.inject_shortcut(x)[..., CUE] - x[..., CUE]
    else:
        injector.shift_mode = shift
        out = injector.inject_shortcut(x, is_ood=True)
    if ot_bias is None:
        out[..., TARGET] = 0.0
        return out
    out[..., TARGET] += ot_bias * torch.randn(len(x), 1, generator=rng)
    out[..., TARGET] += OT_NOISE * torch.randn(x.shape[:2], generator=rng)
    return out


def sensor_fault(x: torch.Tensor, kind: str, sensor: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Break one sensor per window. Sizes are in training standard deviations."""
    x, i = x.clone(), torch.arange(len(x))
    s = x[i, :, sensor].clone()
    if kind == "outage":
        s[:] = 0
    elif kind == "stuck":
        s[:] = s[:, :1].clone()
    elif kind == "offset":
        s += 1.5
    elif kind == "drift":
        s += 2.0 * torch.linspace(0, 1, LOOKBACK)
    elif kind == "noise":
        s += 1.0 * torch.randn(s.shape, generator=rng)
    elif kind == "spike":
        s[i, torch.randint(LOOKBACK - 12, LOOKBACK, (len(x),), generator=rng)] -= 5.0
    else:
        raise ValueError(kind)
    x[i, :, sensor] = s
    return x
