from __future__ import annotations

import numpy as np

try:
    from antropy import sample_entropy as antropy_sample_entropy
except ImportError:
    antropy_sample_entropy = None

HIST_BINS = 10


def detect_sampling_rate(timestamps) -> float:
    """Detect sampling rate from timestamps in milliseconds."""
    if len(timestamps) < 2:
        return 133.0
    diffs = np.diff(timestamps)
    valid_diffs = diffs[(diffs > 0) & (diffs < 50)]
    if len(valid_diffs) == 0:
        return 133.0
    mean_diff_ms = np.mean(valid_diffs)
    return float(1000.0 / mean_diff_ms)


def sample_entropy(signal, m: int = 2, r=None) -> float:
    """Sample entropy wrapper using antropy for parity with reference pipeline."""
    signal = np.asarray(signal)
    if len(signal) < m + 1 or antropy_sample_entropy is None:
        return 0.0
    try:
        se = antropy_sample_entropy(signal, order=m, metric="chebyshev")
        return float(se) if not np.isnan(se) else 0.0
    except Exception:
        return 0.0


def multiscale_entropy(signal, max_scale: int = 3) -> float:
    """Multiscale entropy using the same strategy as the reference pipeline."""
    mse_values = []
    signal = np.asarray(signal)
    signal = signal[~np.isnan(signal)]

    if len(signal) < 10:
        return 0.0

    for scale in range(1, min(max_scale + 1, len(signal) // 5)):
        coarse_grained = np.array([
            np.mean(signal[i : i + scale])
            for i in range(0, len(signal) - scale + 1, scale)
        ])
        if len(coarse_grained) >= 3:
            se = sample_entropy(coarse_grained, m=2)
            if np.isfinite(se):
                mse_values.append(se)

    return float(np.mean(mse_values)) if mse_values else 0.0


def get_signal_groups() -> dict[str, list[str]]:
    """Signal grouping for modular downstream usage."""
    return {
        "kinematic": [
            "x",
            "y",
            "displacement",
            "displacement_h",
            "displacement_v",
            "velocity",
            "velocity_h",
            "velocity_v",
            "acceleration",
            "acceleration_h",
            "acceleration_v",
            "jerk",
            "jerk_h",
            "jerk_v",
        ],
        "pressure": ["pressure", "pressure_d"],
        "angle": ["tilt", "azimuth"],
        "moment": ["moment"],
    }
