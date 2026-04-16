from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .utils import detect_sampling_rate


def read_svc(path: str | Path) -> pd.DataFrame:
    """Read a single .svc file, normalize time, and keep pen-down rows only."""
    svc_path = Path(path)
    df = pd.read_csv(
        svc_path,
        sep=r"\s+",
        skiprows=1,
        header=None,
        names=["x", "y", "timestamp", "pen_state", "azimuth", "tilt", "pressure"],
    )
    df["timestamp"] = df["timestamp"] - df["timestamp"].min()
    df = df[df["pen_state"] == 1].copy()
    df = df.reset_index(drop=True)
    for col in ["x", "y", "timestamp", "pen_state", "azimuth", "tilt", "pressure"]:
        df[col] = df[col].astype(float)
    df = df.rename(columns={"timestamp": "time"})
    return df[["x", "y", "time", "pen_state", "azimuth", "tilt", "pressure"]]


def _clean_signal(series: pd.Series) -> np.ndarray:
    """Interpolate and fill to avoid NaN propagation in signal chain."""
    return series.interpolate(limit_direction="both").bfill().ffill().to_numpy(dtype=float)


def compute_signals(df_norm: pd.DataFrame) -> pd.DataFrame:
    """Compute the exact 19 signals used by the reference extractor."""
    fs = detect_sampling_rate(df_norm["time"].to_numpy())
    dt = 1.0 / fs if fs > 0 else (1.0 / 133.0)

    x_raw = _clean_signal(df_norm["x"])
    y_raw = _clean_signal(df_norm["y"])
    x = x_raw.copy()
    y = y_raw.copy()
    pressure = _clean_signal(df_norm["pressure"])

    if len(x) >= 7:
        x = savgol_filter(x, window_length=7, polyorder=3)
        y = savgol_filter(y, window_length=7, polyorder=3)

    dx = np.diff(x, prepend=x[0])
    dy = np.diff(y, prepend=y[0])
    displacement = np.sqrt(dx**2 + dy**2)

    vel_h = dx / dt
    vel_v = dy / dt
    velocity = np.sqrt(vel_h**2 + vel_v**2)

    acc_h = np.gradient(vel_h, dt)
    acc_v = np.gradient(vel_v, dt)
    acceleration = np.sqrt(acc_h**2 + acc_v**2)

    jerk_h = np.gradient(acc_h, dt)
    jerk_v = np.gradient(acc_v, dt)
    jerk = np.sqrt(jerk_h**2 + jerk_v**2)

    pressure_d = np.gradient(pressure, dt)
    moment = np.abs(x_raw * vel_v - y_raw * vel_h)

    out = {
        "x": x_raw,
        "y": y_raw,
        "displacement": displacement,
        "displacement_h": dx,
        "displacement_v": dy,
        "velocity": velocity,
        "velocity_h": vel_h,
        "velocity_v": vel_v,
        "acceleration": acceleration,
        "acceleration_h": acc_h,
        "acceleration_v": acc_v,
        "jerk": jerk,
        "jerk_h": jerk_h,
        "jerk_v": jerk_v,
        "pressure": pressure,
        "pressure_d": pressure_d,
        "tilt": _clean_signal(df_norm["tilt"]),
        "azimuth": _clean_signal(df_norm["azimuth"]),
        "moment": moment,
    }
    result = pd.DataFrame(out)
    result["time"] = df_norm["time"].values
    return result
