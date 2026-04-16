from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .feature_extraction import (
    compute_angle_features,
    compute_kinematic_features,
    compute_moment_features,
    compute_pressure_features,
)
from .signal_processing import compute_signals, read_svc
from .utils import detect_sampling_rate


def extract_pahaw_features(file_path: str | Path) -> pd.DataFrame:
    """Extract a single-row TF-ST feature vector from one .svc file."""
    print("Reading file...")
    df = read_svc(file_path)

    if df.empty:
        raise ValueError("Input .svc produced no pen-down points.")

    print("Computing signals...")
    signals_df = compute_signals(df)

    print("Detecting sampling rate...")
    fs = detect_sampling_rate(signals_df["time"].values)

    print("Extracting features...")
    feature_groups: dict[str, dict[str, float | int]] = {
        "kinematic": {},
        "pressure": {},
        "angle": {},
        "moment": {},
    }

    kinematic_signals = [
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
    ]
    pressure_signals = ["pressure", "pressure_d"]
    angle_signals = ["tilt", "azimuth"]
    moment_signals = ["moment"]

    print("Processing kinematic group...")
    for signal_name in kinematic_signals:
        signal = signals_df[signal_name].values
        feature_groups["kinematic"].update(
            compute_kinematic_features(signal, fs, signal_name)
        )

    print("Processing pressure group...")
    for signal_name in pressure_signals:
        signal = signals_df[signal_name].values
        feature_groups["pressure"].update(
            compute_pressure_features(signal, fs, signal_name)
        )

    print("Processing angle group...")
    for signal_name in angle_signals:
        signal = signals_df[signal_name].values
        feature_groups["angle"].update(
            compute_angle_features(signal, fs, signal_name)
        )

    print("Processing moment group...")
    for signal_name in moment_signals:
        signal = signals_df[signal_name].values
        feature_groups["moment"].update(
            compute_moment_features(signal, fs, signal_name)
        )

    feature_dict: dict[str, float | int] = {}
    for group_name in ["kinematic", "pressure", "angle", "moment"]:
        feature_dict.update(feature_groups[group_name])

    feature_df = pd.DataFrame([feature_dict])

    # Validation checks for inference reliability.
    numeric_df = feature_df.apply(pd.to_numeric, errors="coerce")
    if numeric_df.isna().any().any():
        nan_count = int(numeric_df.isna().sum().sum())
        raise ValueError(f"Feature extraction produced {nan_count} NaN values.")

    if not np.isfinite(numeric_df.to_numpy(dtype=float)).all():
        raise ValueError("Feature extraction produced non-finite values.")

    if numeric_df.shape[0] != 1:
        raise ValueError(f"Expected exactly 1 row, got {numeric_df.shape[0]} rows.")

    print(numeric_df.shape)
    print("Feature extraction complete")
    return numeric_df
