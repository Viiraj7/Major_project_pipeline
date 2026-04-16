from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd

from config import PAHAW_MODELS_DIR, PAHAW_TOP30_FEATURES_PATH

TASK_VIEWS = ("kinematic", "pressure", "angle", "moment")


def load_task_feature_groups(task_id: int, csv_path: str | Path = PAHAW_TOP30_FEATURES_PATH) -> Dict[str, List[str]]:
    """Load the top-30 feature names for each feature group in a task."""
    task_csv = Path(PAHAW_MODELS_DIR) / f"task{task_id}" / "top_features.csv"
    csv_file = task_csv if task_csv.exists() else Path(csv_path)
    df = pd.read_csv(csv_file)
    task_df = df[df["task"] == task_id].copy()

    if task_df.empty:
        raise ValueError(f"No feature selection rows found for task {task_id} in {csv_file}")

    feature_groups: Dict[str, List[str]] = {}
    for view in TASK_VIEWS:
        view_df = task_df[task_df["view"] == view].sort_values("rank")
        features = view_df["feature_name"].tolist()
        if len(features) == 0:
            raise ValueError(f"No features found for task {task_id}, view '{view}'")
        feature_groups[view] = features

    return feature_groups


def load_top_features(task_id: int, view: str, csv_path: str | Path = PAHAW_TOP30_FEATURES_PATH) -> List[str]:
    """Load the ordered top features for one task/view pair."""
    feature_groups = load_task_feature_groups(task_id, csv_path=csv_path)
    if view not in feature_groups:
        raise ValueError(f"Unknown view '{view}' for task {task_id}")
    return feature_groups[view]
