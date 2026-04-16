from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Mapping

import joblib
import numpy as np
import pandas as pd

from config import PAHAW_MODELS_DIR
from features.pahaw_features import extract_pahaw_features
from utils.feature_selection import load_task_feature_groups

TASK_IDS = tuple(range(1, 9))
VIEW_ORDER = ["kinematic", "pressure", "angle", "moment"]
MODEL_GLOB = "*.pkl"


@lru_cache(maxsize=None)
def load_task_model_bundles(task_id: int) -> Dict[str, Dict[str, Any]]:
    """Load all saved model bundles for one task and map them by feature view."""
    task_dir = Path(PAHAW_MODELS_DIR) / f"task{task_id}"
    if not task_dir.exists():
        raise FileNotFoundError(f"Missing task directory: {task_dir}")

    bundles: Dict[str, Dict[str, Any]] = {}
    for model_path in sorted(task_dir.glob(MODEL_GLOB)):
        bundle = joblib.load(model_path)
        if not isinstance(bundle, dict):
            raise TypeError(f"Unexpected model bundle format in {model_path}")

        view = bundle.get("view")
        if view not in VIEW_ORDER:
            name = model_path.stem.lower()
            for candidate in VIEW_ORDER:
                if candidate in name:
                    view = candidate
                    break

        if view not in VIEW_ORDER:
            raise ValueError(f"Could not determine model view for {model_path}")

        bundles[str(view)] = bundle

    missing_views = [view for view in VIEW_ORDER if view not in bundles]
    if missing_views:
        raise ValueError(f"Task {task_id} is missing model bundles for: {', '.join(missing_views)}")

    return bundles


@lru_cache(maxsize=None)
def load_pahaw_models() -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load all task model bundles and cache them in memory."""
    loaded_models: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for task_id in TASK_IDS:
        try:
            loaded_models[f"task{task_id}"] = load_task_model_bundles(task_id)
        except Exception:
            continue
    return loaded_models


def _prepare_model_input(feature_df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    missing_columns = [column for column in feature_names if column not in feature_df.columns]
    if missing_columns:
        raise ValueError(f"Missing required features: {', '.join(missing_columns)}")

    input_df = feature_df.loc[:, feature_names].copy()
    return input_df.astype(float)


def _coerce_task_name(task_name: str | int) -> str:
    if isinstance(task_name, int):
        return f"task{task_name}"

    normalized = str(task_name).strip().lower()
    if normalized.isdigit():
        return f"task{normalized}"
    if not normalized.startswith("task"):
        normalized = f"task{normalized}"
    return normalized


def _materialize_task_file(task_name: str, file_input: Any, temp_dir: Path) -> Path:
    if isinstance(file_input, (str, Path)):
        return Path(file_input)

    filename = getattr(file_input, "name", "") or f"{task_name}.svc"
    suffix = Path(filename).suffix or ".svc"
    temp_path = temp_dir / f"{task_name}{suffix}"

    if hasattr(file_input, "getbuffer"):
        temp_path.write_bytes(file_input.getbuffer())
    elif hasattr(file_input, "read"):
        data = file_input.read()
        if isinstance(data, str):
            data = data.encode("utf-8")
        temp_path.write_bytes(data)
    else:
        raise TypeError(f"Unsupported file input for {task_name}")

    return temp_path


def _predict_view(feature_df: pd.DataFrame, task_id: int, view: str, feature_names: list[str]) -> Dict[str, object]:
    bundle = load_task_model_bundles(task_id)[view]
    model = bundle["model"]
    scaler = bundle.get("scaler")
    bundle_features = list(bundle.get("features", feature_names))

    if bundle_features != feature_names:
        raise ValueError(f"Feature order mismatch for task {task_id}, view '{view}'")

    input_df = _prepare_model_input(feature_df, feature_names)
    input_array = input_df.to_numpy(dtype=float)

    if scaler is not None:
        input_array = scaler.transform(input_array)

    probabilities = model.predict_proba(input_array)[0]
    prediction = int(model.predict(input_array)[0])

    return {
        "view": view,
        "prediction": prediction,
        "probabilities": np.asarray(probabilities, dtype=float),
        "feature_names": feature_names,
    }


def _aggregate_task_predictions(predictions: list[int], confidences: list[float]) -> tuple[int, float]:
    task_pred = round(sum(predictions) / len(predictions))
    task_conf = sum(confidences) / len(confidences)
    return int(task_pred), float(task_conf)


def _predict_single_task(task_id: int, file_path: str | Path) -> Dict[str, object]:
    full_feature_df = extract_pahaw_features(file_path)
    feature_groups = load_task_feature_groups(task_id)

    predictions: list[int] = []
    confidences: list[float] = []

    for view in VIEW_ORDER:
        result = _predict_view(full_feature_df, task_id, view, feature_groups[view])
        predictions.append(int(result["prediction"]))
        confidences.append(float(np.max(result["probabilities"])))

    task_prediction, task_confidence = _aggregate_task_predictions(predictions, confidences)
    return {
        "task": f"task{task_id}",
        "prediction": task_prediction,
        "confidence": task_confidence,
    }


def _final_aggregate(task_results: list[tuple[int, float]]) -> Dict[str, object]:
    weights = [confidence for _, confidence in task_results]
    final_score = sum(prediction * confidence for prediction, confidence in task_results) / sum(weights)
    final_prediction = round(final_score)
    final_confidence = sum(weights) / len(weights)
    return {
        "prediction": int(final_prediction),
        "confidence": float(final_confidence),
        "source": "pahaw",
    }


def predict_pahaw(task_files: Mapping[str, Any]) -> Dict[str, object]:
    """Run Pahaw inference across up to eight tasks and aggregate the task results."""
    if not task_files:
        raise ValueError("No task files were provided")

    load_pahaw_models()

    task_results: list[tuple[int, float]] = []

    with TemporaryDirectory() as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        for task_name, file_input in task_files.items():
            normalized_task_name = _coerce_task_name(task_name)
            if normalized_task_name not in {f"task{task_id}" for task_id in TASK_IDS}:
                continue

            if file_input is None:
                continue

            task_id = int(normalized_task_name.removeprefix("task"))

            try:
                task_file_path = _materialize_task_file(normalized_task_name, file_input, temp_dir)
                task_result = _predict_single_task(task_id, task_file_path)
                task_results.append((int(task_result["prediction"]), float(task_result["confidence"])))
            except Exception:
                continue

    if not task_results:
        raise ValueError("No valid task predictions could be produced")

    return _final_aggregate(task_results)


def predict_task1_pahaw(file_path: str | Path) -> Dict[str, object]:
    """Backward-compatible entry point for task-1 Pahaw prediction."""
    return predict_pahaw({"task1": file_path})


def pahaw_pipeline(file_path: str | Path) -> Dict[str, object]:
    """Backward-compatible entry point for task-1 Pahaw prediction."""
    return predict_task1_pahaw(file_path)