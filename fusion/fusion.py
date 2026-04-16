from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def compute_adaptive_weights(predictions: Sequence[int]) -> List[float]:
    """Compute weights from the number of models predicting the same class."""
    total = len(predictions)
    if total == 0:
        return []

    weights: List[float] = []
    for prediction in predictions:
        same_count = sum(other_prediction == prediction for other_prediction in predictions)
        weights.append(same_count / total)
    return weights


def adaptive_weighted_sum(
    probabilities: Sequence[Sequence[float]],
    predictions: Sequence[int],
    normalize: bool = True,
) -> Dict[str, object]:
    """Fuse per-view class probabilities using the adaptive weighted sum rule."""
    if len(probabilities) != len(predictions):
        raise ValueError("probabilities and predictions must have the same length")

    if len(probabilities) == 0:
        raise ValueError("At least one prediction set is required for fusion")

    probability_arrays = [np.asarray(prob, dtype=float) for prob in probabilities]
    weights = np.asarray(compute_adaptive_weights(predictions), dtype=float)

    fused_raw = np.zeros_like(probability_arrays[0], dtype=float)
    for weight, prob in zip(weights, probability_arrays):
        fused_raw = fused_raw + weight * prob

    fused_scores = fused_raw.copy()
    if normalize:
        total_score = float(np.sum(fused_scores))
        if total_score > 0:
            fused_scores = fused_scores / total_score

    final_prediction = int(np.argmax(fused_scores))
    confidence = float(np.max(fused_scores))

    return {
        "prediction": final_prediction,
        "confidence": confidence,
        "raw_scores": fused_raw.tolist(),
        "normalized_scores": fused_scores.tolist(),
        "weights": weights.tolist(),
    }


def fuse_predictions(results: List[Dict]) -> Dict[str, object]:
    """Convenience wrapper when results already contain predictions and probabilities."""
    predictions = [int(result["prediction"]) for result in results]
    probabilities = [result["probabilities"] for result in results]
    fused = adaptive_weighted_sum(probabilities, predictions, normalize=True)
    fused["results"] = results
    return fused
