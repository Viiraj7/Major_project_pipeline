from __future__ import annotations

from typing import Any, Dict, Iterable, Tuple


def _result_confidence(result: Dict[str, Any]) -> float:
    confidence = result.get("confidence")
    if confidence is None:
        confidence = result.get("final_confidence")
    return float(confidence or 0.0)


def aggregate_results(
    image_result: Dict[str, Any] | None = None,
    pahaw_result: Dict[str, Any] | None = None,
    audio_result: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    candidates: list[Tuple[str, Dict[str, Any]]] = []

    if image_result:
        candidates.append(("image", image_result))
    if pahaw_result:
        candidates.append(("pahaw", pahaw_result))
    if audio_result:
        candidates.append(("audio", audio_result))

    if not candidates:
        raise ValueError("At least one modality result is required for aggregation.")

    source, best_result = max(candidates, key=lambda item: _result_confidence(item[1]))

    return {
        "prediction": int(best_result["prediction"]),
        "confidence": _result_confidence(best_result),
        "source": source,
    }