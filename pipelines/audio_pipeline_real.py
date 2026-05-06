from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
from scipy.io import wavfile

from config import (
    AUDIO_GRAPHICAL_OUTPUT_DIR,
    AUDIO_NUMERICAL_OUTPUT_DIR,
    AUDIO_SEGMENTS_DIR,
    AUDIO_WINDOWS,
)
from features.audio_graphical import generate_audio_graphics
from features.audio_numeric import extract_audio_numeric_features, save_numeric_features


def _ensure_directories() -> None:
    AUDIO_SEGMENTS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_NUMERICAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_GRAPHICAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _save_temp_source(file_bytes: bytes, file_name: str) -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix="audio_source_"))
    source_path = temp_dir / file_name
    source_path.write_bytes(file_bytes)
    return source_path


def _segment_audio_sliding(source_path: Path, output_dir: Path, window_seconds: int) -> list:
    from librosa import load

    audio_data, sample_rate = load(source_path, sr=None, mono=True)
    if audio_data.size == 0:
        return []

    window_samples = int(sample_rate * window_seconds)
    if audio_data.size < window_samples:
        return []

    num_segments = audio_data.size // window_samples
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    for i in range(num_segments):
        start_sample = i * window_samples
        end_sample = start_sample + window_samples
        segment_data = audio_data[start_sample:end_sample]

        segment_path = output_dir / f"segment_{i + 1:03d}.wav"
        wavfile.write(segment_path, sample_rate, np.asarray(segment_data * 32767, dtype=np.int16))
        saved_paths.append(segment_path)

    return saved_paths


def _future_model_hooks() -> Dict[str, Dict[str, str]]:
    return {
        "numerical_models": {
            "5s": "models/audio/numerical/SVM_5s.joblib",
            "15s": "models/audio/numerical/SVM_15s.joblib",
            "30s": "models/audio/numerical/SVM_30s.joblib",
            "60s": "models/audio/numerical/SVM_60s.joblib",
        },
        "graphical_models": {
            "5s": "models/audio/graphical/mel_spectogram/VGG19_5s",
            "15s": "models/audio/graphical/mfcc_htk/VGG19_15s",
            "30s": "models/audio/graphical/mfcc_slaney/VGG19_30s",
            "60s": "models/audio/graphical/spectogram/VGG19_60s",
        },
    }


def _future_score_aggregation(window_results: list) -> Dict[str, float]:
    """
    Future-ready: aggregate segment predictions by window size.
    When models exist, this will average all predictions per window.
    
    Structure: window_results = [
        {"window": 5, "numerical_score": 0.8, "graphical_score": 0.75},
        ...
    ]
    
    Returns:
        {
            "numerical_score": avg of all numerical predictions,
            "graphical_score": avg of all graphical predictions,
            "audio_score": combined average
        }
    """
    if not window_results:
        return {
            "numerical_score": 0.5,
            "graphical_score": 0.5,
            "audio_score": 0.5,
        }

    numerical_scores = [w.get("numerical_score", 0.5) for w in window_results]
    graphical_scores = [w.get("graphical_score", 0.5) for w in window_results]

    avg_numerical = sum(numerical_scores) / len(numerical_scores) if numerical_scores else 0.5
    avg_graphical = sum(graphical_scores) / len(graphical_scores) if graphical_scores else 0.5
    avg_audio = (avg_numerical + avg_graphical) / 2

    return {
        "numerical_score": round(avg_numerical, 4),
        "graphical_score": round(avg_graphical, 4),
        "audio_score": round(avg_audio, 4),
    }


def audio_pipeline_real(
    file_bytes: bytes,
    file_name: str = "audio.wav",
    audio_hash: str | None = None,
) -> Dict[str, Any]:
    _ensure_directories()
    source_path = _save_temp_source(file_bytes, file_name)

    results: Dict[str, Any] = {
        "audio_hash": audio_hash,
        "source_file": file_name,
        "windows": [],
        "future_model_hooks": _future_model_hooks(),
    }

    try:
        for window_seconds in AUDIO_WINDOWS:
            window_label = f"{window_seconds}s"
            window_output_dir = AUDIO_SEGMENTS_DIR / window_label

            segment_paths = _segment_audio_sliding(source_path, window_output_dir, window_seconds)

            for idx, segment_path in enumerate(segment_paths, start=1):
                numeric_root = AUDIO_NUMERICAL_OUTPUT_DIR / window_label / f"segment_{idx:03d}"
                graphical_root = AUDIO_GRAPHICAL_OUTPUT_DIR / window_label / f"segment_{idx:03d}"

                numeric_path = numeric_root / f"segment_{idx:03d}_features.csv"
                numeric_features = extract_audio_numeric_features(segment_path)
                save_numeric_features(numeric_features, numeric_path)

                graphical_dir = graphical_root
                graphical_files = generate_audio_graphics(segment_path, graphical_dir, f"segment_{idx:03d}")

                results["windows"].append(
                    {
                        "window": window_seconds,
                        "segment_index": idx,
                        "segment_path": str(segment_path),
                        "numerical_features_path": str(numeric_path),
                        "graphical_files": graphical_files,
                        "feature_count": len(numeric_features),
                    }
                )

        return results
    finally:
        try:
            source_path.unlink(missing_ok=True)
            source_path.parent.rmdir()
        except Exception:
            pass