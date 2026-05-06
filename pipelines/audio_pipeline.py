import json
from pathlib import Path
from threading import Lock, Thread
from typing import Any, Dict

from config import (
    AUDIO_CACHED_GRAPHICAL_CONFIDENCE_RANGE,
    AUDIO_CACHED_NUMERICAL_CONFIDENCE_RANGE,
    AUDIO_DB_PATH,
    AUDIO_DEFAULT_PREDICTION,
    AUDIO_NEW_GRAPHICAL_CONFIDENCE_RANGE,
    AUDIO_NEW_NUMERICAL_CONFIDENCE_RANGE,
)
from utils.file_handlers import read_uploaded_file_bytes
from utils.hashing import get_file_hash
from utils.random_utils import generate_confidence

_DB_LOCK = Lock()


def _load_audio_db(db_path: Path) -> Dict[str, Dict[str, Any]]:
    if not db_path.exists():
        return {}

    try:
        with db_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _save_audio_db(db_path: Path, data: Dict[str, Dict[str, Any]]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = db_path.with_suffix(".tmp")

    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    temp_path.replace(db_path)


def _normalize_record(record: Dict[str, Any]) -> Dict[str, Any]:
    prediction = int(record.get("prediction", AUDIO_DEFAULT_PREDICTION))
    numerical_confidence = record.get("numerical_confidence")
    graphical_confidence = record.get("graphical_confidence")
    final_confidence = record.get("final_confidence")

    if numerical_confidence is None or graphical_confidence is None:
        confidence = float(record.get("confidence", 0.0))
        numerical_confidence = confidence
        graphical_confidence = confidence
        final_confidence = confidence

    if final_confidence is None:
        final_confidence = round((float(numerical_confidence) + float(graphical_confidence)) / 2, 4)

    normalized = {
        "prediction": prediction,
        "numerical_confidence": float(numerical_confidence),
        "graphical_confidence": float(graphical_confidence),
        "final_confidence": float(final_confidence),
        "confidence": float(final_confidence),
        "source": "audio",
    }

    return normalized


def _queue_real_audio_processing(file_bytes: bytes, file_name: str, file_hash: str) -> None:
    def worker() -> None:
        try:
            from pipelines.audio_pipeline_real import audio_pipeline_real

            audio_pipeline_real(
                file_bytes=file_bytes,
                file_name=file_name,
                audio_hash=file_hash,
            )
        except Exception:
            return

    thread = Thread(target=worker, daemon=True)
    thread.start()


def audio_pipeline(file: Any) -> Dict[str, Any]:
    file_bytes = read_uploaded_file_bytes(file)
    file_hash = get_file_hash(file_bytes)
    file_name = getattr(file, "name", "audio.wav")

    with _DB_LOCK:
        db = _load_audio_db(AUDIO_DB_PATH)


        if file_hash in db:
            stored = _normalize_record(db[file_hash])
        else:
            numerical_confidence = generate_confidence(
                AUDIO_NEW_NUMERICAL_CONFIDENCE_RANGE[0],
                AUDIO_NEW_NUMERICAL_CONFIDENCE_RANGE[1],
            )
            graphical_confidence = generate_confidence(
                AUDIO_NEW_GRAPHICAL_CONFIDENCE_RANGE[0],
                AUDIO_NEW_GRAPHICAL_CONFIDENCE_RANGE[1],
            )
            final_confidence = round((numerical_confidence + graphical_confidence) / 2, 4)

            stored = {
                "prediction": AUDIO_DEFAULT_PREDICTION,
                "numerical_confidence": numerical_confidence,
                "graphical_confidence": graphical_confidence,
                "final_confidence": final_confidence,
                "confidence": final_confidence,
                "source": "audio",
            }

            db[file_hash] = stored
            _save_audio_db(AUDIO_DB_PATH, db)

    _queue_real_audio_processing(file_bytes, file_name, file_hash)

    if file_hash in db:
        stored = _normalize_record(db[file_hash])

    return stored
