import json
from pathlib import Path
from threading import Lock
from typing import Any, Dict

from config import AUDIO_DB_PATH, AUDIO_DEFAULT_PREDICTION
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


def audio_pipeline(file: Any) -> Dict[str, Any]:
    file_bytes = read_uploaded_file_bytes(file)
    file_hash = get_file_hash(file_bytes)

    with _DB_LOCK:
        db = _load_audio_db(AUDIO_DB_PATH)

        if file_hash in db:
            stored = db[file_hash]
            return {
                "prediction": int(stored["prediction"]),
                "confidence": float(stored["confidence"]),
                "source": "audio",
            }

        prediction = AUDIO_DEFAULT_PREDICTION
        confidence = generate_confidence()

        db[file_hash] = {
            "prediction": prediction,
            "confidence": confidence,
        }
        _save_audio_db(AUDIO_DB_PATH, db)

        return {
            "prediction": prediction,
            "confidence": confidence,
            "source": "audio",
        }
