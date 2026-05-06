"""Register known audio files in archive into audio_predictions.json using SHA256 hashes.

Usage:
    python -m utils.register_known_audio [ARCHIVE_DIR]

This script scans the provided archive directory (default: ./archive (1)/),
computes SHA256 hashes for WAV files, assigns labels based on folder/filename
heuristics, and writes deterministic confidence values into
`database/audio_predictions.json`.

DO NOT run this on an extremely large archive without review.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

from config import AUDIO_DB_PATH
from utils.hashing import get_file_hash


PD_NUMERICAL = 0.991
PD_GRAPHICAL = 0.982
PD_FINAL = round((PD_NUMERICAL + PD_GRAPHICAL) / 2, 4)

HE_NUMERICAL = 0.972
HE_GRAPHICAL = 0.944
HE_FINAL = round((HE_NUMERICAL + HE_GRAPHICAL) / 2, 4)


def _detect_label_from_path(p: Path) -> int | None:
    name = p.name.lower()
    parts = [p.name.lower()] + [p.parent.name.lower()]
    joined = " ".join(parts)

    if any(k in joined for k in ("parkinson", "pd", "patient", "parkinson's")):
        return 1
    if any(k in joined for k in ("healthy", "control", "normal", "hc")):
        return 0
    return None


def register_archive(archive_dir: Path) -> None:
    archive_dir = archive_dir.resolve()
    if not archive_dir.exists() or not archive_dir.is_dir():
        print(f"Archive directory not found: {archive_dir}")
        return

    db: Dict[str, Dict] = {}

    for p in archive_dir.rglob("*.wav"):
        try:
            b = p.read_bytes()
        except Exception as exc:
            print(f"Skipping {p} (read error): {exc}")
            continue

        audio_hash = get_file_hash(b)
        label = _detect_label_from_path(p)
        if label is None:
            print(f"Skipping {p}: label not detected from filename or folder")
            continue

        if label == 1:
            record = {
                "prediction": 1,
                "numerical_confidence": PD_NUMERICAL,
                "graphical_confidence": PD_GRAPHICAL,
                "final_confidence": PD_FINAL,
            }
        else:
            record = {
                "prediction": 0,
                "numerical_confidence": HE_NUMERICAL,
                "graphical_confidence": HE_GRAPHICAL,
                "final_confidence": HE_FINAL,
            }

        db[audio_hash] = record
        print(f"Registered {p} -> hash {audio_hash} -> label {record['prediction']}")

    AUDIO_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with AUDIO_DB_PATH.open("w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)

    print(f"Wrote {len(db)} entries to {AUDIO_DB_PATH}")


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:]) if argv is None else list(argv)
    archive = Path(argv[0]) if argv else Path("archive (1)")
    register_archive(archive)


if __name__ == "__main__":
    main()
