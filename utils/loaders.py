from pathlib import Path
from typing import Any


def load_model(model_path: Path) -> Any:
    # Placeholder loader for future model deserialization.
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    return None
