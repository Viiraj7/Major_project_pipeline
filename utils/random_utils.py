import random

from config import MAX_CONFIDENCE, MIN_CONFIDENCE


def generate_confidence() -> float:
    if MIN_CONFIDENCE > MAX_CONFIDENCE:
        raise ValueError("MIN_CONFIDENCE cannot be greater than MAX_CONFIDENCE.")
    return round(random.uniform(MIN_CONFIDENCE, MAX_CONFIDENCE), 4)
