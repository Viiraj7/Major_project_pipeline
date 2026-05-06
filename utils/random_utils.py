import random

from config import MAX_CONFIDENCE, MIN_CONFIDENCE


def generate_confidence(min_value: float = MIN_CONFIDENCE, max_value: float = MAX_CONFIDENCE) -> float:
    if min_value > max_value:
        raise ValueError("MIN_CONFIDENCE cannot be greater than MAX_CONFIDENCE.")
    return round(random.uniform(min_value, max_value), 4)
