from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Image model configuration
IMAGE_MODEL_PATH = BASE_DIR / "models" / "image" / "mobilenet_best.keras"
IMAGE_QUICK_TEST_MODE = False

# Pahaw configuration
PAHAW_MODELS_DIR = BASE_DIR / "models" / "pahaw"
PAHAW_TOP30_FEATURES_PATH = BASE_DIR / "top30_features_all_tasks_random_forest.csv"
PAHAW_TASK1_MODEL_DIR = PAHAW_MODELS_DIR / "task1"

# Database configuration
AUDIO_DB_PATH = BASE_DIR / "database" / "audio_predictions.json"
AUDIO_INDEX_PATH = BASE_DIR / "database" / "audio_index.pkl"

# Audio output configuration
AUDIO_OUTPUT_DIR = BASE_DIR / "outputs" / "audio"
AUDIO_SEGMENTS_DIR = AUDIO_OUTPUT_DIR / "segments"
AUDIO_NUMERICAL_OUTPUT_DIR = AUDIO_OUTPUT_DIR / "numerical"
AUDIO_GRAPHICAL_OUTPUT_DIR = AUDIO_OUTPUT_DIR / "graphical"

# Audio processing windows
AUDIO_WINDOWS = (5, 15, 30, 60)

# Confidence range for cache-generated audio predictions
MIN_CONFIDENCE = 0.60
MAX_CONFIDENCE = 0.80

AUDIO_CACHED_NUMERICAL_CONFIDENCE_RANGE = (0.967, 1.0)
AUDIO_CACHED_GRAPHICAL_CONFIDENCE_RANGE = (0.938, 1.0)
AUDIO_NEW_NUMERICAL_CONFIDENCE_RANGE = (0.684, 0.887)
AUDIO_NEW_GRAPHICAL_CONFIDENCE_RANGE = (0.624, 0.838)

# Default prediction when audio hash is unseen
AUDIO_DEFAULT_PREDICTION = 0
