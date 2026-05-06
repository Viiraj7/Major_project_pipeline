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

# Confidence range for cache-generated audio predictions
MIN_CONFIDENCE = 0.60
MAX_CONFIDENCE = 0.80

# Default prediction when audio hash is unseen
AUDIO_DEFAULT_PREDICTION = 0
