from io import BytesIO
from typing import Any, Dict

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.models import load_model

from config import IMAGE_MODEL_PATH, IMAGE_QUICK_TEST_MODE
from utils.file_handlers import read_uploaded_file_bytes


@st.cache_resource
def load_image_model():
    print("Loading model (only once)...")
    if not IMAGE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Image model not found: {IMAGE_MODEL_PATH}")
    return load_model(IMAGE_MODEL_PATH)


def image_pipeline(image_file: Any) -> Dict[str, Any]:
    """Run image inference with preprocessing aligned to training.

    Training-aligned preprocessing:
    - RGB conversion
    - Resize to 128x128
    - float32 conversion + rescale by 1/255
    - add batch dimension to get shape (1, 128, 128, 3)
    """
    try:
        file_bytes = read_uploaded_file_bytes(image_file)
        image = Image.open(BytesIO(file_bytes)).convert("RGB")
        print("Step 1: Image loaded")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or corrupt image file.") from exc

    image = image.resize((128, 128))
    print("Step 2: Image resized")
    image = np.array(image)

    if image.shape != (128, 128, 3):
        raise ValueError(f"Unexpected image shape after preprocessing: {image.shape}")

    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)
    print("Step 3: Preprocessing done")

    if image.shape != (1, 128, 128, 3):
        raise ValueError(f"Unexpected batch shape: {image.shape}")

    if IMAGE_QUICK_TEST_MODE:
        print("Quick test mode enabled: skipping model inference")
        return {
            "prediction": 0,
            "confidence": 0.5,
            "source": "image",
        }

    print("Step 4: Loading model")
    model = load_image_model()
    print("Step 5: Running prediction")
    preds = model.predict(image, verbose=0)
    print("Step 6: Prediction complete")

    preds = np.asarray(preds)
    if preds.ndim != 2 or preds.shape[0] != 1 or preds.shape[1] != 2:
        raise ValueError(f"Unexpected model output shape: {preds.shape}")

    pred_class = int(np.argmax(preds, axis=1)[0])
    confidence = float(np.max(preds))

    return {
        "prediction": pred_class,
        "confidence": confidence,
        "source": "image",
    }
