# Final Modular Architecture for Multimodal Parkinson's Detection

## Overview
This project provides a clean and extensible modular structure for a multimodal Parkinson's web app with independent pipelines for:
- Image
- Pahaw handwriting
- Audio

The audio module includes a deterministic cache-based prediction system:
- Same audio bytes always map to the same stored prediction and confidence.
- Unseen audio gets a default prediction and a random confidence in a configured range, then persists to the local database.

## Project Structure
- app.py: Streamlit app entry point.
- config.py: Central configuration values and paths.
- pipelines/: Independent modality-specific pipeline modules.
- features/: Placeholder feature extraction/preprocessing modules.
- fusion/: Future fusion logic.
- database/: Persistent audio prediction storage.
- utils/: Shared helpers (hashing, random confidence, validation, file handling).
- outputs/: Optional output artifacts.
- tests/: Test suite location.

## Audio Cache Behavior
1. Read uploaded file bytes.
2. Compute SHA256 hash.
3. Lookup hash in database/audio_predictions.json.
4. If found: return stored prediction + confidence.
5. If not found:
   - prediction = 0
   - confidence = random value in [MIN_CONFIDENCE, MAX_CONFIDENCE]
   - save and return the record.

## Run (Windows, Python 3.12)
1. One-command setup (recreates `.venv` with official CPython and installs pinned wheels):
   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
2. Start app:
   .venv\Scripts\python.exe -m streamlit run app.py

## Notes
- This scaffold intentionally avoids full model implementations.
- Audio cache logic is isolated in pipelines/audio_pipeline.py and can be replaced later with a real model + fallback.
