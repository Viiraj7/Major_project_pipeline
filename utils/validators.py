from pathlib import Path


def is_wav_file(file_name: str) -> bool:
    return Path(file_name).suffix.lower() == ".wav"
