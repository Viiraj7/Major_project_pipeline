from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, Tuple

import librosa
import numpy as np


def _load_audio(audio_path: Path | str, target_sr: int = 22050) -> Tuple[np.ndarray, int]:
    audio_data, sample_rate = librosa.load(audio_path, sr=target_sr, mono=True)
    if audio_data.size == 0:
        audio_data = np.zeros(target_sr, dtype=np.float32)
    return audio_data.astype(np.float32), int(sample_rate)


def _mean_vector(matrix: np.ndarray) -> np.ndarray:
    if matrix.ndim == 1:
        return matrix.astype(np.float32)
    return np.mean(matrix, axis=1).astype(np.float32)


def _resample_bands(values: np.ndarray, target_count: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).flatten()
    if values.size == 0:
        return np.zeros(target_count, dtype=np.float32)

    bands = np.array_split(values, target_count)
    return np.array([float(np.mean(band)) if band.size else 0.0 for band in bands], dtype=np.float32)


def _scalar_stat(value: np.ndarray) -> float:
    value = np.asarray(value, dtype=np.float32)
    return float(np.mean(value)) if value.size else 0.0


def _prefix_features(prefix: str, values: Iterable[float]) -> Dict[str, float]:
    return {f"{prefix}_{index:02d}": float(value) for index, value in enumerate(values, start=1)}


def extract_audio_numeric_features(audio_path: Path | str) -> Dict[str, float]:
    y, sr = _load_audio(audio_path)
    features: Dict[str, float] = {}

    mfcc_slaney = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40, htk=False)
    mfcc_htk = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40, htk=True)
    mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    chroma_stft = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=12)
    stft_magnitude = np.abs(librosa.stft(y))
    cqt = librosa.feature.chroma_cqt(y=y, sr=sr, n_chroma=12)
    cens = librosa.feature.chroma_cens(y=y, sr=sr, n_chroma=12)
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
    spectral_flatness = librosa.feature.spectral_flatness(y=y)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    rms = librosa.feature.rms(y=y)
    zcr = librosa.feature.zero_crossing_rate(y)
    tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
    harmonic_tonnetz = librosa.feature.tonnetz(y=y, sr=sr)

    features.update(_prefix_features("mfcc_slaney", _mean_vector(mfcc_slaney)))
    features.update(_prefix_features("mfcc_htk", _mean_vector(mfcc_htk)))
    features.update(_prefix_features("mel", _mean_vector(mel_spectrogram)))
    features.update(_prefix_features("chroma_stft", _mean_vector(chroma_stft)))
    features.update(_prefix_features("stft_band", _resample_bands(np.mean(stft_magnitude, axis=1), 12)))
    features.update(_prefix_features("chroma_cqt", _mean_vector(cqt)))
    features.update(_prefix_features("chroma_cens", _mean_vector(cens)))
    features.update(_prefix_features("spectral_contrast", _mean_vector(spectral_contrast)))
    features["spectral_flatness"] = _scalar_stat(spectral_flatness)
    features["spectral_centroid"] = _scalar_stat(spectral_centroid)
    features["spectral_bandwidth"] = _scalar_stat(spectral_bandwidth)
    features["spectral_rolloff"] = _scalar_stat(spectral_rolloff)
    features["rms_energy"] = _scalar_stat(rms)
    features["zero_crossing_rate"] = _scalar_stat(zcr)
    features.update(_prefix_features("tonnetz", _mean_vector(tonnetz)))
    features.update(_prefix_features("harmonic_tonnetz", _mean_vector(harmonic_tonnetz)))

    return features


def save_numeric_features(features: Dict[str, float], output_csv_path: Path | str) -> None:
    output_path = Path(output_csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(features.keys())
        writer.writerow(features.values())