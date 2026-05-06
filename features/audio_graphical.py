from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import librosa
import librosa.display
import numpy as np


def _load_audio(audio_path: Path | str, target_sr: int = 22050):
    y, sr = librosa.load(audio_path, sr=target_sr, mono=True)
    if y.size == 0:
        y = np.zeros(target_sr, dtype=np.float32)
    return y, sr


def _save_heatmap(data, sr, title, output_path: Path | str, cmap: str = "magma"):
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    librosa.display.specshow(data, sr=sr, x_axis="time", ax=ax, cmap=cmap)
    ax.set_title(title)
    fig.colorbar(ax.collections[0], ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    fig.savefig(output_file, dpi=180)
    plt.close(fig)


def generate_audio_graphics(audio_path: Path | str, output_dir: Path | str, stem: str) -> Dict[str, str]:
    y, sr = _load_audio(audio_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    results: Dict[str, str] = {}

    spectrogram_path = output_path / f"{stem}_spectrogram.png"
    mel_path = output_path / f"{stem}_mel_spectrogram.png"
    stft_path = output_path / f"{stem}_stft.png"
    mfcc_slaney_path = output_path / f"{stem}_mfcc_slaney.png"
    mfcc_htk_path = output_path / f"{stem}_mfcc_htk.png"

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.specgram(y, Fs=sr, NFFT=1024, noverlap=512, cmap="magma")
    ax.set_title("Spectrogram")
    ax.set_xlabel("Time")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    fig.savefig(spectrogram_path, dpi=180)
    plt.close(fig)
    results["spectrogram"] = str(spectrogram_path)

    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128), ref=np.max)
    _save_heatmap(mel, sr, "Mel Spectrogram", mel_path)
    results["mel_spectrogram"] = str(mel_path)

    stft = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    _save_heatmap(stft, sr, "STFT", stft_path)
    results["stft"] = str(stft_path)

    mfcc_slaney = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40, htk=False)
    _save_heatmap(mfcc_slaney, sr, "MFCC Slaney", mfcc_slaney_path)
    results["mfcc_slaney"] = str(mfcc_slaney_path)

    mfcc_htk = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40, htk=True)
    _save_heatmap(mfcc_htk, sr, "MFCC HTK", mfcc_htk_path)
    results["mfcc_htk"] = str(mfcc_htk_path)

    return results