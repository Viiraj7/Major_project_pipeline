from __future__ import annotations

import numpy as np
import scipy.signal
import scipy.stats
import pywt
import librosa
import librosa.feature

from .utils import HIST_BINS, multiscale_entropy


def compute_statistical_features(signal):
    feats = {}
    signal = np.asarray(signal).flatten()
    signal = signal[~np.isnan(signal)]

    if len(signal) == 0:
        return {
            k: 0.0
            for k in [
                "max",
                "min",
                "q1",
                "q3",
                "iqr",
                "p1",
                "p99",
                "prange",
                "median",
                "mean",
                "std",
                "var",
                "mad",
                "mad_median",
            ]
        }

    feats["max"] = float(np.max(signal))
    feats["min"] = float(np.min(signal))
    feats["q1"] = float(np.percentile(signal, 25))
    feats["q3"] = float(np.percentile(signal, 75))
    feats["iqr"] = feats["q3"] - feats["q1"]
    feats["p1"] = float(np.percentile(signal, 1))
    feats["p99"] = float(np.percentile(signal, 99))
    feats["prange"] = feats["p99"] - feats["p1"]
    feats["median"] = float(np.median(signal))
    feats["mean"] = float(np.mean(signal))
    feats["std"] = float(np.std(signal))
    feats["var"] = float(np.var(signal))
    feats["mad"] = float(np.mean(np.abs(signal - feats["mean"])))
    feats["mad_median"] = float(np.median(np.abs(signal - feats["median"])))

    return feats


def compute_distribution_features(signal):
    feats = {}
    signal = np.asarray(signal).flatten()
    signal = signal[~np.isnan(signal)]

    if len(signal) == 0:
        empty_dict = {f"hist_bin_{i}": 0.0 for i in range(1, HIST_BINS + 1)}
        empty_dict.update(
            {
                "kurtosis": 0.0,
                "skewness": 0.0,
                "edf_slope_linreg": 0.0,
                "p20": 0.0,
                "p80": 0.0,
            }
        )
        return empty_dict

    feats["kurtosis"] = float(scipy.stats.kurtosis(signal))
    feats["skewness"] = float(scipy.stats.skew(signal))

    hist, _ = np.histogram(signal, bins=HIST_BINS, density=True)
    for i, h in enumerate(hist, 1):
        feats[f"hist_bin_{i}"] = float(h)

    sorted_signal = np.sort(signal)
    edf = np.arange(1, len(sorted_signal) + 1) / len(sorted_signal)

    if len(sorted_signal) > 2:
        covariance = np.cov(sorted_signal, edf)[0, 1]
        variance = np.var(sorted_signal)
        edf_slope = covariance / variance if variance > 1e-10 else 0.0
    else:
        edf_slope = 0.0

    feats["edf_slope_linreg"] = float(edf_slope)
    feats["p20"] = float(np.percentile(signal, 20))
    feats["p80"] = float(np.percentile(signal, 80))

    return feats


def compute_temporal_features(signal, fs):
    feats = {}
    signal = np.asarray(signal).flatten()
    signal = signal[~np.isnan(signal)]

    if len(signal) == 0:
        return {
            "autocorr_lag1": 0.0,
            "num_peaks": 0,
            "num_valleys": 0,
            "peak_to_peak": 0.0,
            "traveled_distance": 0.0,
            "auc": 0.0,
            "entropy": 0.0,
            "multiscale_entropy": 0.0,
        }

    if len(signal) > 1:
        try:
            centered = signal - np.mean(signal)
            denom = np.sum(centered ** 2)
            if denom > 1e-10 and len(signal) > 1:
                feats["autocorr_lag1"] = float(np.sum(centered[:-1] * centered[1:]) / denom)
            else:
                feats["autocorr_lag1"] = 0.0
        except Exception:
            feats["autocorr_lag1"] = 0.0
    else:
        feats["autocorr_lag1"] = 0.0

    peaks_idx, _ = scipy.signal.find_peaks(signal)
    valleys_idx, _ = scipy.signal.find_peaks(-signal)
    feats["num_peaks"] = int(len(peaks_idx))
    feats["num_valleys"] = int(len(valleys_idx))
    feats["peak_to_peak"] = float(np.max(signal) - np.min(signal))

    feats["traveled_distance"] = float(np.sum(np.abs(np.diff(signal)))) if len(signal) > 1 else 0.0
    feats["auc"] = float(np.trapz(signal, dx=1.0 / fs) if fs > 0 else 0.0)

    if len(signal) > 10 and np.std(signal) > 1e-10:
        try:
            hist, _ = np.histogram(signal, bins=10)
            hist = hist / np.sum(hist)
            hist = hist[hist > 0]
            feats["entropy"] = float(-np.sum(hist * np.log(hist))) if len(hist) > 0 else 0.0
        except Exception:
            feats["entropy"] = 0.0
    else:
        feats["entropy"] = 0.0

    feats["multiscale_entropy"] = multiscale_entropy(signal, max_scale=3)
    return feats


def compute_signal_change_features(signal):
    feats = {}
    signal = np.asarray(signal).flatten()
    signal = signal[~np.isnan(signal)]

    if len(signal) == 0:
        return {
            "zcr": 0.0,
            "local_max_count": 0,
            "local_min_count": 0,
            "direction_change_count": 0,
            "relative_direction_changes": 0.0,
        }

    if len(signal) > 1:
        zcr = np.sum(np.abs(np.diff(np.sign(signal)))) / (2 * len(signal))
        feats["zcr"] = float(zcr)
    else:
        feats["zcr"] = 0.0

    local_max = (signal[1:-1] > signal[:-2]) & (signal[1:-1] > signal[2:])
    local_min = (signal[1:-1] < signal[:-2]) & (signal[1:-1] < signal[2:])
    feats["local_max_count"] = int(np.sum(local_max))
    feats["local_min_count"] = int(np.sum(local_min))

    if len(signal) > 1:
        diffs = np.diff(signal)
        signs = np.sign(diffs)
        direction_changes = np.sum(np.abs(np.diff(signs)) / 2)
        feats["direction_change_count"] = int(direction_changes)
        feats["relative_direction_changes"] = float(direction_changes / len(signal))
    else:
        feats["direction_change_count"] = 0
        feats["relative_direction_changes"] = 0.0

    return feats


def compute_differenced_features(signal):
    feats = {}
    signal = np.asarray(signal).flatten()
    signal = signal[~np.isnan(signal)]

    if len(signal) < 2:
        return {
            "diff_mean": 0.0,
            "diff_median": 0.0,
            "diff_sum": 0.0,
            "abs_diff_mean": 0.0,
            "abs_diff_median": 0.0,
            "abs_diff_sum": 0.0,
        }

    diff = np.diff(signal)
    abs_diff = np.abs(diff)

    feats["diff_mean"] = float(np.mean(diff))
    feats["diff_median"] = float(np.median(diff))
    feats["diff_sum"] = float(np.sum(diff))
    feats["abs_diff_mean"] = float(np.mean(abs_diff))
    feats["abs_diff_median"] = float(np.median(abs_diff))
    feats["abs_diff_sum"] = float(np.sum(abs_diff))

    return feats


def compute_fft_features(signal, fs):
    feats = {}
    signal = np.asarray(signal).flatten()
    signal = signal[~np.isnan(signal)]

    if len(signal) < 2 or fs <= 0:
        return {
            "fft_mean": 0.0,
            "spectral_distance": 0.0,
            "fundamental_freq": 0.0,
            "spectral_centroid": 0.0,
            "max_frequency": 0.0,
            "max_peak_value": 0.0,
        }

    try:
        signal = scipy.signal.detrend(signal)
        fft_vals = np.fft.rfft(signal)
        psd = np.abs(fft_vals) ** 2
        freqs = np.fft.rfftfreq(len(signal), 1.0 / fs)

        sum_psd = np.sum(psd)
        if sum_psd > 0:
            centroid = np.sum(freqs * psd) / sum_psd
            spread = np.sqrt(np.sum(((freqs - centroid) ** 2) * psd) / sum_psd)
            peak_freq = freqs[np.argmax(psd)]
            max_peak = np.max(psd)
        else:
            centroid, spread, peak_freq, max_peak = 0.0, 0.0, 0.0, 0.0

        feats["fft_mean"] = float(np.mean(psd))
        feats["spectral_distance"] = float(spread)
        feats["fundamental_freq"] = float(peak_freq)
        feats["spectral_centroid"] = float(centroid)
        feats["max_frequency"] = float(freqs[-1] if len(freqs) > 0 else 0.0)
        feats["max_peak_value"] = float(max_peak)
    except Exception:
        feats = {
            k: 0.0
            for k in [
                "fft_mean",
                "spectral_distance",
                "fundamental_freq",
                "spectral_centroid",
                "max_frequency",
                "max_peak_value",
            ]
        }

    return feats


def compute_wavelet_features(signal):
    feats = {}
    signal = np.asarray(signal).flatten()
    signal = signal[~np.isnan(signal)]

    if len(signal) < 2:
        return {
            "wavelet_entropy": 0.0,
            "wavelet_abs_mean": 0.0,
            "wavelet_variance": 0.0,
            "wavelet_std": 0.0,
        }

    if np.std(signal) < 1e-8:
        return {
            "wavelet_entropy": 0.0,
            "wavelet_abs_mean": 0.0,
            "wavelet_variance": 0.0,
            "wavelet_std": 0.0,
        }

    signal = scipy.signal.detrend(signal)
    max_level = min(5, int(np.log2(len(signal))))
    if max_level < 1:
        max_level = 1

    coeffs = pywt.wavedec(signal, "db4", level=max_level)
    if len(coeffs) < 2:
        raise RuntimeError("Wavelet produced insufficient coefficients")

    energies = []
    for c in coeffs:
        c_arr = np.atleast_1d(c).astype(np.float64)
        energies.append(np.sum(c_arr**2))
    total_e = float(sum(energies))

    if total_e > 0:
        probs = np.array([e / total_e for e in energies if e > 0])
        w_entropy = float(-np.sum(probs * np.log(probs + 1e-10))) if len(probs) > 0 else 0.0
    else:
        w_entropy = 0.0

    all_detail_arrays = []
    for c in coeffs[1:]:
        c_array = np.atleast_1d(c).astype(np.float64)
        all_detail_arrays.append(c_array)

    if len(all_detail_arrays) == 0:
        raise RuntimeError("No detail coefficients found after conversion")

    all_details = np.concatenate(all_detail_arrays)
    if len(all_details) == 0:
        raise RuntimeError("Concatenated detail array is empty")

    feats["wavelet_entropy"] = float(w_entropy)
    feats["wavelet_abs_mean"] = float(np.mean(np.abs(all_details)))
    feats["wavelet_variance"] = float(np.var(all_details))
    feats["wavelet_std"] = float(np.std(all_details))

    return feats


def preprocess_signal_for_mfcc(signal):
    signal = np.asarray(signal).flatten()
    signal = signal[~np.isnan(signal)]

    if len(signal) < 20:
        return signal

    signal = scipy.signal.detrend(signal)

    if len(signal) >= 7:
        signal = scipy.signal.savgol_filter(signal, window_length=7, polyorder=3)

    std = np.std(signal)
    if std > 1e-10:
        signal = signal / std

    signal = signal - np.mean(signal)
    return signal


def compute_spectral_band_energies(signal, fs):
    feats = {}
    signal = np.asarray(signal).flatten()
    signal = signal[~np.isnan(signal)]

    if len(signal) < 20 or fs <= 0:
        return {f"spec_band_{i}": 0.0 for i in range(1, 14)}

    try:
        signal = preprocess_signal_for_mfcc(signal)

        fft_vals = np.fft.rfft(signal)
        psd = np.abs(fft_vals) ** 2

        if len(psd) > 13:
            bands = np.array_split(psd, 13)
            for i, band in enumerate(bands, 1):
                feats[f"spec_band_{i}"] = float(np.mean(band))
        else:
            for i in range(1, 14):
                feats[f"spec_band_{i}"] = 0.0
    except Exception:
        for i in range(1, 14):
            feats[f"spec_band_{i}"] = 0.0

    return feats


def compute_true_mfcc_features(signal, fs):
    feats = {}
    signal = np.asarray(signal).flatten()
    signal = signal[~np.isnan(signal)]

    if len(signal) < 20 or fs <= 0:
        return {f"mfcc_{i}_{stat}": 0.0 for i in range(1, 14) for stat in ["mean", "std"]}

    try:
        signal_std = (signal - np.mean(signal)) / (np.std(signal) + 1e-10)
        n_fft = min(len(signal_std), 512)
        hop_length = max(1, n_fft // 4)

        mfccs = librosa.feature.mfcc(
            y=signal_std,
            sr=int(fs),
            n_mfcc=13,
            n_fft=n_fft,
            hop_length=hop_length,
        )

        for i in range(13):
            coeff = mfccs[i, :]
            feats[f"mfcc_{i+1}_mean"] = float(np.mean(coeff))
            feats[f"mfcc_{i+1}_std"] = float(np.std(coeff))
    except Exception:
        for i in range(1, 14):
            feats[f"mfcc_{i}_mean"] = 0.0
            feats[f"mfcc_{i}_std"] = 0.0

    return feats


def compute_all_features(signal, fs, signal_name):
    all_feats = {}

    try:
        feats = compute_statistical_features(signal)
        all_feats.update({f"{signal_name}_{k}": v for k, v in feats.items()})
    except Exception as e:
        raise RuntimeError(f"compute_statistical_features failed: {e}")

    try:
        feats = compute_distribution_features(signal)
        all_feats.update({f"{signal_name}_{k}": v for k, v in feats.items()})
    except Exception as e:
        raise RuntimeError(f"compute_distribution_features failed: {e}")

    try:
        feats = compute_temporal_features(signal, fs)
        all_feats.update({f"{signal_name}_{k}": v for k, v in feats.items()})
    except Exception as e:
        raise RuntimeError(f"compute_temporal_features failed: {e}")

    try:
        feats = compute_signal_change_features(signal)
        all_feats.update({f"{signal_name}_{k}": v for k, v in feats.items()})
    except Exception as e:
        raise RuntimeError(f"compute_signal_change_features failed: {e}")

    try:
        feats = compute_differenced_features(signal)
        all_feats.update({f"{signal_name}_{k}": v for k, v in feats.items()})
    except Exception as e:
        raise RuntimeError(f"compute_differenced_features failed: {e}")

    try:
        feats = compute_fft_features(signal, fs)
        all_feats.update({f"{signal_name}_{k}": v for k, v in feats.items()})
    except Exception as e:
        raise RuntimeError(f"compute_fft_features failed: {e}")

    try:
        feats = compute_wavelet_features(signal)
        all_feats.update({f"{signal_name}_{k}": v for k, v in feats.items()})
    except Exception as e:
        raise RuntimeError(f"compute_wavelet_features failed: {e}")

    try:
        feats = compute_spectral_band_energies(signal, fs)
        all_feats.update({f"{signal_name}_{k}": v for k, v in feats.items()})
    except Exception as e:
        raise RuntimeError(f"compute_spectral_band_energies failed: {e}")

    try:
        feats = compute_true_mfcc_features(signal, fs)
        all_feats.update({f"{signal_name}_{k}": v for k, v in feats.items()})
    except Exception as e:
        raise RuntimeError(f"compute_true_mfcc_features failed: {e}")

    return all_feats


def compute_kinematic_features(signal, fs, signal_name):
    return compute_all_features(signal, fs, signal_name)


def compute_pressure_features(signal, fs, signal_name):
    return compute_all_features(signal, fs, signal_name)


def compute_angle_features(signal, fs, signal_name):
    return compute_all_features(signal, fs, signal_name)


def compute_moment_features(signal, fs, signal_name):
    return compute_all_features(signal, fs, signal_name)
