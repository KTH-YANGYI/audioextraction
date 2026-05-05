"""Audio feature extraction for short, broadband metal-impact events."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from .config import AudioFeatureConfig

EPS = 1e-10


@dataclass
class AudioFeatureTable:
    """Frame-wise audio features and the combined impact score."""

    times: np.ndarray
    impact_score: np.ndarray
    feature_scores: dict[str, np.ndarray]
    raw_features: dict[str, np.ndarray]

    def to_dataframe(self) -> pd.DataFrame:
        """Convert all frame-wise features to a dataframe."""

        data: dict[str, np.ndarray] = {"time_s": self.times, "impact_score": self.impact_score}
        data.update(self.feature_scores)
        for name, values in self.raw_features.items():
            data[f"{name}_raw"] = values
        return pd.DataFrame(data)


def robust_zscore(values: np.ndarray, clip: float = 8.0) -> np.ndarray:
    """Return a median/MAD robust z-score with finite, clipped output."""

    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return values
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median))
    if not np.isfinite(mad) or mad < EPS:
        q25, q75 = np.nanpercentile(values, [25, 75])
        scale = (q75 - q25) / 1.349
    else:
        scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < EPS:
        scale = np.nanstd(values)
    if not np.isfinite(scale) or scale < EPS:
        return np.zeros_like(values, dtype=np.float64)
    z = (values - median) / scale
    return np.clip(np.nan_to_num(z), -clip, clip)


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return np.asarray(values, dtype=np.float64)
    kernel = np.ones(int(window), dtype=np.float64) / float(window)
    return np.convolve(values, kernel, mode="same")


def _spectral_flux(magnitude: np.ndarray, mask: np.ndarray) -> np.ndarray:
    high = np.log1p(magnitude[mask, :])
    diff = np.diff(high, axis=1, prepend=high[:, :1])
    flux = np.maximum(diff, 0.0).mean(axis=0)
    return np.nan_to_num(flux)


def _spectral_flatness(magnitude: np.ndarray, mask: np.ndarray) -> np.ndarray:
    high = np.maximum(magnitude[mask, :], EPS)
    geometric = np.exp(np.mean(np.log(high), axis=0))
    arithmetic = np.mean(high, axis=0) + EPS
    return np.nan_to_num(geometric / arithmetic)


def _broadband_coverage(power: np.ndarray, freqs: np.ndarray, cfg: AudioFeatureConfig) -> np.ndarray:
    edges = np.linspace(cfg.broadband_min_freq, freqs[-1], cfg.broadband_bands + 1)
    band_values: list[np.ndarray] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (freqs >= lo) & (freqs < hi)
        if np.any(mask):
            band_values.append(np.mean(power[mask, :], axis=0))
    if not band_values:
        return np.zeros(power.shape[1], dtype=np.float64)
    bands = np.vstack(band_values)
    norm = bands / (np.max(bands, axis=0, keepdims=True) + EPS)
    coverage = np.mean(norm > 0.08, axis=0)
    return np.nan_to_num(coverage)


def compute_audio_features(
    audio: np.ndarray,
    sr: int,
    cfg: AudioFeatureConfig,
    time_offset_s: float = 0.0,
) -> AudioFeatureTable:
    """Compute impact-oriented audio features and a combined impact score.

    The score emphasizes short, broadband, high-frequency transients and
    penalizes sustained machine noise.
    """

    if audio.size == 0:
        raise ValueError("Audio is empty.")
    if sr != cfg.sample_rate:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=cfg.sample_rate)
        sr = cfg.sample_rate

    audio = np.asarray(audio, dtype=np.float32)
    audio = audio - float(np.mean(audio))
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak

    hop_length = max(1, int(round(cfg.hop_sec * sr)))
    stft = librosa.stft(
        audio,
        n_fft=cfg.n_fft,
        hop_length=hop_length,
        window="hann",
        center=True,
    )
    magnitude = np.abs(stft).astype(np.float64)
    power = magnitude**2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=cfg.n_fft)
    times = librosa.frames_to_time(
        np.arange(magnitude.shape[1]),
        sr=sr,
        hop_length=hop_length,
        n_fft=cfg.n_fft,
    )
    times = times + float(time_offset_s)

    rms_energy = np.sqrt(np.mean(power, axis=0) + EPS)
    total_energy = np.sum(power, axis=0) + EPS
    mask_2k = freqs >= cfg.high_freq_2k
    mask_4k = freqs >= cfg.high_freq_4k
    hf_flux_2k = _spectral_flux(magnitude, mask_2k)
    hf_flux_4k = _spectral_flux(magnitude, mask_4k)
    hf_energy_ratio = np.sum(power[mask_2k, :], axis=0) / total_energy
    broadband_coverage = _broadband_coverage(power, freqs, cfg)
    spectral_flatness_high = _spectral_flatness(magnitude, mask_2k)

    transient_window = max(3, int(round(cfg.transient_window_sec / cfg.hop_sec)))
    if transient_window % 2 == 0:
        transient_window += 1
    log_hf_energy = np.log1p(np.sum(power[mask_2k, :], axis=0))
    local_background = median_filter(log_hf_energy, size=transient_window, mode="nearest")
    positive_jump = np.maximum(
        np.diff(log_hf_energy, prepend=log_hf_energy[:1]),
        0.0,
    )
    transient_sharpness = np.maximum(log_hf_energy - local_background, 0.0) + positive_jump

    sustained_window = max(3, int(round(cfg.sustained_window_sec / cfg.hop_sec)))
    sustained_base = np.log1p(rms_energy) + np.log1p(np.sum(power[mask_2k, :], axis=0))
    sustained_penalty = _moving_average(sustained_base, sustained_window)

    feature_raw = {
        "rms": rms_energy,
        "hf_flux_2k": hf_flux_2k,
        "hf_flux_4k": hf_flux_4k,
        "hf_energy_ratio": hf_energy_ratio,
        "broadband_coverage": broadband_coverage,
        "spectral_flatness_high": spectral_flatness_high,
        "transient_sharpness": transient_sharpness,
        "sustained_penalty": sustained_penalty,
    }
    feature_scores = {
        "rms_score": robust_zscore(np.log1p(rms_energy)),
        "hf_flux_2k_score": robust_zscore(np.log1p(hf_flux_2k)),
        "hf_flux_4k_score": robust_zscore(np.log1p(hf_flux_4k)),
        "hf_energy_score": robust_zscore(hf_energy_ratio),
        "broadband_score": robust_zscore(broadband_coverage),
        "flatness_score": robust_zscore(spectral_flatness_high),
        "transient_score": robust_zscore(transient_sharpness),
        "sustained_penalty_score": robust_zscore(sustained_penalty),
    }

    weights = cfg.weights
    impact = (
        weights.rms * feature_scores["rms_score"]
        + weights.hf_flux_2k * feature_scores["hf_flux_2k_score"]
        + weights.hf_flux_4k * feature_scores["hf_flux_4k_score"]
        + weights.hf_energy_ratio * feature_scores["hf_energy_score"]
        + weights.broadband_coverage * feature_scores["broadband_score"]
        + weights.spectral_flatness_high * feature_scores["flatness_score"]
        + weights.transient_sharpness * feature_scores["transient_score"]
        - weights.sustained_penalty * np.maximum(feature_scores["sustained_penalty_score"], 0.0)
    )
    impact = robust_zscore(_moving_average(impact, max(1, int(round(0.015 / cfg.hop_sec)))))
    impact = np.nan_to_num(impact)

    return AudioFeatureTable(
        times=np.asarray(times, dtype=np.float64),
        impact_score=impact,
        feature_scores=feature_scores,
        raw_features=feature_raw,
    )

