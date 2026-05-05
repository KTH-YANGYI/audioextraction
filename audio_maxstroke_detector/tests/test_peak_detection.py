import numpy as np

from audio_maxstroke_detector.config import PeakDetectionConfig
from audio_maxstroke_detector.peak_detection import detect_peak_candidates


def test_detect_peak_candidates_returns_expected_peaks():
    times = np.arange(0, 8, 0.01)
    score = np.zeros_like(times)
    for center in (1.0, 3.0, 5.0):
        score += 6.0 * np.exp(-0.5 * ((times - center) / 0.025) ** 2)
    score += 0.05 * np.sin(15 * times)

    features = {
        "rms_score": score * 0.2,
        "hf_flux_2k_score": score * 0.5,
        "hf_flux_4k_score": score * 0.6,
        "broadband_score": score * 0.3,
        "flatness_score": score * 0.2,
        "hf_energy_score": score * 0.4,
    }
    cfg = PeakDetectionConfig(min_score=1.0, min_prominence=0.8, min_distance_sec=0.5)

    candidates = detect_peak_candidates(times, score, features, cfg)

    assert len(candidates) == 3
    assert np.allclose([item.time_s for item in candidates], [1.0, 3.0, 5.0], atol=0.02)
    assert candidates[0].feature_scores["hf_flux_4k_score"] > 2.0


def test_detect_peak_candidates_rejects_broad_low_prominence_noise():
    times = np.arange(0, 5, 0.01)
    score = 0.3 * np.sin(2 * np.pi * times) + 0.5
    cfg = PeakDetectionConfig(min_score=1.0, min_prominence=0.8, min_distance_sec=0.2)

    candidates = detect_peak_candidates(times, score, {}, cfg)

    assert candidates == []

