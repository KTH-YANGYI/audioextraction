"""Candidate impact-peak detection from audio impact scores."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks

from .config import PeakDetectionConfig


@dataclass
class PeakCandidate:
    """A single audio impact candidate before periodic sequence filtering."""

    time_s: float
    frame_index: int
    score: float
    prominence: float
    width_s: float
    feature_scores: dict[str, float] = field(default_factory=dict)
    is_selected: bool = False


def detect_peak_candidates(
    times: np.ndarray,
    impact_score: np.ndarray,
    feature_scores: dict[str, np.ndarray] | None = None,
    cfg: PeakDetectionConfig | None = None,
) -> list[PeakCandidate]:
    """Find short impact candidates using scipy.signal.find_peaks.

    Candidates are intentionally permissive: startup, unloading, and fracture
    sounds can enter here, but downstream sequence filtering decides which
    impacts are true maximum-stroke endpoints.
    """

    cfg = cfg or PeakDetectionConfig()
    times = np.asarray(times, dtype=np.float64)
    score = np.asarray(impact_score, dtype=np.float64)
    if times.size != score.size:
        raise ValueError("times and impact_score must have the same length.")
    if times.size < 3:
        return []

    finite = np.isfinite(score)
    if not np.all(finite):
        score = np.nan_to_num(score, nan=np.nanmedian(score[finite]) if np.any(finite) else 0.0)

    dt = float(np.median(np.diff(times))) if times.size > 1 else 0.005
    if not np.isfinite(dt) or dt <= 0:
        dt = 0.005
    distance = max(1, int(round(cfg.min_distance_sec / dt)))
    min_width = max(1, int(round(cfg.min_width_sec / dt)))
    max_width = max(min_width, int(round(cfg.max_width_sec / dt)))

    peaks, properties = find_peaks(
        score,
        height=cfg.min_score,
        prominence=cfg.min_prominence,
        distance=distance,
        width=(min_width, max_width),
    )

    candidates: list[PeakCandidate] = []
    prominences = properties.get("prominences", np.zeros(peaks.size))
    widths = properties.get("widths", np.zeros(peaks.size))
    for idx, peak_idx in enumerate(peaks):
        scores_at_peak: dict[str, float] = {}
        if feature_scores:
            for name, values in feature_scores.items():
                arr = np.asarray(values)
                if peak_idx < arr.size:
                    scores_at_peak[name] = float(arr[peak_idx])
        candidates.append(
            PeakCandidate(
                time_s=float(times[peak_idx]),
                frame_index=int(peak_idx),
                score=float(score[peak_idx]),
                prominence=float(prominences[idx]),
                width_s=float(widths[idx] * dt),
                feature_scores=scores_at_peak,
            )
        )
    candidates.sort(key=lambda item: item.time_s)
    return candidates


def candidates_to_dataframe(candidates: list[PeakCandidate]) -> pd.DataFrame:
    """Serialize peak candidates to the requested CSV schema."""

    import pandas as pd

    rows: list[dict[str, float | bool]] = []
    for candidate in candidates:
        row: dict[str, float | bool] = {
            "time_s": candidate.time_s,
            "score": candidate.score,
            "rms_score": candidate.feature_scores.get("rms_score", np.nan),
            "hf_flux_2k_score": candidate.feature_scores.get("hf_flux_2k_score", np.nan),
            "hf_flux_4k_score": candidate.feature_scores.get("hf_flux_4k_score", np.nan),
            "broadband_score": candidate.feature_scores.get("broadband_score", np.nan),
            "flatness_score": candidate.feature_scores.get("flatness_score", np.nan),
            "hf_energy_score": candidate.feature_scores.get("hf_energy_score", np.nan),
            "peak_prominence": candidate.prominence,
            "is_selected": bool(candidate.is_selected),
        }
        rows.append(row)
    return pd.DataFrame(rows)
