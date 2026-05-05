"""Periodic sequence model for selecting true maximum-stroke audio impacts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SequenceModelConfig
from .peak_detection import PeakCandidate

EPS = 1e-9


@dataclass
class SequencePoint:
    """One selected endpoint in the periodic audio chain."""

    order: int
    time_s: float
    candidate_time_s: float
    candidate: PeakCandidate
    score: float
    confidence: float
    period_error_s: float
    gap_periods_from_previous: int = 1


@dataclass
class SequenceResult:
    """Best selected impact chain and its estimated period."""

    period_s: float
    points: list[SequencePoint]
    objective: float


def estimate_period(
    candidates: list[PeakCandidate],
    min_period: float,
    max_period: float,
    expected_period: float | None = None,
) -> float:
    """Estimate the dominant endpoint period from candidate time differences."""

    if expected_period is not None:
        if not (min_period <= expected_period <= max_period):
            raise ValueError(
                f"--expected-period={expected_period} is outside "
                f"[{min_period}, {max_period}] seconds."
            )
        return float(expected_period)

    if len(candidates) < 2:
        raise ValueError("At least two candidates are required to estimate period.")

    ordered = sorted(candidates, key=lambda item: item.time_s)
    times = np.asarray([item.time_s for item in ordered], dtype=np.float64)
    scores = np.asarray([max(item.score, 0.0) for item in ordered], dtype=np.float64)
    intervals: list[float] = []
    weights: list[float] = []
    for i in range(len(times)):
        for j in range(i + 1, len(times)):
            delta = times[j] - times[i]
            if delta > max_period:
                break
            if min_period <= delta <= max_period:
                intervals.append(float(delta))
                weights.append(float(np.sqrt((scores[i] + 0.5) * (scores[j] + 0.5))))

    if not intervals:
        raise ValueError(
            "Could not estimate period from candidate intervals. Try wider "
            "--min-period/--max-period or provide --expected-period."
        )

    intervals_arr = np.asarray(intervals)
    weights_arr = np.asarray(weights)
    bin_width = 0.025
    bins = np.arange(min_period, max_period + bin_width, bin_width)
    hist, edges = np.histogram(intervals_arr, bins=bins, weights=weights_arr)
    if hist.size == 0 or float(np.max(hist)) <= 0:
        return float(np.average(intervals_arr, weights=weights_arr))

    best_bin = int(np.argmax(hist))
    coarse = 0.5 * (edges[best_bin] + edges[best_bin + 1])
    refine_mask = np.abs(intervals_arr - coarse) <= max(0.08, 0.08 * coarse)
    if not np.any(refine_mask):
        return float(coarse)
    return float(np.average(intervals_arr[refine_mask], weights=weights_arr[refine_mask]))


def _normalized_peak_scores(candidates: list[PeakCandidate]) -> np.ndarray:
    scores = np.asarray([item.score for item in candidates], dtype=np.float64)
    p20, p90 = np.percentile(scores, [20, 90])
    scale = max(float(p90 - p20), float(np.std(scores)), EPS)
    normalized = (scores - p20) / scale
    return np.clip(normalized, 0.0, 4.0)


def _sigmoid(values: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.asarray(values)))


def select_best_sequence(
    candidates: list[PeakCandidate],
    period_s: float,
    cfg: SequenceModelConfig | None = None,
) -> SequenceResult:
    """Select the highest-scoring periodic chain with dynamic programming."""

    cfg = cfg or SequenceModelConfig()
    if len(candidates) == 0:
        return SequenceResult(period_s=period_s, points=[], objective=float("-inf"))

    ordered = sorted(candidates, key=lambda item: item.time_s)
    times = np.asarray([item.time_s for item in ordered], dtype=np.float64)
    peak_terms = _normalized_peak_scores(ordered)
    n = len(ordered)

    dp = peak_terms.copy()
    counts = np.ones(n, dtype=int)
    prev = np.full(n, -1, dtype=int)
    prev_gap = np.ones(n, dtype=int)
    prev_error = np.zeros(n, dtype=np.float64)

    max_gap_periods = cfg.max_missing_periods + 1
    base_tol = max(cfg.period_tolerance_sec, cfg.period_tolerance_ratio * period_s)

    for i in range(n):
        for j in range(i - 1, -1, -1):
            delta = times[i] - times[j]
            if delta > period_s * (max_gap_periods + 0.75):
                break
            gap_periods = int(round(delta / period_s))
            if gap_periods < 1 or gap_periods > max_gap_periods:
                continue
            expected = gap_periods * period_s
            error = abs(delta - expected)
            tolerance = base_tol * np.sqrt(gap_periods)
            if error > tolerance:
                continue
            period_penalty = cfg.period_error_weight * (error / max(expected, EPS))
            missing_penalty = cfg.missing_penalty * (gap_periods - 1)
            value = (
                dp[j]
                + peak_terms[i]
                + cfg.length_bonus
                - period_penalty
                - missing_penalty
            )
            if value > dp[i]:
                dp[i] = value
                counts[i] = counts[j] + 1
                prev[i] = j
                prev_gap[i] = gap_periods
                prev_error[i] = error

    eligible = np.where(counts >= cfg.min_chain_length)[0]
    if eligible.size:
        best_idx = int(eligible[np.argmax(dp[eligible])])
    else:
        best_idx = int(np.lexsort((-(dp), -(counts)))[0])

    indices: list[int] = []
    idx = best_idx
    while idx >= 0:
        indices.append(idx)
        idx = int(prev[idx])
    indices.reverse()

    gaps: list[int] = [1]
    errors: list[float] = [0.0]
    for idx in indices[1:]:
        gaps.append(int(prev_gap[idx]))
        errors.append(float(prev_error[idx]))

    if len(indices) <= 1:
        period_quality = np.ones(len(indices), dtype=np.float64)
    else:
        period_quality = np.exp(-np.asarray(errors) / max(base_tol, EPS))

    selected_scores = np.asarray([ordered[idx].score for idx in indices], dtype=np.float64)
    median = float(np.median([item.score for item in ordered]))
    spread = float(np.std([item.score for item in ordered]))
    if spread < EPS:
        spread = 1.0
    score_conf = np.asarray(_sigmoid((selected_scores - median) / spread), dtype=np.float64)
    chain_conf = min(1.0, len(indices) / max(cfg.min_chain_length + 2, 1))

    points: list[SequencePoint] = []
    cycle_order = 0
    for pos, idx in enumerate(indices):
        if pos > 0:
            cycle_order += gaps[pos]
        confidence = 0.18 + 0.52 * score_conf[pos] + 0.22 * period_quality[pos] + 0.08 * chain_conf
        confidence = float(np.clip(confidence, 0.0, 1.0))
        candidate = ordered[idx]
        points.append(
            SequencePoint(
                order=cycle_order,
                time_s=candidate.time_s,
                candidate_time_s=candidate.time_s,
                candidate=candidate,
                score=candidate.score,
                confidence=confidence,
                period_error_s=float(errors[pos]),
                gap_periods_from_previous=int(gaps[pos]),
            )
        )

    return SequenceResult(period_s=float(period_s), points=points, objective=float(dp[best_idx]))


def sequence_to_dataframe(sequence: SequenceResult, fps: float) -> pd.DataFrame:
    """Serialize selected audio endpoints to the requested CSV schema."""

    import pandas as pd

    rows = []
    for point in sequence.points:
        frame_index = int(round(point.time_s * fps))
        rows.append(
            {
                "order": point.order,
                "time_s": point.time_s,
                "candidate_time_s": point.candidate_time_s,
                "frame_index_0based": frame_index,
                "score": point.score,
                "confidence": point.confidence,
                "period_error_s": point.period_error_s,
            }
        )
    return pd.DataFrame(rows)
