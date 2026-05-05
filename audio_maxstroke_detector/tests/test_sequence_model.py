import numpy as np

from audio_maxstroke_detector.config import SequenceModelConfig
from audio_maxstroke_detector.peak_detection import PeakCandidate
from audio_maxstroke_detector.sequence_model import estimate_period, select_best_sequence


def _candidate(time_s, score):
    return PeakCandidate(
        time_s=time_s,
        frame_index=int(time_s * 200),
        score=score,
        prominence=score / 2,
        width_s=0.03,
    )


def test_estimate_period_finds_dominant_candidate_interval():
    candidates = [
        _candidate(0.4, 8.0),
        _candidate(1.1, 2.0),
        _candidate(2.38, 9.0),
        _candidate(3.7, 1.5),
        _candidate(4.35, 8.5),
        _candidate(6.33, 9.5),
    ]

    period = estimate_period(candidates, min_period=1.5, max_period=2.3)

    assert np.isclose(period, 1.98, atol=0.06)


def test_select_best_sequence_prefers_periodic_chain_over_loud_noise():
    candidates = [
        _candidate(0.2, 12.0),
        _candidate(1.00, 8.5),
        _candidate(2.99, 8.0),
        _candidate(4.98, 8.2),
        _candidate(5.45, 13.0),
        _candidate(6.98, 8.1),
        _candidate(8.97, 7.8),
    ]
    cfg = SequenceModelConfig(
        min_period=1.5,
        max_period=2.4,
        expected_period=1.99,
        min_chain_length=3,
    )

    sequence = select_best_sequence(candidates, period_s=1.99, cfg=cfg)

    selected_times = [point.time_s for point in sequence.points]
    assert len(selected_times) >= 5
    assert 0.2 not in selected_times
    assert 5.45 not in selected_times
    assert np.allclose(selected_times[:3], [1.00, 2.99, 4.98], atol=0.03)
    assert all(0.0 <= point.confidence <= 1.0 for point in sequence.points)


def test_select_best_sequence_allows_one_missing_period():
    candidates = [
        _candidate(1.0, 8.0),
        _candidate(3.0, 8.0),
        _candidate(7.0, 8.0),
        _candidate(9.0, 8.0),
    ]
    cfg = SequenceModelConfig(expected_period=2.0, min_chain_length=3, max_missing_periods=1)

    sequence = select_best_sequence(candidates, period_s=2.0, cfg=cfg)

    assert [point.time_s for point in sequence.points] == [1.0, 3.0, 7.0, 9.0]
    assert [point.order for point in sequence.points] == [0, 1, 3, 4]

