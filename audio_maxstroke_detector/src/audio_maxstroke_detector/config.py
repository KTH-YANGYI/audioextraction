"""Configuration and shared result structures for maximum-stroke detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class FeatureWeights:
    """Weights used to combine robust-normalized audio features."""

    rms: float = 0.75
    hf_flux_2k: float = 2.25
    hf_flux_4k: float = 2.75
    hf_energy_ratio: float = 1.10
    broadband_coverage: float = 1.40
    spectral_flatness_high: float = 1.00
    transient_sharpness: float = 1.60
    sustained_penalty: float = 1.85


@dataclass(frozen=True)
class AudioFeatureConfig:
    """Audio analysis parameters."""

    sample_rate: int = 48_000
    n_fft: int = 2048
    hop_sec: float = 0.005
    high_freq_2k: float = 2_000.0
    high_freq_4k: float = 4_000.0
    broadband_min_freq: float = 800.0
    broadband_bands: int = 24
    transient_window_sec: float = 0.060
    sustained_window_sec: float = 0.220
    weights: FeatureWeights = field(default_factory=FeatureWeights)


@dataclass(frozen=True)
class PeakDetectionConfig:
    """Candidate peak detection parameters."""

    min_score: float = 1.35
    min_prominence: float = 1.00
    min_distance_sec: float = 0.120
    max_width_sec: float = 0.220
    min_width_sec: float = 0.005


@dataclass(frozen=True)
class SequenceModelConfig:
    """Periodic endpoint-chain model parameters."""

    min_period: float = 1.0
    max_period: float = 3.0
    expected_period: Optional[float] = None
    period_tolerance_ratio: float = 0.24
    period_tolerance_sec: float = 0.22
    max_missing_periods: int = 2
    period_error_weight: float = 4.5
    missing_penalty: float = 1.30
    length_bonus: float = 0.85
    min_chain_length: int = 3


@dataclass(frozen=True)
class VideoFallbackConfig:
    """Visual template fallback parameters."""

    enabled_count: int = 0
    roi: Optional[str] = None
    search_radius_sec: Optional[float] = None
    template_size: tuple[int, int] = (160, 120)
    max_templates_per_parity: int = 4
    min_similarity: float = 0.35


@dataclass(frozen=True)
class DetectorConfig:
    """Top-level detector configuration."""

    start: float = 0.0
    end: Optional[float] = None
    audio: AudioFeatureConfig = field(default_factory=AudioFeatureConfig)
    peaks: PeakDetectionConfig = field(default_factory=PeakDetectionConfig)
    sequence: SequenceModelConfig = field(default_factory=SequenceModelConfig)
    video_fallback: VideoFallbackConfig = field(default_factory=VideoFallbackConfig)
    save_neighbor_frames: int = 1


@dataclass
class DetectionResult:
    """A detected maximum-stroke frame."""

    index: int
    time_s: float
    frame_index_0based: int
    frame_index_1based: int
    confidence: float
    source: str
    period_s: float
    note: str = ""

