"""Command-line interface for audio_maxstroke_detector."""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import pandas as pd
import typer

from .audio_features import compute_audio_features
from .config import (
    AudioFeatureConfig,
    DetectionResult,
    DetectorConfig,
    PeakDetectionConfig,
    SequenceModelConfig,
    VideoFallbackConfig,
)
from .io import (
    DetectorIOError,
    extract_audio_pcm,
    get_video_fps,
    read_audio,
    save_detected_frames,
)
from .peak_detection import candidates_to_dataframe, detect_peak_candidates
from .sequence_model import estimate_period, select_best_sequence, sequence_to_dataframe
from .video_fallback import extend_with_video_fallback
from .visualization import save_contact_sheet, save_impact_score_plot

app = typer.Typer(help="Detect maximum-stroke frames from bending-machine videos.")


def _echo_debug(enabled: bool, message: str) -> None:
    if enabled:
        typer.echo(f"[debug] {message}")


def _sequence_detections(sequence, fps: float) -> list[DetectionResult]:
    detections: list[DetectionResult] = []
    for idx, point in enumerate(sequence.points):
        frame_index = int(round(point.time_s * fps))
        detections.append(
            DetectionResult(
                index=idx,
                time_s=point.time_s,
                frame_index_0based=frame_index,
                frame_index_1based=frame_index + 1,
                confidence=point.confidence,
                source="audio_sequence",
                period_s=sequence.period_s,
                note=(
                    f"candidate_time={point.candidate_time_s:.3f}; "
                    f"period_error={point.period_error_s:.4f}; "
                    f"chain_order={point.order}"
                ),
            )
        )
    return detections


def _write_detection_csv(detections: list[DetectionResult], output_path: Path) -> None:
    rows = [asdict(item) for item in detections]
    columns = [
        "index",
        "time_s",
        "frame_index_0based",
        "frame_index_1based",
        "confidence",
        "source",
        "period_s",
        "note",
    ]
    pd.DataFrame(rows, columns=columns).to_csv(output_path, index=False)


@app.command()
def detect(
    input_video: Path = typer.Argument(..., help="Input bending-machine video."),
    out: Path = typer.Option(..., "--out", help="Output directory."),
    start: float = typer.Option(0.0, "--start", help="Start time in seconds."),
    end: Optional[float] = typer.Option(None, "--end", help="End time in seconds."),
    min_period: float = typer.Option(1.0, "--min-period", help="Minimum endpoint period in seconds."),
    max_period: float = typer.Option(3.0, "--max-period", help="Maximum endpoint period in seconds."),
    expected_period: Optional[float] = typer.Option(
        None,
        "--expected-period",
        help="Known endpoint period in seconds. Overrides automatic period estimation.",
    ),
    video_fallback: int = typer.Option(
        0,
        "--video-fallback",
        help="Number of post-audio endpoints to recover with visual template matching.",
    ),
    roi: Optional[str] = typer.Option(None, "--roi", help="Fallback ROI as x,y,w,h. Defaults to center."),
    save_frames: bool = typer.Option(False, "--save-frames", help="Save detected frames and +/-1 checks."),
    save_plots: bool = typer.Option(False, "--save-plots", help="Save diagnostic plots."),
    debug: bool = typer.Option(False, "--debug", help="Print detailed progress information."),
) -> None:
    """Run audio-first maximum-stroke detection with optional video fallback."""

    try:
        if not input_video.exists():
            raise DetectorIOError(f"Input video does not exist: {input_video}")
        if min_period <= 0 or max_period <= min_period:
            raise ValueError("--min-period must be positive and smaller than --max-period.")
        if video_fallback < 0:
            raise ValueError("--video-fallback must be >= 0.")

        out.mkdir(parents=True, exist_ok=True)
        cfg = DetectorConfig(
            start=start,
            end=end,
            audio=AudioFeatureConfig(),
            peaks=PeakDetectionConfig(),
            sequence=SequenceModelConfig(
                min_period=min_period,
                max_period=max_period,
                expected_period=expected_period,
            ),
            video_fallback=VideoFallbackConfig(enabled_count=video_fallback, roi=roi),
        )

        _echo_debug(debug, f"output directory: {out}")
        extracted_wav = out / "extracted_audio_48k_mono.wav"
        extract_audio_pcm(
            video_path=input_video,
            output_wav=extracted_wav,
            sample_rate=cfg.audio.sample_rate,
            start=cfg.start,
            end=cfg.end,
        )
        audio, sr = read_audio(extracted_wav)
        if audio.size < int(0.05 * sr):
            raise DetectorIOError("Extracted audio is too short for analysis.")
        _echo_debug(debug, f"audio samples: {audio.size}, sample_rate: {sr}")

        features = compute_audio_features(audio, sr, cfg.audio, time_offset_s=cfg.start)
        if features.times.size < 3:
            raise DetectorIOError("Audio feature table is empty.")
        if debug:
            features.to_dataframe().to_csv(out / "audio_features_debug.csv", index=False)

        candidates = detect_peak_candidates(
            times=features.times,
            impact_score=features.impact_score,
            feature_scores=features.feature_scores,
            cfg=cfg.peaks,
        )
        if len(candidates) < cfg.sequence.min_chain_length:
            candidates_to_dataframe(candidates).to_csv(out / "audio_candidates.csv", index=False)
            raise DetectorIOError(
                f"Only {len(candidates)} audio candidates found; need at least "
                f"{cfg.sequence.min_chain_length}. Try lowering thresholds, checking audio, "
                "or providing a wider --start/--end range."
            )
        _echo_debug(debug, f"audio candidates: {len(candidates)}")

        period_s = estimate_period(
            candidates,
            min_period=cfg.sequence.min_period,
            max_period=cfg.sequence.max_period,
            expected_period=cfg.sequence.expected_period,
        )
        _echo_debug(debug, f"estimated period: {period_s:.4f}s")
        sequence = select_best_sequence(candidates, period_s, cfg.sequence)
        if len(sequence.points) < cfg.sequence.min_chain_length:
            candidates_to_dataframe(candidates).to_csv(out / "audio_candidates.csv", index=False)
            raise DetectorIOError(
                f"Best periodic chain has length {len(sequence.points)}; need at least "
                f"{cfg.sequence.min_chain_length}. Try --expected-period or wider period bounds."
            )

        for point in sequence.points:
            point.candidate.is_selected = True

        fps = get_video_fps(input_video)
        _echo_debug(debug, f"video fps: {fps:.6f}")
        detections = _sequence_detections(sequence, fps)

        if video_fallback > 0:
            fallback = extend_with_video_fallback(
                video_path=input_video,
                sequence=sequence,
                period_s=sequence.period_s,
                cfg=cfg.video_fallback,
                start_index=len(detections),
            )
            detections.extend(fallback)
            _echo_debug(debug, f"video fallback detections: {len(fallback)}")

        detections.sort(key=lambda item: item.time_s)
        for idx, detection in enumerate(detections):
            detection.index = idx

        candidates_to_dataframe(candidates).to_csv(out / "audio_candidates.csv", index=False)
        sequence_to_dataframe(sequence, fps).to_csv(out / "audio_endpoint_sequence.csv", index=False)
        _write_detection_csv(detections, out / "detected_max_stroke_frames.csv")

        save_contact_sheet(input_video, detections, out / "detected_contact_sheet.jpg")
        save_impact_score_plot(
            features.times,
            features.impact_score,
            candidates,
            detections,
            out / "impact_score_plot.png",
        )
        if save_frames:
            save_detected_frames(
                input_video,
                detections,
                out / "detected_frames",
                neighbors=1,
            )

        typer.echo(f"Detected {len(detections)} maximum-stroke frames.")
        typer.echo(f"Results written to: {out}")

    except Exception as exc:
        if debug:
            raise
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def main() -> None:
    """Console entrypoint.

    ``python -m audio_maxstroke_detector.cli detect ...`` uses the explicit
    subcommand. The installed ``maxstroke-detect`` command also accepts the
    shorter ``maxstroke-detect input_video.MOV --out ...`` form.
    """

    args = sys.argv[1:]
    if args and args[0] == "detect":
        del sys.argv[1]
    app()


if __name__ == "__main__":
    main()
