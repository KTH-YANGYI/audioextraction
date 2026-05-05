"""Input/output helpers for videos, audio extraction, and frame export."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import soundfile as sf

from .config import DetectionResult


class DetectorIOError(RuntimeError):
    """Raised when video, audio, or external tool IO fails."""


def check_ffmpeg_available() -> None:
    """Ensure ffmpeg is available before attempting audio extraction."""

    if shutil.which("ffmpeg") is None:
        raise DetectorIOError(
            "ffmpeg is not available on PATH. Install the conda environment with "
            "`conda env create -f environment.yml`, activate it, and try again."
        )

    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:  # pragma: no cover - platform-specific failure text
        raise DetectorIOError(
            "ffmpeg was found but could not be executed. Check the active conda "
            "environment and PATH."
        ) from exc


def extract_audio_pcm(
    video_path: Path,
    output_wav: Path,
    sample_rate: int = 48_000,
    start: float = 0.0,
    end: float | None = None,
) -> Path:
    """Extract mono PCM audio from a video using ffmpeg.

    The extracted WAV is always mono, 16-bit PCM, and resampled to
    ``sample_rate``. ``start`` and ``end`` are expressed in seconds on the
    original video timeline.
    """

    check_ffmpeg_available()
    if not video_path.exists():
        raise DetectorIOError(f"Input video does not exist: {video_path}")
    if start < 0:
        raise DetectorIOError("--start must be >= 0")
    if end is not None and end <= start:
        raise DetectorIOError("--end must be greater than --start")

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if start > 0:
        cmd.extend(["-ss", f"{start:.6f}"])
    cmd.extend(["-i", str(video_path)])
    if end is not None:
        cmd.extend(["-t", f"{end - start:.6f}"])
    cmd.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-acodec",
            "pcm_s16le",
            str(output_wav),
        ]
    )

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.strip() or exc.stdout.strip() or "unknown ffmpeg error"
        raise DetectorIOError(f"ffmpeg audio extraction failed: {message}") from exc

    if not output_wav.exists() or output_wav.stat().st_size == 0:
        raise DetectorIOError("ffmpeg produced an empty audio file.")
    return output_wav


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """Read a WAV file and return a mono float32 signal plus sample rate."""

    try:
        audio, sr = sf.read(str(path), always_2d=False)
    except Exception as exc:
        raise DetectorIOError(f"Could not read extracted audio: {path}") from exc

    if audio.size == 0:
        raise DetectorIOError("Extracted audio is empty.")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    if not np.any(np.isfinite(audio)):
        raise DetectorIOError("Extracted audio contains no finite samples.")
    audio = np.nan_to_num(audio, copy=False)
    return audio, int(sr)


def get_video_fps(video_path: Path) -> float:
    """Read video FPS with OpenCV and fail clearly if unavailable."""

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise DetectorIOError(f"Could not open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()

    if not np.isfinite(fps) or fps <= 0:
        raise DetectorIOError(f"Could not read a valid FPS from video: {video_path}")
    return fps


def get_video_frame_count(video_path: Path) -> int | None:
    """Return frame count when OpenCV can provide one."""

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return frame_count if frame_count > 0 else None
    finally:
        cap.release()


def read_frame(video_path: Path, frame_index_0based: int) -> np.ndarray | None:
    """Read one BGR frame by 0-based index."""

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_index_0based)))
        ok, frame = cap.read()
        if not ok:
            return None
        return frame
    finally:
        cap.release()


def save_detected_frames(
    video_path: Path,
    detections: Iterable[DetectionResult],
    output_dir: Path,
    neighbors: int = 1,
) -> list[Path]:
    """Save detected frames and optional ±N neighbor frames for visual checking."""

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    frame_count = get_video_frame_count(video_path)
    for detection in detections:
        offsets = [0]
        offsets.extend(offset for offset in range(-neighbors, neighbors + 1) if offset != 0)
        for offset in offsets:
            frame_idx = detection.frame_index_0based + offset
            if frame_idx < 0:
                continue
            if frame_count is not None and frame_idx >= frame_count:
                continue
            frame = read_frame(video_path, frame_idx)
            if frame is None:
                continue
            suffix = "main" if offset == 0 else f"neighbor_{offset:+d}"
            out_path = output_dir / (
                f"det_{detection.index:03d}_t_{detection.time_s:08.3f}_"
                f"f_{frame_idx:06d}_{suffix}_{detection.source}.jpg"
            )
            cv2.imwrite(str(out_path), frame)
            saved.append(out_path)
    return saved

