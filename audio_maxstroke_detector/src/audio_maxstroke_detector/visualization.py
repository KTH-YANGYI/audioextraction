"""Diagnostic plots and contact sheets."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import DetectionResult
from .io import read_frame
from .peak_detection import PeakCandidate


def save_impact_score_plot(
    times: np.ndarray,
    impact_score: np.ndarray,
    candidates: list[PeakCandidate],
    detections: list[DetectionResult],
    output_path: Path,
) -> None:
    """Save a diagnostic plot of impact score, candidates, and selected endpoints."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(times, impact_score, color="#1f2937", linewidth=1.0, label="impact score")

    if candidates:
        cand_times = [item.time_s for item in candidates]
        cand_scores = [item.score for item in candidates]
        ax.scatter(cand_times, cand_scores, s=18, color="#9ca3af", label="audio candidates", zorder=3)

    audio_detections = [item for item in detections if item.source == "audio_sequence"]
    if audio_detections:
        ax.scatter(
            [item.time_s for item in audio_detections],
            [np.interp(item.time_s, times, impact_score) for item in audio_detections],
            s=44,
            color="#dc2626",
            label="selected audio sequence",
            zorder=4,
        )

    fallback_detections = [item for item in detections if item.source != "audio_sequence"]
    for detection in fallback_detections:
        ax.axvline(detection.time_s, color="#2563eb", linewidth=1.2, linestyle="--", alpha=0.75)
    if fallback_detections:
        ax.plot([], [], color="#2563eb", linestyle="--", label="video fallback")

    ax.set_xlabel("time (s)")
    ax.set_ylabel("robust impact score")
    ax.set_title("Maximum-stroke audio impact score")
    ax.grid(True, alpha=0.22)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _letterbox(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    x = (width - new_w) // 2
    y = (height - new_h) // 2
    canvas[y : y + new_h, x : x + new_w] = resized
    return canvas


def save_contact_sheet(
    video_path: Path,
    detections: list[DetectionResult],
    output_path: Path,
    thumb_width: int = 260,
    thumb_height: int = 180,
) -> None:
    """Save a labeled contact sheet for all detected frames."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not detections:
        blank = np.full((thumb_height, thumb_width, 3), 245, dtype=np.uint8)
        cv2.putText(blank, "No detections", (18, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2)
        cv2.imwrite(str(output_path), blank)
        return

    tiles: list[np.ndarray] = []
    for detection in detections:
        frame = read_frame(video_path, detection.frame_index_0based)
        if frame is None:
            frame = np.full((thumb_height, thumb_width, 3), 230, dtype=np.uint8)
        tile = _letterbox(frame, thumb_width, thumb_height)
        label = (
            f"#{detection.index} {detection.time_s:.3f}s "
            f"f{detection.frame_index_0based} {detection.confidence:.2f}"
        )
        source = detection.source.replace("_", " ")
        cv2.rectangle(tile, (0, 0), (thumb_width, 42), (0, 0, 0), thickness=-1)
        cv2.putText(tile, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(tile, source[:34], (8, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 240, 255), 1)
        tiles.append(tile)

    cols = min(4, max(1, math.ceil(math.sqrt(len(tiles)))))
    rows = math.ceil(len(tiles) / cols)
    sheet = np.full((rows * thumb_height, cols * thumb_width, 3), 250, dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        row = idx // cols
        col = idx % cols
        y = row * thumb_height
        x = col * thumb_width
        sheet[y : y + thumb_height, x : x + thumb_width] = tile
    cv2.imwrite(str(output_path), sheet)

