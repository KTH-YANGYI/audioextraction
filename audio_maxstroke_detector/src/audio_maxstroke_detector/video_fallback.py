"""Video-template fallback for weak or silent post-fracture endpoint frames."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import DetectionResult, VideoFallbackConfig
from .io import DetectorIOError, get_video_frame_count, read_frame
from .sequence_model import SequenceResult

EPS = 1e-9


@dataclass
class TemplateMatch:
    """Best visual match around a predicted endpoint time."""

    time_s: float
    frame_index_0based: int
    similarity: float
    time_score: float
    motion_stability: float
    confidence: float
    predicted_time_s: float


def parse_roi(roi_text: str | None, width: int, height: int) -> tuple[int, int, int, int]:
    """Parse ``x,y,w,h`` ROI text or return a central default ROI."""

    if roi_text is None or roi_text.strip() == "":
        roi_w = int(width * 0.65)
        roi_h = int(height * 0.65)
        x = (width - roi_w) // 2
        y = (height - roi_h) // 2
        return x, y, roi_w, roi_h

    parts = [part.strip() for part in roi_text.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi must use the format 'x,y,w,h'.")
    try:
        x, y, w, h = [int(float(part)) for part in parts]
    except ValueError as exc:
        raise ValueError("--roi values must be numeric: 'x,y,w,h'.") from exc

    if w <= 0 or h <= 0:
        raise ValueError("--roi width and height must be positive.")
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return x, y, w, h


def _preprocess_roi(
    frame: np.ndarray,
    roi: tuple[int, int, int, int],
    template_size: tuple[int, int],
) -> np.ndarray:
    x, y, w, h = roi
    crop = frame[y : y + h, x : x + w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, template_size, interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(resized).astype(np.float32)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a.astype(np.float32) - float(np.mean(a))
    b0 = b.astype(np.float32) - float(np.mean(b))
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom < EPS:
        return 0.0
    return float(np.clip(np.sum(a0 * b0) / denom, -1.0, 1.0))


def _template_from_images(images: list[np.ndarray]) -> np.ndarray | None:
    if not images:
        return None
    stack = np.stack(images, axis=0)
    return np.median(stack, axis=0).astype(np.float32)


def _motion_stability(
    video_path: Path,
    frame_index: int,
    roi: tuple[int, int, int, int],
    template_size: tuple[int, int],
) -> float:
    current = read_frame(video_path, frame_index)
    prev_frame = read_frame(video_path, max(0, frame_index - 2))
    next_frame = read_frame(video_path, frame_index + 2)
    if current is None or prev_frame is None or next_frame is None:
        return 0.5

    curr = _preprocess_roi(current, roi, template_size)
    prev_img = _preprocess_roi(prev_frame, roi, template_size)
    next_img = _preprocess_roi(next_frame, roi, template_size)
    d_prev = float(np.mean(np.abs(curr - prev_img)))
    d_next = float(np.mean(np.abs(curr - next_img)))
    symmetry = np.exp(-abs(d_prev - d_next) / (d_prev + d_next + EPS))
    calmness = np.exp(-min(d_prev, d_next) / 42.0)
    return float(np.clip(0.72 * symmetry + 0.28 * calmness, 0.0, 1.0))


def _read_video_geometry(video_path: Path) -> tuple[float, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise DetectorIOError(f"Could not open video for fallback: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if fps <= 0 or width <= 0 or height <= 0:
        raise DetectorIOError("Could not read video geometry for fallback.")
    return fps, width, height


def _build_parity_templates(
    video_path: Path,
    sequence: SequenceResult,
    roi: tuple[int, int, int, int],
    fps: float,
    cfg: VideoFallbackConfig,
) -> dict[int, list[np.ndarray]]:
    templates: dict[int, list[np.ndarray]] = {0: [], 1: []}
    for point in sequence.points:
        frame_index = int(round(point.time_s * fps))
        frame = read_frame(video_path, frame_index)
        if frame is None:
            continue
        parity = point.order % 2
        templates[parity].append(_preprocess_roi(frame, roi, cfg.template_size))

    for parity in (0, 1):
        templates[parity] = templates[parity][-cfg.max_templates_per_parity :]
    return templates


def _search_visual_endpoint(
    video_path: Path,
    template: np.ndarray,
    predicted_time_s: float,
    fps: float,
    frame_count: int | None,
    roi: tuple[int, int, int, int],
    cfg: VideoFallbackConfig,
    period_s: float,
) -> TemplateMatch | None:
    radius = cfg.search_radius_sec
    if radius is None:
        radius = max(0.35, min(0.80, period_s * 0.35))

    start_frame = max(0, int(round((predicted_time_s - radius) * fps)))
    end_frame = int(round((predicted_time_s + radius) * fps))
    if frame_count is not None:
        end_frame = min(end_frame, frame_count - 1)
    if end_frame < start_frame:
        return None

    cap = cv2.VideoCapture(str(video_path))
    best: tuple[float, int, float, float] | None = None
    try:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        for frame_index in range(start_frame, end_frame + 1):
            ok, frame = cap.read()
            if not ok:
                break
            roi_img = _preprocess_roi(frame, roi, cfg.template_size)
            ncc = _ncc(template, roi_img)
            similarity = (ncc + 1.0) / 2.0
            time_s = frame_index / fps
            time_score = float(np.exp(-abs(time_s - predicted_time_s) / max(radius, EPS)))
            rank_score = 0.78 * similarity + 0.22 * time_score
            if best is None or rank_score > best[0]:
                best = (rank_score, frame_index, similarity, time_score)
    finally:
        cap.release()

    if best is None:
        return None
    _, frame_index, similarity, time_score = best
    if similarity < cfg.min_similarity:
        return None

    motion = _motion_stability(video_path, frame_index, roi, cfg.template_size)
    confidence = float(np.clip(0.60 * similarity + 0.25 * time_score + 0.15 * motion, 0.0, 1.0))
    return TemplateMatch(
        time_s=float(frame_index / fps),
        frame_index_0based=int(frame_index),
        similarity=float(similarity),
        time_score=float(time_score),
        motion_stability=motion,
        confidence=confidence,
        predicted_time_s=float(predicted_time_s),
    )


def extend_with_video_fallback(
    video_path: Path,
    sequence: SequenceResult,
    period_s: float,
    cfg: VideoFallbackConfig,
    start_index: int,
) -> list[DetectionResult]:
    """Use parity-specific visual templates to add post-audio endpoint frames."""

    if cfg.enabled_count <= 0 or not sequence.points:
        return []

    fps, width, height = _read_video_geometry(video_path)
    roi = parse_roi(cfg.roi, width, height)
    frame_count = get_video_frame_count(video_path)
    templates_by_parity = _build_parity_templates(video_path, sequence, roi, fps, cfg)
    if not templates_by_parity[0] and not templates_by_parity[1]:
        return []

    results: list[DetectionResult] = []
    last_time = sequence.points[-1].time_s
    last_order = sequence.points[-1].order
    current_index = start_index

    for offset in range(1, cfg.enabled_count + 1):
        predicted_time = last_time + period_s
        predicted_order = last_order + offset
        parity = predicted_order % 2
        template = _template_from_images(templates_by_parity.get(parity, []))
        if template is None:
            all_images = templates_by_parity.get(0, []) + templates_by_parity.get(1, [])
            template = _template_from_images(all_images)
        if template is None:
            break

        match = _search_visual_endpoint(
            video_path=video_path,
            template=template,
            predicted_time_s=predicted_time,
            fps=fps,
            frame_count=frame_count,
            roi=roi,
            cfg=cfg,
            period_s=period_s,
        )
        if match is None:
            last_time = predicted_time
            continue

        note = (
            f"predicted={match.predicted_time_s:.3f}; "
            f"template_similarity={match.similarity:.3f}; "
            f"time_score={match.time_score:.3f}; "
            f"motion_stability={match.motion_stability:.3f}; "
            f"roi={roi[0]},{roi[1]},{roi[2]},{roi[3]}"
        )
        results.append(
            DetectionResult(
                index=current_index,
                time_s=match.time_s,
                frame_index_0based=match.frame_index_0based,
                frame_index_1based=match.frame_index_0based + 1,
                confidence=match.confidence,
                source="video_template_fallback",
                period_s=period_s,
                note=note,
            )
        )
        current_index += 1
        last_time = match.time_s

        frame = read_frame(video_path, match.frame_index_0based)
        if frame is not None:
            templates_by_parity.setdefault(parity, []).append(_preprocess_roi(frame, roi, cfg.template_size))
            templates_by_parity[parity] = templates_by_parity[parity][-cfg.max_templates_per_parity :]

    return results

