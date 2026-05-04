"""
utils/drawing.py
OpenCV drawing utilities for annotations, bounding boxes, overlays.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


# ── Color Palette (BGR) ──────────────────────────────────────────────────────
COLORS = {
    "car":        (0,   200, 0),     # green
    "motorcycle": (0,   165, 255),   # orange
    "bus":        (255, 0,   0),     # blue
    "truck":      (128, 0,   128),   # purple
    "default":    (200, 200, 200),   # gray
    "violation":  (0,   0,   255),   # red
    "roi":        (0,   255, 255),   # yellow
    "text_bg":    (30,  30,  30),    # dark bg for text
}

COCO_ID_TO_LABEL = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def get_color(label: str) -> Tuple[int, int, int]:
    return COLORS.get(label, COLORS["default"])


def draw_bounding_box(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],   # x1, y1, x2, y2
    track_id: int,
    label: str,
    confidence: float = 0.0,
    is_violation: bool = False,
) -> np.ndarray:
    """Draw a styled bounding box with label and track ID."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    color = COLORS["violation"] if is_violation else get_color(label)
    thickness = 3 if is_violation else 2

    # Main box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    # Label text
    text = f"#{track_id} {label}"
    if confidence > 0:
        text += f" {confidence:.0%}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    text_thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, text_thickness)

    # Background pill for text
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(
        frame, text,
        (x1 + 3, y1 - 4),
        font, font_scale,
        (255, 255, 255),
        text_thickness, cv2.LINE_AA,
    )

    # Violation flash indicator
    if is_violation:
        cv2.putText(
            frame, "⚠ VIOLATION",
            (x1, y2 + 20),
            font, 0.65,
            COLORS["violation"],
            2, cv2.LINE_AA,
        )

    return frame


def draw_roi(frame: np.ndarray, roi_pts: list, color=None, label: str = "ROI") -> np.ndarray:
    """Draw a filled semi-transparent ROI polygon."""
    color = color or COLORS["roi"]
    pts = np.array(roi_pts, dtype=np.int32)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], (*color, 60))
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
    cv2.putText(frame, label, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return frame


def draw_hud(
    frame: np.ndarray,
    frame_num: int,
    fps: float,
    vehicle_count: int,
    queue_length: int,
    density: float,
    violation_count: int,
    signal_state: str = "GREEN",
) -> np.ndarray:
    """Draw a heads-up display (HUD) overlay on the top-left corner."""
    h, w = frame.shape[:2]
    panel_w, panel_h = 280, 200
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    signal_color = {
        "RED": (0, 0, 220), "GREEN": (0, 180, 0), "YELLOW": (0, 180, 220)
    }.get(signal_state.upper(), (200, 200, 200))

    lines = [
        ("TRAFFIC VISION v1.0",  (180, 180, 180), 0.5),
        (f"Frame   : {frame_num:>6}",  (200, 255, 200), 0.48),
        (f"FPS     : {fps:>6.1f}",     (200, 255, 200), 0.48),
        (f"Vehicles: {vehicle_count:>6}", (100, 220, 255), 0.48),
        (f"Queue   : {queue_length:>6}", (100, 220, 255), 0.48),
        (f"Density : {density:>5.1f}%", (100, 220, 255), 0.48),
        (f"Violations: {violation_count:>4}", (80, 80, 255),  0.48),
        (f"Signal  : {signal_state:>6}", signal_color,         0.48),
    ]

    for i, (text, color, scale) in enumerate(lines):
        y = 30 + i * 22
        cv2.putText(frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    return frame


def draw_trajectory(
    frame: np.ndarray,
    trajectory: list,
    color: Tuple[int, int, int] = (0, 255, 255),
    max_len: int = 30,
) -> np.ndarray:
    """Draw vehicle movement trail."""
    pts = trajectory[-max_len:]
    for i in range(1, len(pts)):
        alpha = int(255 * i / len(pts))
        fade_color = (
            int(color[0] * alpha / 255),
            int(color[1] * alpha / 255),
            int(color[2] * alpha / 255),
        )
        cv2.line(frame, tuple(pts[i - 1]), tuple(pts[i]), fade_color, 2)
    return frame