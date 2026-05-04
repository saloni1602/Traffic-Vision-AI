"""
src/analytics/traffic_analytics.py
Computes real-time traffic metrics:
  - Vehicle count (by class)
  - Traffic density (%)
  - Queue length (# vehicles behind stop line)
  - Average speed
  - Lane utilization (optional)
"""

from collections import defaultdict, deque
from typing import List, Dict, Tuple
import numpy as np
from dataclasses import dataclass, field
from loguru import logger

from src.tracking.tracker import TrackedVehicle


# ── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class FrameMetrics:
    """Snapshot of traffic metrics for one frame."""
    frame_id: int
    timestamp_sec: float
    vehicle_count: int
    queue_length: int
    density_pct: float
    avg_speed_kmh: float
    count_by_class: Dict[str, int] = field(default_factory=dict)
    signal_state: str = "UNKNOWN"


# ── Analytics Engine ─────────────────────────────────────────────────────────

class TrafficAnalytics:
    """
    Stateful analytics engine. Call compute() every frame.

    Args:
        config:       Loaded YAML config dict
        roi_polygon:  List of (x,y) points forming the detection zone polygon
        stop_line_y:  Y-coordinate of the stop/counting line
        frame_width:  Width of the video frame in pixels
        frame_height: Height of the video frame in pixels
    """

    def __init__(
        self,
        config: dict,
        roi_polygon: List[Tuple[int, int]],
        stop_line_y: int,
        frame_width: int,
        frame_height: int,
    ):
        self.roi_polygon   = np.array(roi_polygon, dtype=np.int32)
        self.stop_line_y   = stop_line_y
        self.frame_w       = frame_width
        self.frame_h       = frame_height
        self.fps           = config["analytics"]["fps_default"]
        self.density_win   = config["analytics"]["density_window_frames"]

        # Rolling history
        self._count_history: deque = deque(maxlen=self.density_win)
        self._speed_history: deque = deque(maxlen=60)
        self._metrics_history: List[FrameMetrics] = []

        # ROI area (pixels²) — used to normalize density
        self._roi_area = float(cv2_poly_area(self.roi_polygon))
        self._avg_vehicle_area = 3500.0  # pixels² (approx 50×70 px bounding box)

        logger.info(
            f"Analytics initialized | ROI area={self._roi_area:.0f}px² "
            f"| stop_line_y={stop_line_y}"
        )

    def compute(
        self,
        tracked_vehicles: List[TrackedVehicle],
        frame_id: int,
        signal_state: str = "GREEN",
    ) -> FrameMetrics:
        """
        Compute all metrics for the current frame.

        Returns:
            FrameMetrics snapshot
        """
        # ── Filter vehicles inside ROI ────────────────────────────────────
        in_roi = [v for v in tracked_vehicles if self._in_roi(v.center)]

        # ── Vehicle count ─────────────────────────────────────────────────
        count = len(in_roi)
        self._count_history.append(count)

        # ── Count by class ────────────────────────────────────────────────
        count_by_class: Dict[str, int] = defaultdict(int)
        for v in in_roi:
            count_by_class[v.class_name] += 1

        # ── Queue length (vehicles at/behind stop line) ───────────────────
        queue = self._compute_queue(in_roi)

        # ── Density (%) ───────────────────────────────────────────────────
        density = self._compute_density(in_roi)

        # ── Average speed ─────────────────────────────────────────────────
        speeds = [v.speed_kmh for v in in_roi if v.speed_kmh > 0]
        avg_speed = float(np.mean(speeds)) if speeds else 0.0
        self._speed_history.append(avg_speed)

        ts = frame_id / max(self.fps, 1)

        metrics = FrameMetrics(
            frame_id=frame_id,
            timestamp_sec=round(ts, 3),
            vehicle_count=count,
            queue_length=queue,
            density_pct=round(density, 2),
            avg_speed_kmh=round(avg_speed, 2),
            count_by_class=dict(count_by_class),
            signal_state=signal_state,
        )

        self._metrics_history.append(metrics)
        return metrics

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _in_roi(self, center: Tuple[int, int]) -> bool:
        """Check if a center point is inside the ROI polygon."""
        import cv2
        result = cv2.pointPolygonTest(self.roi_polygon, (float(center[0]), float(center[1])), False)
        return result >= 0

    def _compute_queue(self, vehicles_in_roi: List[TrackedVehicle]) -> int:
        """
        Queue = vehicles whose center y is >= stop_line_y (below stop line in image coords).
        In typical camera setups, larger y = closer to camera = behind stop line.
        """
        return sum(1 for v in vehicles_in_roi if v.center[1] >= self.stop_line_y)

    def _compute_density(self, vehicles_in_roi: List[TrackedVehicle]) -> float:
        """
        Density (%) = (sum of vehicle areas / ROI area) × 100
        Capped at 100%.
        """
        if self._roi_area <= 0:
            return 0.0
        total_area = sum(
            (v.bbox[2] - v.bbox[0]) * (v.bbox[3] - v.bbox[1])
            for v in vehicles_in_roi
        )
        return min(100.0, (total_area / self._roi_area) * 100.0)

    # ── Public accessors ──────────────────────────────────────────────────────

    def get_rolling_avg_count(self) -> float:
        return float(np.mean(list(self._count_history))) if self._count_history else 0.0

    def get_all_metrics(self) -> List[FrameMetrics]:
        return self._metrics_history

    def to_dataframe(self):
        """Export all metrics as a Pandas DataFrame."""
        import pandas as pd
        rows = [
            {
                "frame_id":       m.frame_id,
                "timestamp_sec":  m.timestamp_sec,
                "vehicle_count":  m.vehicle_count,
                "queue_length":   m.queue_length,
                "density_pct":    m.density_pct,
                "avg_speed_kmh":  m.avg_speed_kmh,
                "signal_state":   m.signal_state,
                **{f"count_{k}": v for k, v in m.count_by_class.items()},
            }
            for m in self._metrics_history
        ]
        return pd.DataFrame(rows)


# ── Helper ────────────────────────────────────────────────────────────────────

def cv2_poly_area(pts: np.ndarray) -> float:
    """Shoelace formula for polygon area."""
    x = pts[:, 0].astype(float)
    y = pts[:, 1].astype(float)
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))