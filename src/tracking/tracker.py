"""
src/tracking/tracker.py
DeepSORT multi-object tracker integration.

Responsibilities:
- Maintain consistent vehicle IDs across frames
- Store per-track history (trajectory, speed estimates, class)
- Expose TrackedVehicle objects with full context
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from collections import deque
import numpy as np
from loguru import logger

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
except ImportError:
    raise ImportError("deep-sort-realtime not installed. Run: pip install deep-sort-realtime")

from src.detection.detector import Detection


# ── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class TrackedVehicle:
    """State of a single tracked vehicle."""
    track_id: int
    bbox: List[float]           # [x1, y1, x2, y2]
    class_name: str
    confidence: float
    center: Tuple[int, int]
    trajectory: deque           # deque of (cx, cy) centers
    speed_kmh: float = 0.0
    is_confirmed: bool = True
    frame_id: int = 0

    @property
    def tlwh(self) -> List[float]:
        x1, y1, x2, y2 = self.bbox
        return [x1, y1, x2 - x1, y2 - y1]


# ── Tracker ──────────────────────────────────────────────────────────────────

class VehicleTracker:
    """
    Wraps DeepSORT with per-track metadata management.

    Each call to update() returns a list of TrackedVehicle objects.
    """

    def __init__(self, config: dict):
        track_cfg = config["tracking"]
        self.max_age          = track_cfg["max_age"]
        self.n_init           = track_cfg["n_init"]
        self.nn_budget        = track_cfg["nn_budget"]
        self.max_cosine_dist  = track_cfg["max_cosine_distance"]

        self.pixel_to_meter   = config["analytics"]["pixel_to_meter_ratio"]
        self.fps              = config["analytics"]["fps_default"]

        # DeepSORT tracker
        self.tracker = DeepSort(
            max_age=self.max_age,
            n_init=self.n_init,
            nn_budget=self.nn_budget,
            max_cosine_distance=self.max_cosine_dist,
        )

        # Per-track metadata (persists across frames)
        self._track_meta: Dict[int, dict] = {}

        logger.info("DeepSORT tracker initialized.")

    def update(
        self,
        detections: List[Detection],
        frame: np.ndarray,
        frame_id: int,
    ) -> List[TrackedVehicle]:
        """
        Feed current-frame detections into DeepSORT.

        Args:
            detections: List of Detection from YOLOv8
            frame:      Current BGR frame (used by DeepSORT's appearance model)
            frame_id:   Current frame number

        Returns:
            List of TrackedVehicle with stable IDs and trajectories
        """
        # Format for deep_sort_realtime: ([left, top, w, h], confidence, class_name)
        raw = []
        class_map = {}  # temp map from index → class_name

        for i, det in enumerate(detections):
            tlwh = det.to_tlwh()
            raw.append((tlwh, det.confidence, det.class_name))
            class_map[i] = det.class_name

        tracks = self.tracker.update_tracks(raw, frame=frame)

        tracked_vehicles: List[TrackedVehicle] = []

        for track in tracks:
            if not track.is_confirmed():
                continue

            tid = track.track_id
            ltrb = track.to_ltrb()   # [x1, y1, x2, y2]
            cx   = int((ltrb[0] + ltrb[2]) / 2)
            cy   = int((ltrb[1] + ltrb[3]) / 2)

            # Init metadata for new tracks
            if tid not in self._track_meta:
                self._track_meta[tid] = {
                    "class_name": track.det_class or "vehicle",
                    "trajectory": deque(maxlen=60),
                    "speed_kmh": 0.0,
                    "confidences": deque(maxlen=10),
                    "first_frame": frame_id,
                }

            meta = self._track_meta[tid]
            meta["trajectory"].append((cx, cy))

            # Speed estimation using displacement between last two trajectory points
            speed = self._estimate_speed(meta["trajectory"])
            meta["speed_kmh"] = speed

            # Smooth class label (use most recent det_class if available)
            if track.det_class:
                meta["class_name"] = track.det_class

            conf = track.det_conf if track.det_conf is not None else 0.0
            meta["confidences"].append(conf)
            avg_conf = float(np.mean(list(meta["confidences"]))) if meta["confidences"] else 0.0

            tv = TrackedVehicle(
                track_id=tid,
                bbox=list(ltrb),
                class_name=meta["class_name"],
                confidence=avg_conf,
                center=(cx, cy),
                trajectory=meta["trajectory"],
                speed_kmh=speed,
                is_confirmed=True,
                frame_id=frame_id,
            )
            tracked_vehicles.append(tv)

        return tracked_vehicles

    def _estimate_speed(self, trajectory: deque) -> float:
        """
        Estimate speed in km/h from last two trajectory points.

        Speed = (pixel_distance × pixel_to_meter_ratio × fps) × 3.6
        """
        if len(trajectory) < 2:
            return 0.0

        p1 = np.array(trajectory[-2])
        p2 = np.array(trajectory[-1])
        pixel_dist = float(np.linalg.norm(p2 - p1))
        meter_dist = pixel_dist * self.pixel_to_meter
        speed_ms   = meter_dist * self.fps
        speed_kmh  = speed_ms * 3.6
        return round(speed_kmh, 2)

    def get_trajectory(self, track_id: int) -> list:
        """Return full trajectory for a given track ID."""
        meta = self._track_meta.get(track_id)
        return list(meta["trajectory"]) if meta else []

    def cleanup(self, active_ids: List[int]):
        """Remove metadata for tracks that have been deleted."""
        stale = [k for k in self._track_meta if k not in active_ids]
        for k in stale:
            del self._track_meta[k]