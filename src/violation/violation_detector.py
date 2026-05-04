"""
src/violation/violation_detector.py
Rule-based violation detection engine.

Violations detected:
  1. RED LIGHT VIOLATION  — vehicle crosses stop line while signal is RED
  2. RASH DRIVING         — vehicle speed exceeds threshold OR erratic trajectory
"""

from dataclasses import dataclass, field
from typing import List, Dict, Set, Tuple
from collections import deque
import numpy as np
import time
from loguru import logger

from src.tracking.tracker import TrackedVehicle


# ── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class Violation:
    """Single violation event."""
    violation_id: str
    track_id: int
    violation_type: str       # "RED_LIGHT" | "RASH_DRIVING"
    frame_id: int
    timestamp_sec: float
    vehicle_class: str
    speed_kmh: float
    bbox: List[float]
    center: Tuple[int, int]
    description: str

    def to_dict(self) -> dict:
        return {
            "violation_id":   self.violation_id,
            "track_id":       self.track_id,
            "violation_type": self.violation_type,
            "frame_id":       self.frame_id,
            "timestamp_sec":  self.timestamp_sec,
            "vehicle_class":  self.vehicle_class,
            "speed_kmh":      self.speed_kmh,
            "bbox":           self.bbox,
            "center":         list(self.center),
            "description":    self.description,
        }


# ── Violation Detector ────────────────────────────────────────────────────────

class ViolationDetector:
    """
    Stateful violation detector. Feed tracked vehicles each frame.

    Logic:
    RED LIGHT:
      - Track the "last known side" of each vehicle relative to stop_line_y
      - If signal=RED AND vehicle center crosses FROM above (y < stop_line_y)
        TO below (y >= stop_line_y), flag RED LIGHT violation
      - 30-frame cooldown per track to prevent re-triggering

    RASH DRIVING:
      - If speed_kmh > speed_threshold, flag RASH DRIVING
      - Trajectory variance check: high lateral deviation = erratic driving
      - 60-frame cooldown per track
    """

    def __init__(self, config: dict, stop_line_y: int, fps: float):
        self.stop_line_y    = stop_line_y
        self.fps            = fps
        self.speed_thresh   = config["analytics"]["speed_kmh_threshold"]

        # Track states: track_id → "above" | "below"
        self._position_state: Dict[int, str] = {}

        # Cooldown (track_id → last violation frame)
        self._red_light_cooldown:  Dict[int, int] = {}
        self._rash_drive_cooldown: Dict[int, int] = {}

        self._violation_log: List[Violation] = []
        self._violation_ids_this_frame: Set[int] = set()
        self._counter = 0

        logger.info(
            f"ViolationDetector ready | stop_line_y={stop_line_y} "
            f"| speed_thresh={self.speed_thresh} km/h"
        )

    def detect(
        self,
        tracked_vehicles: List[TrackedVehicle],
        frame_id: int,
        signal_state: str,
    ) -> List[Violation]:
        """
        Detect violations in current frame.

        Args:
            tracked_vehicles: Confirmed tracked vehicles
            frame_id:         Current frame index
            signal_state:     "RED" | "GREEN" | "YELLOW"

        Returns:
            List of new Violation objects triggered this frame
        """
        new_violations: List[Violation] = []
        self._violation_ids_this_frame.clear()

        for vehicle in tracked_vehicles:
            tid = vehicle.track_id
            cy  = vehicle.center[1]

            # ── Update position state ────────────────────────────────────
            current_pos = "below" if cy >= self.stop_line_y else "above"
            prev_pos    = self._position_state.get(tid, current_pos)
            self._position_state[tid] = current_pos

            # ── RED LIGHT VIOLATION ──────────────────────────────────────
            if (
                signal_state.upper() == "RED"
                and prev_pos == "above"
                and current_pos == "below"
            ):
                cooldown_ok = (
                    tid not in self._red_light_cooldown
                    or frame_id - self._red_light_cooldown[tid] > 30
                )
                if cooldown_ok:
                    v = self._create_violation(
                        vehicle=vehicle,
                        frame_id=frame_id,
                        vtype="RED_LIGHT",
                        desc=(
                            f"Vehicle #{tid} ({vehicle.class_name}) crossed "
                            f"stop line at frame {frame_id} while signal was RED."
                        ),
                    )
                    new_violations.append(v)
                    self._violation_log.append(v)
                    self._red_light_cooldown[tid] = frame_id
                    self._violation_ids_this_frame.add(tid)
                    logger.warning(f"🚨 RED LIGHT violation | track #{tid} | frame {frame_id}")

            # ── RASH DRIVING ─────────────────────────────────────────────
            if vehicle.speed_kmh > self.speed_thresh:
                cooldown_ok = (
                    tid not in self._rash_drive_cooldown
                    or frame_id - self._rash_drive_cooldown[tid] > 60
                )
                if cooldown_ok:
                    v = self._create_violation(
                        vehicle=vehicle,
                        frame_id=frame_id,
                        vtype="RASH_DRIVING",
                        desc=(
                            f"Vehicle #{tid} ({vehicle.class_name}) detected "
                            f"at {vehicle.speed_kmh:.1f} km/h (threshold: {self.speed_thresh} km/h)."
                        ),
                    )
                    new_violations.append(v)
                    self._violation_log.append(v)
                    self._rash_drive_cooldown[tid] = frame_id
                    self._violation_ids_this_frame.add(tid)
                    logger.warning(
                        f"🚗 RASH DRIVING | track #{tid} | {vehicle.speed_kmh:.1f} km/h "
                        f"| frame {frame_id}"
                    )

            # ── ERRATIC TRAJECTORY (bonus heuristic) ────────────────────
            if self._is_erratic(vehicle):
                cooldown_ok = (
                    tid not in self._rash_drive_cooldown
                    or frame_id - self._rash_drive_cooldown[tid] > 60
                )
                if cooldown_ok and tid not in self._violation_ids_this_frame:
                    v = self._create_violation(
                        vehicle=vehicle,
                        frame_id=frame_id,
                        vtype="RASH_DRIVING",
                        desc=(
                            f"Vehicle #{tid} ({vehicle.class_name}) showing "
                            f"erratic/zigzag trajectory at frame {frame_id}."
                        ),
                    )
                    new_violations.append(v)
                    self._violation_log.append(v)
                    self._rash_drive_cooldown[tid] = frame_id
                    self._violation_ids_this_frame.add(tid)

        return new_violations

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _create_violation(
        self,
        vehicle: TrackedVehicle,
        frame_id: int,
        vtype: str,
        desc: str,
    ) -> Violation:
        self._counter += 1
        return Violation(
            violation_id=f"VIO-{self._counter:05d}",
            track_id=vehicle.track_id,
            violation_type=vtype,
            frame_id=frame_id,
            timestamp_sec=round(frame_id / max(self.fps, 1), 3),
            vehicle_class=vehicle.class_name,
            speed_kmh=vehicle.speed_kmh,
            bbox=vehicle.bbox,
            center=vehicle.center,
            description=desc,
        )

    def _is_erratic(self, vehicle: TrackedVehicle, min_points: int = 15) -> bool:
        """
        Detect zigzag/erratic lateral movement.
        High std-dev of x-coordinates relative to overall displacement = erratic.
        """
        traj = list(vehicle.trajectory)
        if len(traj) < min_points:
            return False
        xs = np.array([p[0] for p in traj])
        ys = np.array([p[1] for p in traj])
        x_std = float(np.std(xs))
        y_disp = abs(float(ys[-1]) - float(ys[0]))
        # If lateral spread > 40% of forward displacement → erratic
        if y_disp > 5 and x_std / (y_disp + 1e-6) > 0.8:
            return True
        return False

    # ── Accessors ─────────────────────────────────────────────────────────────

    def get_all_violations(self) -> List[Violation]:
        return self._violation_log

    def get_violation_track_ids(self) -> Set[int]:
        return self._violation_ids_this_frame

    def total_count(self) -> int:
        return len(self._violation_log)

    def to_json_list(self) -> List[dict]:
        return [v.to_dict() for v in self._violation_log]