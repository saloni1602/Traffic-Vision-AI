"""
src/pipeline/video_pipeline.py
Main orchestration class — ties together all components.

Flow:
  Video Input
    → Frame Extraction (OpenCV)
    → Vehicle Detection (YOLOv8)
    → Multi-Object Tracking (DeepSORT)
    → Traffic Analytics
    → Violation Detection
    → Frame Annotation
    → Output (video + CSV + JSON)
"""

import cv2
import json
import time
from pathlib import Path
from typing import Optional, Callable
import numpy as np
from loguru import logger
from tqdm import tqdm

from src.detection.detector   import VehicleDetector
from src.tracking.tracker     import VehicleTracker
from src.analytics.traffic_analytics import TrafficAnalytics
from src.violation.violation_detector import ViolationDetector
from src.violation.signal_manager     import TrafficSignalManager
from utils.drawing import (
    draw_bounding_box, draw_roi, draw_hud, draw_trajectory, COLORS
)


class VideoPipeline:
    """
    End-to-end traffic analysis pipeline.

    Args:
        config:       Loaded YAML configuration dict
        video_path:   Path to input video file
        output_dir:   Directory for all outputs
        roi_polygon:  [[x,y], ...] polygon for detection zone
        stop_line_y:  Y-coordinate of stop line
        progress_cb:  Optional callback(frame, total) for Streamlit progress
    """

    def __init__(
        self,
        config: dict,
        video_path: str,
        output_dir: str = "outputs",
        roi_polygon: Optional[list] = None,
        stop_line_y: Optional[int] = None,
        progress_cb: Optional[Callable] = None,
    ):
        self.config      = config
        self.video_path  = video_path
        self.output_dir  = Path(output_dir)
        self.progress_cb = progress_cb

        # ── Open video ──────────────────────────────────────────────────
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        self.frame_w   = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_h   = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps       = self.cap.get(cv2.CAP_PROP_FPS) or config["analytics"]["fps_default"]
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # ── ROI defaults ────────────────────────────────────────────────
        if roi_polygon is None:
            roi_polygon = self._default_roi()
        if stop_line_y is None:
            stop_line_y = int(self.frame_h * 0.65)

        self.roi_polygon = roi_polygon
        self.stop_line_y = stop_line_y

        logger.info(
            f"Video: {video_path} | {self.frame_w}×{self.frame_h} "
            f"| {self.fps:.1f} fps | {self.total_frames} frames"
        )

        # ── Initialize components ────────────────────────────────────────
        config["analytics"]["fps_default"] = self.fps   # sync fps
        self.detector   = VehicleDetector(config)
        self.tracker    = VehicleTracker(config)
        self.analytics  = TrafficAnalytics(
            config, roi_polygon, stop_line_y, self.frame_w, self.frame_h
        )
        self.violation_detector = ViolationDetector(config, stop_line_y, self.fps)
        self.signal_mgr = TrafficSignalManager(config, self.fps)

        # ── Output paths ─────────────────────────────────────────────────
        stem = Path(video_path).stem
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "logs").mkdir(exist_ok=True)
        (self.output_dir / "videos").mkdir(exist_ok=True)

        self.out_video_path = str(self.output_dir / "videos" / f"{stem}_annotated.mp4")
        self.out_csv_path   = str(self.output_dir / "logs"   / f"{stem}_traffic.csv")
        self.out_json_path  = str(self.output_dir / "logs"   / f"{stem}_violations.json")

        # ── Video writer ──────────────────────────────────────────────────
        fourcc = cv2.VideoWriter_fourcc(*config["output"]["video_codec"])
        self.writer = cv2.VideoWriter(
            self.out_video_path, fourcc, self.fps, (self.frame_w, self.frame_h)
        )

        self._start_time = None

    # ── Main Run ──────────────────────────────────────────────────────────────

    def run(self) -> dict:
        """
        Process the entire video.

        Returns:
            Summary dict with paths to output files and final metrics.
        """
        self._start_time = time.time()
        frame_id         = 0
        log_interval     = self.config["output"]["log_interval_frames"]

        logger.info("🚦 Pipeline started — processing video...")

        with tqdm(total=self.total_frames, desc="Processing", unit="frame") as pbar:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break

                annotated = self._process_frame(frame, frame_id)
                self.writer.write(annotated)

                # Progress callback for Streamlit
                if self.progress_cb:
                    self.progress_cb(frame_id, self.total_frames)

                frame_id += 1
                pbar.update(1)

        self._finalize(frame_id)
        elapsed = time.time() - self._start_time

        summary = {
            "frames_processed": frame_id,
            "processing_time_sec": round(elapsed, 2),
            "avg_fps": round(frame_id / elapsed, 2),
            "total_violations": self.violation_detector.total_count(),
            "output_video": self.out_video_path,
            "output_csv":   self.out_csv_path,
            "output_json":  self.out_json_path,
        }
        logger.success(f"✅ Pipeline complete | {frame_id} frames | {elapsed:.1f}s | summary={summary}")
        return summary

    # ── Per-frame logic ───────────────────────────────────────────────────────

    def _process_frame(self, frame: np.ndarray, frame_id: int) -> np.ndarray:
        """Full detection → tracking → analytics → violation → annotation pipeline for one frame."""

        signal_state, _ = self.signal_mgr.frames_until_next(frame_id)

        # 1. Detection
        detections = self.detector.detect(frame)

        # 2. Tracking
        tracked = self.tracker.update(detections, frame, frame_id)

        # 3. Analytics
        metrics = self.analytics.compute(tracked, frame_id, signal_state)

        # 4. Violation detection
        violations = self.violation_detector.detect(tracked, frame_id, signal_state)
        violating_ids = self.violation_detector.get_violation_track_ids()

        # 5. Annotate frame
        annotated = self._annotate(
            frame.copy(), tracked, metrics, signal_state, violating_ids
        )

        return annotated

    def _annotate(
        self, frame, tracked, metrics, signal_state, violating_ids
    ) -> np.ndarray:
        """Draw all visual elements onto the frame."""

        # ROI overlay
        frame = draw_roi(frame, self.roi_polygon, label="Detection Zone")

        # Stop line
        cv2.line(
            frame,
            (0, self.stop_line_y),
            (self.frame_w, self.stop_line_y),
            COLORS["violation"], 2,
        )
        cv2.putText(
            frame, "STOP LINE",
            (10, self.stop_line_y - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS["violation"], 1, cv2.LINE_AA
        )

        # Bounding boxes + trajectories
        for v in tracked:
            is_vio = v.track_id in violating_ids
            frame = draw_bounding_box(
                frame, v.bbox, v.track_id, v.class_name, v.confidence, is_violation=is_vio
            )
            frame = draw_trajectory(frame, list(v.trajectory), color=COLORS.get(v.class_name, COLORS["default"]))

        # Traffic signal indicator
        sig_color = {"RED": (0,0,220), "GREEN": (0,180,0), "YELLOW": (0,180,220)}.get(signal_state, (200,200,200))
        cv2.circle(frame, (self.frame_w - 50, 50), 22, sig_color, -1)
        cv2.putText(
            frame, signal_state,
            (self.frame_w - 90, 90),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, sig_color, 1, cv2.LINE_AA
        )

        # HUD overlay
        proc_fps = 1.0  # placeholder; real fps measured externally
        frame = draw_hud(
            frame,
            frame_num=metrics.frame_id,
            fps=self.fps,
            vehicle_count=metrics.vehicle_count,
            queue_length=metrics.queue_length,
            density=metrics.density_pct,
            violation_count=self.violation_detector.total_count(),
            signal_state=signal_state,
        )

        return frame

    # ── Finalize ──────────────────────────────────────────────────────────────

    def _finalize(self, total_frames: int):
        """Release resources and write output files."""
        self.cap.release()
        self.writer.release()

        # CSV
        df = self.analytics.to_dataframe()
        df.to_csv(self.out_csv_path, index=False)
        logger.info(f"CSV log saved → {self.out_csv_path}")

        # JSON
        json_data = {
            "summary": {
                "total_frames": total_frames,
                "fps": self.fps,
                "video_path": self.video_path,
                "total_violations": self.violation_detector.total_count(),
            },
            "violations": self.violation_detector.to_json_list(),
        }
        with open(self.out_json_path, "w") as f:
            json.dump(json_data, f, indent=2)
        logger.info(f"JSON log saved → {self.out_json_path}")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _default_roi(self) -> list:
        """Generate a sensible default ROI covering the lower-center of frame."""
        w, h = self.frame_w, self.frame_h
        return [
            [int(w * 0.05), int(h * 0.45)],
            [int(w * 0.95), int(h * 0.45)],
            [int(w * 0.95), int(h * 0.90)],
            [int(w * 0.05), int(h * 0.90)],
        ]