"""
src/detection/detector.py
YOLOv8-based vehicle detector using Ultralytics.

Responsibilities:
- Load YOLOv8 model (auto-downloads weights on first run)
- Run inference on a single frame
- Filter detections to vehicle classes only
- Return structured Detection objects
"""

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np
from loguru import logger

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("ultralytics not installed. Run: pip install ultralytics")


# ── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class Detection:
    """Single vehicle detection from one frame."""
    bbox: List[float]          # [x1, y1, x2, y2] in pixels
    confidence: float
    class_id: int
    class_name: str
    center: tuple = field(init=False)

    def __post_init__(self):
        x1, y1, x2, y2 = self.bbox
        self.center = (int((x1 + x2) / 2), int((y1 + y2) / 2))

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_tlwh(self) -> List[float]:
        """Convert [x1,y1,x2,y2] → [top, left, width, height] for DeepSORT."""
        x1, y1, x2, y2 = self.bbox
        return [x1, y1, x2 - x1, y2 - y1]


# ── Detector ────────────────────────────────────────────────────────────────

class VehicleDetector:
    """
    Wraps YOLOv8 for vehicle-only detection.

    Usage:
        detector = VehicleDetector(config)
        detections = detector.detect(frame)
    """

    # COCO class IDs for vehicles
    VEHICLE_CLASS_IDS = {2, 3, 5, 7}
    COCO_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    def __init__(self, config: dict):
        self.conf_threshold = config["model"]["confidence_threshold"]
        self.iou_threshold  = config["model"]["iou_threshold"]
        self.device         = config["model"]["device"]
        self.img_size       = config["model"]["img_size"]
        weights             = config["model"]["weights"]

        logger.info(f"Loading YOLOv8 model: {weights} on device={self.device}")
        self.model = YOLO(weights)
        self.model.to(self.device)
        logger.success(f"YOLOv8 ready — classes filtered to: {self.COCO_NAMES}")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run inference on a single BGR frame.

        Args:
            frame: OpenCV BGR numpy array

        Returns:
            List of Detection objects (vehicles only)
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            device=self.device,
            verbose=False,
            classes=list(self.VEHICLE_CLASS_IDS),  # filter at model level
        )

        detections: List[Detection] = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                cls_id = int(box.cls[0])
                if cls_id not in self.VEHICLE_CLASS_IDS:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
                conf = float(box.conf[0])
                cls_name = self.COCO_NAMES.get(cls_id, "vehicle")

                detections.append(Detection(
                    bbox=[x1, y1, x2, y2],
                    confidence=conf,
                    class_id=cls_id,
                    class_name=cls_name,
                ))

        return detections

    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Detection]]:
        """Run inference on a batch of frames (faster on GPU)."""
        return [self.detect(f) for f in frames]