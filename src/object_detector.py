from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import (
    YOLO_MODEL,
    DEFAULT_CONFIDENCE,
    DEFAULT_MAX_DETECTIONS,
    FONT_SCALE,
    FONT_THICKNESS,
    BOX_THICKNESS,
    TEXT_OFFSET,
)


@dataclass
class DetectedObject:
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


class ObjectDetector:
    def __init__(self, model_name: str = YOLO_MODEL, confidence: float = DEFAULT_CONFIDENCE) -> None:
        self.model = YOLO(model_name)
        self.confidence = confidence

    def detect(
        self,
        image: np.ndarray,
        confidence: Optional[float] = None,
        max_detections: int = DEFAULT_MAX_DETECTIONS,
    ) -> List[DetectedObject]:
        effective_confidence = self.confidence if confidence is None else confidence
        results = self.model.predict(
            source=image,
            conf=effective_confidence,
            max_det=max_detections,
            verbose=False,
        )
        detections: List[DetectedObject] = []

        for result in results:
            boxes = result.boxes
            names = result.names

            if boxes is None:
                continue

            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())

                detections.append(
                    DetectedObject(
                        class_name=str(names[cls_id]),
                        confidence=conf,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                    )
                )

        return detections

    def draw(self, image: np.ndarray, detections: List[DetectedObject]) -> np.ndarray:
        output = image.copy()

        for det in detections:
            cv2.rectangle(output, (det.x1, det.y1), (det.x2, det.y2), (0, 255, 0), BOX_THICKNESS)
            label = f"{det.class_name} {det.confidence:.2f}"
            text_y = det.y1 - TEXT_OFFSET if det.y1 - TEXT_OFFSET > 20 else det.y1 + 20

            cv2.putText(
                output,
                label,
                (det.x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE,
                (0, 255, 0),
                FONT_THICKNESS,
            )

        return output
