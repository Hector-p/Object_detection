from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from src.config import (
    MIN_CONTOUR_AREA,
    GAUSSIAN_BLUR_KERNEL,
    THRESHOLD_VALUE,
    THRESHOLD_MAX,
    APPROX_EPSILON_FACTOR,
    FONT_SCALE,
    FONT_THICKNESS,
    BOX_THICKNESS,
    TEXT_OFFSET,
)


@dataclass
class DetectedShape:
    shape_name: str
    x: int
    y: int
    w: int
    h: int
    area: float


class ShapeDetector:
    def __init__(
        self,
        min_area: int = MIN_CONTOUR_AREA,
        threshold_value: int = THRESHOLD_VALUE,
    ) -> None:
        self.min_area = min_area
        self.threshold_value = threshold_value

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, GAUSSIAN_BLUR_KERNEL, 0)

        _, thresh = cv2.threshold(
            blurred,
            self.threshold_value,
            THRESHOLD_MAX,
            cv2.THRESH_BINARY_INV
        )
        return thresh

    def classify_shape(self, approx: np.ndarray, w: int, h: int) -> str:
        vertices = len(approx)

        if vertices == 3:
            return "Triangle"

        if vertices == 4:
            aspect_ratio = w / float(h) if h != 0 else 0
            if 0.95 <= aspect_ratio <= 1.05:
                return "Square"
            return "Rectangle"

        if vertices == 5:
            return "Pentagon"

        if 6 <= vertices <= 15:
            return "Circle"

        return "Unknown"

    def detect(self, image: np.ndarray) -> Tuple[List[DetectedShape], np.ndarray]:
        thresh = self.preprocess(image)
        threshold_preview = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        detected_shapes: List[DetectedShape] = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue

            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue

            approx = cv2.approxPolyDP(
                contour,
                APPROX_EPSILON_FACTOR * perimeter,
                True
            )

            x, y, w, h = cv2.boundingRect(approx)
            shape_name = self.classify_shape(approx, w, h)

            if shape_name == "Unknown":
                continue

            detected_shapes.append(
                DetectedShape(
                    shape_name=shape_name,
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    area=area
                )
            )

        return detected_shapes, threshold_preview

    def draw(self, image: np.ndarray, shapes: List[DetectedShape]) -> np.ndarray:
        output = image.copy()

        for shape in shapes:
            cv2.rectangle(
                output,
                (shape.x, shape.y),
                (shape.x + shape.w, shape.y + shape.h),
                (255, 0, 0),
                BOX_THICKNESS
            )

            text_y = shape.y - TEXT_OFFSET if shape.y - TEXT_OFFSET > 20 else shape.y + 20

            cv2.putText(
                output,
                shape.shape_name,
                (shape.x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE,
                (255, 0, 0),
                FONT_THICKNESS
            )

        return output
