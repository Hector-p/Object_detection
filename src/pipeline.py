from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Dict, List

import numpy as np

from src.detector import ObjectDetector, DetectedObject
from src.shape_detector import ShapeDetector, DetectedShape


@dataclass
class PipelineResult:
    annotated_image: np.ndarray
    objects: List[DetectedObject]
    shapes: List[DetectedShape]
    threshold_preview: np.ndarray
    inference_seconds: float
    object_counts: Dict[str, int]


class DetectionPipeline:
    def __init__(self) -> None:
        self.object_detector = ObjectDetector()
        self.shape_detector = ShapeDetector()

    def run(
        self,
        image: np.ndarray,
        confidence: float | None = None,
        max_detections: int = 25,
        min_shape_area: int | None = None,
        threshold_value: int | None = None,
    ) -> PipelineResult:
        if min_shape_area is not None:
            self.shape_detector.min_area = min_shape_area

        if threshold_value is not None:
            self.shape_detector.threshold_value = threshold_value

        started_at = perf_counter()
        objects = self.object_detector.detect(
            image,
            confidence=confidence,
            max_detections=max_detections,
        )
        object_annotated = self.object_detector.draw(image, objects)

        shapes, threshold_preview = self.shape_detector.detect(image)
        final_annotated = self.shape_detector.draw(object_annotated, shapes)
        inference_seconds = perf_counter() - started_at

        object_counts: Dict[str, int] = {}
        for detected_object in objects:
            object_counts[detected_object.class_name] = (
                object_counts.get(detected_object.class_name, 0) + 1
            )

        return PipelineResult(
            annotated_image=final_annotated,
            objects=objects,
            shapes=shapes,
            threshold_preview=threshold_preview,
            inference_seconds=inference_seconds,
            object_counts=object_counts,
        )
