from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
from datetime import datetime


def bytes_to_bgr(file_bytes: bytes) -> np.ndarray:
    array = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to decode uploaded image.")
    return image


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def encode_image_to_jpg_bytes(image: np.ndarray) -> bytes:
    success, buffer = cv2.imencode(".jpg", image)
    if not success:
        raise ValueError("Unable to encode image to JPG.")
    return buffer.tobytes()


def save_output_image(image: np.ndarray, output_dir: Path, prefix: str = "result") -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"{prefix}_{timestamp}.jpg"
    success = cv2.imwrite(str(output_path), image)
    if not success:
        raise ValueError("Failed to save output image.")
    return output_path


def generate_confidence_heatmap(
    image: np.ndarray,
    detections: list,
    alpha: float = 0.55,
) -> np.ndarray:
    """Create a confidence-weighted heatmap overlay on the image.

    Each detection's bounding box region is filled with a Gaussian-blended
    intensity proportional to its confidence. The result is colorised with
    the JET colour-map and blended onto the original image.

    ``detections`` is a list of objects with attributes
    ``x1, y1, x2, y2, confidence`` *or* ``x, y, w, h, area`` (shapes use
    a fixed confidence of 0.8).
    """
    h, w = image.shape[:2]
    heat = np.zeros((h, w), dtype=np.float32)

    for det in detections:
        # Support both DetectedObject (x1/y1/x2/y2) and DetectedShape (x/y/w/h)
        if hasattr(det, "x1"):
            x1, y1, x2, y2 = det.x1, det.y1, det.x2, det.y2
            conf = det.confidence
        else:
            x1, y1 = det.x, det.y
            x2, y2 = det.x + det.w, det.y + det.h
            conf = 0.8  # shapes have no confidence; use a fixed weight

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            continue

        # Create a small Gaussian kernel the size of the bounding box
        yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
        cx, cy = bw / 2.0, bh / 2.0
        sigma_x, sigma_y = bw / 4.0, bh / 4.0
        gauss = np.exp(-(((xx - cx) ** 2) / (2 * sigma_x ** 2) + ((yy - cy) ** 2) / (2 * sigma_y ** 2)))
        heat[y1:y2, x1:x2] = np.maximum(heat[y1:y2, x1:x2], gauss * conf)

    # Normalise to 0-255 and apply colourmap
    if heat.max() > 0:
        heat = (heat / heat.max() * 255).astype(np.uint8)
    else:
        heat = heat.astype(np.uint8)

    heatmap_colour = cv2.applyColorMap(heat, cv2.COLORMAP_JET)

    # Blend: only colour regions that actually have heat
    output = image.copy()
    mask = heat > 10
    output[mask] = cv2.addWeighted(image, 1 - alpha, heatmap_colour, alpha, 0)[mask]
    return output