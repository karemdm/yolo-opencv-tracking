"""Person detection on top of an Ultralytics model (injected, so it can be faked)."""

import math
from typing import Any, NamedTuple, Optional

import numpy as np
import torch

from yolotrack.geometry import clip_box, xyxy_to_xywh

PERSON_CLASS = 0


class Detection(NamedTuple):
    """A person detection.

    Attributes:
        box: Integer (x, y, w, h) box inside the frame.
        conf: Detector confidence in [0, 1].
    """

    box: tuple[int, int, int, int]
    conf: float


def cuda_available() -> bool:
    """Tell whether PyTorch can use a CUDA GPU.

    Returns:
        True if CUDA is available.
    """
    return torch.cuda.is_available()


def device_argument(device: str) -> Optional[str]:
    """Translate the --device choice into the value Ultralytics expects.

    Args:
        device: One of "auto", "cpu" or "cuda".

    Returns:
        None for auto (Ultralytics picks), "cpu", or "cuda:0".
    """
    if device == "auto":
        return None
    if device == "cuda":
        return "cuda:0"
    return device


def detections_from_results(results: Any, width: int, height: int) -> list[Detection]:
    """Convert Ultralytics results into clipped detections.

    Args:
        results: Iterable of Ultralytics results exposing ``boxes.data`` rows of
            (x1, y1, x2, y2, conf, ...).
        width: Frame width in pixels.
        height: Frame height in pixels.

    Returns:
        The detections whose clipped box is not empty; rows with a non-finite coordinate
        or confidence are skipped.
    """
    detections = []
    for result in results:
        for row in result.boxes.data.tolist():
            x1, y1, x2, y2, conf = row[:5]
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2, conf)):
                continue
            box = clip_box(xyxy_to_xywh(x1, y1, x2, y2), width, height)
            if box is not None:
                detections.append(Detection(box, float(conf)))
    return detections


class PersonDetector:
    """Callable that detects people in a frame with a YOLO model.

    Args:
        model: Callable with the Ultralytics call signature.
        conf: Minimum detector confidence.
        device: Value for the Ultralytics ``device`` argument (None for auto).
    """

    def __init__(self, model: Any, conf: float = 0.25, device: Optional[str] = None) -> None:
        self.model = model
        self.conf = conf
        self.device = device

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        """Detect people in a BGR frame.

        Args:
            frame: The frame, shape (height, width, 3).

        Returns:
            The person detections.
        """
        results = self.model(frame, classes=[PERSON_CLASS], conf=self.conf, device=self.device, verbose=False)
        height, width = frame.shape[:2]
        return detections_from_results(results, width, height)
