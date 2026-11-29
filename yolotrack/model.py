"""Loading of the YOLO weights."""

from ultralytics import YOLO


def load_model(model_path: str) -> YOLO:
    """Load YOLO weights (downloaded by Ultralytics when a known name is not on disk).

    Args:
        model_path: Weights file or Ultralytics model name.

    Returns:
        The loaded model.
    """
    return YOLO(model_path)
