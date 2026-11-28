"""Box helpers. Boxes are (x, y, w, h) in pixels unless a name says xyxy."""

import math
from typing import Optional

Box = tuple[float, float, float, float]


def round_half_up(value: float) -> int:
    """Round to the nearest integer, halves going up (unlike the banker's rounding of round()).

    Args:
        value: Number to round.

    Returns:
        The rounded integer.
    """
    return int(math.floor(value + 0.5))


def xyxy_to_xywh(x1: float, y1: float, x2: float, y2: float) -> tuple[int, int, int, int]:
    """Convert corner coordinates to an integer (x, y, w, h) box, rounding the corners.

    Rounding the corners (instead of truncating the width) keeps the box within half
    a pixel of the detector output on every side.

    Args:
        x1: Left coordinate.
        y1: Top coordinate.
        x2: Right coordinate.
        y2: Bottom coordinate.

    Returns:
        The (x, y, w, h) box.
    """
    left, top = round_half_up(x1), round_half_up(y1)
    right, bottom = round_half_up(x2), round_half_up(y2)
    return left, top, right - left, bottom - top


def clip_box(box: Box, width: int, height: int) -> Optional[tuple[int, int, int, int]]:
    """Clip a box to the frame.

    Args:
        box: The (x, y, w, h) box.
        width: Frame width in pixels.
        height: Frame height in pixels.

    Returns:
        The clipped integer box, or None if nothing is left inside the frame.
    """
    x, y, w, h = box
    left, top = max(0, round_half_up(x)), max(0, round_half_up(y))
    right, bottom = min(width, round_half_up(x + w)), min(height, round_half_up(y + h))
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


def is_valid_box(box: Box) -> bool:
    """Tell whether a box is finite and has a positive area.

    Args:
        box: The (x, y, w, h) box.

    Returns:
        True if all values are finite and w and h are positive.
    """
    return all(math.isfinite(v) for v in box) and box[2] > 0 and box[3] > 0


def box_iou(box_a: Box, box_b: Box) -> float:
    """Intersection over union of two (x, y, w, h) boxes.

    Args:
        box_a: First box.
        box_b: Second box.

    Returns:
        The IoU in [0, 1]; 0.0 when either box is degenerate.
    """
    if not (is_valid_box(box_a) and is_valid_box(box_b)):
        return 0.0
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    inter_w = min(ax + aw, bx + bw) - max(ax, bx)
    inter_h = min(ay + ah, by + bh) - max(ay, by)
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    return inter / (aw * ah + bw * bh - inter)
