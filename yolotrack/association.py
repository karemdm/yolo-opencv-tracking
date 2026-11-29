"""Matching of detections to tracker predictions by IoU."""

from typing import Mapping, Sequence

from yolotrack.geometry import Box, box_iou


def is_match(iou: float, high_thresh: float, low_thresh: float, match_thresh: float) -> bool:
    """Decide whether an IoU is good enough to keep a tracker's ID.

    A pair matches when the IoU is positive and either reaches ``high_thresh`` or
    reaches ``low_thresh`` while also being above ``match_thresh``. In practice the
    effective minimum is the larger of ``low_thresh`` and ``match_thresh``.

    Args:
        iou: IoU between a detection and a tracker prediction.
        high_thresh: IoU for a strong match.
        low_thresh: IoU below which a pair is never matched (unless it is strong).
        match_thresh: IoU that an intermediate pair must exceed.

    Returns:
        True if the pair is a match.
    """
    if iou <= 0.0:
        return False
    return iou >= high_thresh or (iou >= low_thresh and iou > match_thresh)


def match_detections(
    detections: Sequence[Box],
    predictions: Mapping[int, Box],
    high_thresh: float,
    low_thresh: float,
    match_thresh: float,
) -> dict[int, int]:
    """Greedy global assignment: the best-overlapping pairs are matched first.

    Every detection/tracker pair is scored, the pairs that pass ``is_match`` are sorted
    by IoU (ties broken by detection index, then tracker ID) and taken while both sides
    are still free. The result does not depend on the order of the detections, and a
    tracker is never matched twice.

    Args:
        detections: Detection boxes.
        predictions: Tracker ID to predicted box.
        high_thresh: IoU for a strong match.
        low_thresh: Minimum IoU for an intermediate match.
        match_thresh: IoU an intermediate match must exceed.

    Returns:
        Detection index to tracker ID for the matched pairs.
    """
    pairs = []
    for det_index, det_box in enumerate(detections):
        for track_id, pred_box in predictions.items():
            iou = box_iou(det_box, pred_box)
            if is_match(iou, high_thresh, low_thresh, match_thresh):
                pairs.append((-iou, det_index, track_id))
    pairs.sort()

    matches: dict[int, int] = {}
    used_tracks: set[int] = set()
    for _, det_index, track_id in pairs:
        if det_index in matches or track_id in used_tracks:
            continue
        matches[det_index] = track_id
        used_tracks.add(track_id)
    return matches
