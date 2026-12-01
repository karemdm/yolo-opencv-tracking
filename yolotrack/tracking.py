"""One OpenCV tracker per person and the per-frame update that ties them to detections."""

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

from yolotrack.association import match_detections
from yolotrack.detector import Detection
from yolotrack.geometry import Box, is_valid_box

# Boxes thinner or shorter than this never get a tracker: OpenCV's MIL tracker hangs in
# init() on boxes of a few pixels, and such boxes are too small to follow anyway.
MIN_TRACK_SIZE = 8

TRACKER_NAMES = ("CSRT", "KCF", "MOSSE", "MIL", "MedianFlow", "TLD", "Boosting")

TrackerFactory = Callable[[], Any]


def find_factory(name: str, module: Any = cv2) -> Optional[TrackerFactory]:
    """Find ``Tracker<name>_create``, falling back to ``cv2.legacy`` (OpenCV >= 4.5.1).

    Args:
        name: Tracker name such as "KCF".
        module: The cv2 module (injectable for tests).

    Returns:
        The factory function, or None when the build does not have it.
    """
    attr = f"Tracker{name}_create"
    if hasattr(module, attr):
        return getattr(module, attr)
    legacy = getattr(module, "legacy", None)
    if legacy is not None and hasattr(legacy, attr):
        return getattr(legacy, attr)
    return None


def available_trackers(module: Any = cv2) -> dict[str, TrackerFactory]:
    """List the tracker types the OpenCV build provides.

    Args:
        module: The cv2 module (injectable for tests).

    Returns:
        Tracker name to factory, in ``TRACKER_NAMES`` order.
    """
    found = {}
    for name in TRACKER_NAMES:
        factory = find_factory(name, module)
        if factory is not None:
            found[name] = factory
    return found


@dataclass(frozen=True)
class TrackingConfig:
    """Association and lifetime settings.

    Attributes:
        high_thresh: IoU for a strong match.
        low_thresh: Minimum IoU for an intermediate match.
        match_thresh: IoU an intermediate match must exceed.
        new_thresh: Minimum detection confidence to start a new tracker.
        buffer: Consecutive frames without a match after which a tracker is removed.
        reinit: Re-initialise a matched tracker on its detection box.
    """

    high_thresh: float = 0.7
    low_thresh: float = 0.3
    match_thresh: float = 0.3
    new_thresh: float = 0.5
    buffer: int = 30
    reinit: bool = True


@dataclass
class Track:
    """State of one tracked person.

    Attributes:
        tracker: The OpenCV tracker.
        bbox: Last detection box (or the start box).
        pred_bbox: The tracker prediction for the current frame.
        lost: Consecutive frames without a matching detection.
    """

    tracker: Any
    bbox: Box
    pred_bbox: Box
    lost: int = 0


@dataclass
class FrameResult:
    """Outcome of one frame.

    Attributes:
        associations: (track ID, detection box) for every drawn detection.
        detections: Number of detections received.
        matched: Detections matched to an existing tracker.
        new_tracks: Trackers started in this frame.
        ignored: Detections neither matched nor confident enough to start a tracker.
        active: Trackers alive after the clean-up.
    """

    associations: list[tuple[int, Box]] = field(default_factory=list)
    detections: int = 0
    matched: int = 0
    new_tracks: int = 0
    ignored: int = 0
    active: int = 0


class MultiTracker:
    """Keeps one OpenCV tracker per person.

    Args:
        factory: Creates a fresh OpenCV tracker.
        config: Association and lifetime settings.
    """

    def __init__(self, factory: TrackerFactory, config: TrackingConfig) -> None:
        self.factory = factory
        self.config = config
        self.tracks: dict[int, Track] = {}
        self.next_id = 1

    def _start_tracker(self, frame: np.ndarray, box: Box) -> Optional[Any]:
        """Create a tracker initialised on ``box``.

        Args:
            frame: Frame to initialise on.
            box: The (x, y, w, h) start box.

        Returns:
            The tracker, or None if the box is smaller than ``MIN_TRACK_SIZE`` on either
            side or OpenCV refused to initialise it (a false return value or a
            ``cv2.error``, e.g. for a box that covers the whole frame).
        """
        if box[2] < MIN_TRACK_SIZE or box[3] < MIN_TRACK_SIZE:
            return None
        tracker = self.factory()
        try:
            refused = tracker.init(frame, tuple(int(v) for v in box)) is False
        except cv2.error:
            return None
        return None if refused else tracker

    def _predict(self, frame: np.ndarray) -> None:
        """Update every tracker on the frame; a failed update (False or cv2.error) keeps the last box.

        Args:
            frame: The current frame.
        """
        for track in self.tracks.values():
            try:
                ok, pred = track.tracker.update(frame)
            except cv2.error:
                ok, pred = False, None
            pred = tuple(float(v) for v in pred) if ok else None
            track.pred_bbox = pred if pred is not None and is_valid_box(pred) else track.bbox

    def step(self, frame: np.ndarray, detections: Sequence[Detection]) -> FrameResult:
        """Process one frame: predict, associate, start or refresh trackers, clean up.

        Args:
            frame: The current BGR frame.
            detections: Person detections for this frame.

        Returns:
            What happened in this frame.
        """
        cfg = self.config
        self._predict(frame)
        matches = match_detections(
            [d.box for d in detections],
            {track_id: t.pred_bbox for track_id, t in self.tracks.items()},
            cfg.high_thresh,
            cfg.low_thresh,
            cfg.match_thresh,
        )

        result = FrameResult(detections=len(detections))
        seen: set[int] = set()
        for det_index, detection in enumerate(detections):
            track_id = matches.get(det_index)
            if track_id is not None:
                track = self.tracks[track_id]
                if cfg.reinit:
                    fresh = self._start_tracker(frame, detection.box)
                    track.tracker = fresh if fresh is not None else track.tracker
                track.bbox, track.lost = detection.box, 0
                result.matched += 1
            elif detection.conf >= cfg.new_thresh:
                tracker = self._start_tracker(frame, detection.box)
                if tracker is None:
                    result.ignored += 1
                    continue
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = Track(tracker, detection.box, detection.box)
                result.new_tracks += 1
            else:
                result.ignored += 1
                continue
            seen.add(track_id)
            result.associations.append((track_id, detection.box))

        for track_id, track in self.tracks.items():
            if track_id not in seen:
                track.lost += 1
        self.tracks = {i: t for i, t in self.tracks.items() if t.lost < cfg.buffer}
        result.active = len(self.tracks)
        return result
