"""Video input/output and the frame loop."""

import math
import os
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

from yolotrack.detector import Detection
from yolotrack.geometry import Box
from yolotrack.stats import StatsCollector
from yolotrack.tracking import MultiTracker

DEFAULT_FPS = 30.0
BOX_COLOR = (0, 255, 0)


class VideoError(Exception):
    """A problem with the input or output video that the user can act on."""


def resolve_output_path(input_path: str, output_path: str) -> Path:
    """Build the output file path from the input path and the optional --output value.

    No file or folder is created.

    Args:
        input_path: Input video path.
        output_path: The --output value: empty, a file, or a directory (existing, or
            ending with a path separator).

    Returns:
        The output file path.

    Raises:
        VideoError: If the output is the same file as the input.
    """
    source = Path(input_path)
    default_name = f"{source.stem}_proc{source.suffix or '.mp4'}"
    if not output_path.strip():
        target = source.parent / default_name
    else:
        target = Path(output_path)
        if target.is_dir() or output_path.endswith(("/", "\\")):
            target = target / default_name
    same = target.resolve() == source.resolve() or (
        target.exists() and source.exists() and os.path.samefile(target, source)
    )
    if same:
        raise VideoError(f"the output would overwrite the input video: {input_path}")
    return target


def draw_associations(frame: np.ndarray, associations: Sequence[tuple[int, Box]]) -> None:
    """Draw the boxes and IDs of the detections matched in this frame, in place.

    Args:
        frame: The frame to annotate.
        associations: (track ID, (x, y, w, h) box) pairs.
    """
    for track_id, box in associations:
        x, y, w, h = [int(v) for v in box]
        cv2.rectangle(frame, (x, y), (x + w, y + h), BOX_COLOR, 2)
        label_y = y - 10 if y >= 22 else y + h + 18
        cv2.putText(frame, f"ID {track_id}", (x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BOX_COLOR, 2)


def read_fps(cap: Any) -> float:
    """Read the frame rate, falling back to 30 when the container reports none.

    Args:
        cap: An opened capture.

    Returns:
        A positive, finite frame rate.
    """
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not math.isfinite(fps) or fps <= 0:
        return DEFAULT_FPS
    return float(fps)


def seek(cap: Any, start_frame: int) -> None:
    """Position the capture on a frame, reading and discarding frames if seeking fails.

    Args:
        cap: An opened capture.
        start_frame: Index of the first frame to read.

    Raises:
        VideoError: If the video ends before ``start_frame``.
    """
    if start_frame <= 0 or cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
        return
    for _ in range(start_frame):
        if not cap.grab():
            raise VideoError(f"the video ends before start_frame ({start_frame})")


def make_writer(writer_factory: Callable[..., Any], path: Path, fps: float, frame: np.ndarray) -> Any:
    """Open the output writer using the size of an actual frame.

    Args:
        writer_factory: ``cv2.VideoWriter`` or a stand-in.
        path: Output file.
        fps: Output frame rate.
        frame: A decoded frame; its size is the output size.

    Returns:
        The opened writer.

    Raises:
        VideoError: If the writer cannot be opened.
    """
    height, width = frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = writer_factory(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        writer.release()
        raise VideoError(f"cannot open the output video for writing: {path}")
    return writer


def process_video(
    input_path: str,
    output_path: Path,
    detector: Callable[[np.ndarray], list[Detection]],
    tracker: MultiTracker,
    start_frame: int = 0,
    max_frames: Optional[int] = None,
    stats: Optional[StatsCollector] = None,
    capture_factory: Callable[[str], Any] = cv2.VideoCapture,
    writer_factory: Callable[..., Any] = cv2.VideoWriter,
) -> int:
    """Detect and track people in a video and write the annotated result.

    Args:
        input_path: Input video.
        output_path: Output video (mp4v codec).
        detector: Returns the person detections of a frame.
        tracker: Multi-person tracker; one ``step`` per frame.
        start_frame: Index of the first frame to process.
        max_frames: Maximum number of frames to process (None for all).
        stats: Optional collector that records every frame.
        capture_factory: ``cv2.VideoCapture`` or a stand-in.
        writer_factory: ``cv2.VideoWriter`` or a stand-in.

    Returns:
        The number of frames written.

    Raises:
        VideoError: If the video cannot be read or written, or has no frame to process.
    """
    cap = capture_factory(input_path)
    writer = None
    try:
        if not cap.isOpened():
            raise VideoError(f"cannot open video: {input_path}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames > 0 and start_frame >= total_frames:
            raise VideoError(f"start_frame ({start_frame}) must be lower than the frame count ({total_frames})")
        fps = read_fps(cap)
        seek(cap, start_frame)

        written = 0
        while max_frames is None or written < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if writer is None:
                writer = make_writer(writer_factory, output_path, fps, frame)
            result = tracker.step(frame, detector(frame))
            if stats is not None:
                stats.record(start_frame + written, result)
            draw_associations(frame, result.associations)
            writer.write(frame)
            written += 1
        if written == 0:
            raise VideoError("no frame could be read from the video")
        return written
    finally:
        cap.release()
        if writer is not None:
            writer.release()
