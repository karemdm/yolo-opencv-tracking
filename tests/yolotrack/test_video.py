from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.yolotrack.fakes import FakeCapture, FakeTracker, FakeWriter, blank_frame
from yolotrack.detector import Detection
from yolotrack.stats import StatsCollector
from yolotrack.tracking import MultiTracker, TrackingConfig
from yolotrack.video import (
    VideoError,
    draw_associations,
    make_writer,
    process_video,
    read_fps,
    resolve_output_path,
    seek,
)


class Recorder:
    """Detector returning one fixed detection and counting its calls."""

    def __init__(self, detections=None) -> None:
        self.detections = [Detection((10, 20, 30, 30), 0.9)] if detections is None else detections
        self.calls = 0

    def __call__(self, frame):
        self.calls += 1
        return list(self.detections)


class Boom:
    """Detector that always fails."""

    def __call__(self, frame):
        raise RuntimeError("model failed")


class Harness:
    """Holds the fake capture and the writers created during a run."""

    def __init__(self, capture: FakeCapture, writer_opened: bool = True) -> None:
        self.capture = capture
        self.writer_opened = writer_opened
        self.writers: list = []

    def open_capture(self, path):
        return self.capture

    def open_writer(self, path, fourcc, fps, size):
        writer = FakeWriter(path, fourcc, fps, size, self.writer_opened)
        self.writers.append(writer)
        return writer


def run(harness: Harness, detector=None, **kwargs):
    tracker = MultiTracker(lambda: FakeTracker(), TrackingConfig())
    return process_video(
        "in.mp4",
        Path("out.mp4"),
        detector or Recorder(),
        tracker,
        capture_factory=harness.open_capture,
        writer_factory=harness.open_writer,
        **kwargs,
    )


def frames(count: int) -> list:
    return [blank_frame() for _ in range(count)]


def test_output_path_default_dir_file_and_no_side_effects(tmp_path) -> None:
    source = tmp_path / "clip.avi"
    assert resolve_output_path(str(source), "") == tmp_path / "clip_proc.avi"
    assert resolve_output_path(str(source), "   ") == tmp_path / "clip_proc.avi"
    assert resolve_output_path(str(source), str(tmp_path / "res") + "/") == tmp_path / "res" / "clip_proc.avi"
    assert resolve_output_path(str(source), str(tmp_path / "x.mp4")) == tmp_path / "x.mp4"
    assert not (tmp_path / "res").exists()


def test_output_path_existing_directory_and_missing_suffix(tmp_path) -> None:
    (tmp_path / "out").mkdir()
    assert resolve_output_path(str(tmp_path / "clip"), str(tmp_path / "out")) == tmp_path / "out" / "clip_proc.mp4"


def test_output_equal_to_input_is_refused(tmp_path) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"x")
    with pytest.raises(VideoError):
        resolve_output_path(str(source), str(source))
    with pytest.raises(VideoError):
        resolve_output_path(str(source), str(tmp_path / "." / "clip.mp4"))


def test_draw_associations_draws_box_and_label_inside_the_frame() -> None:
    frame = blank_frame()
    draw_associations(frame, [(7, (10.0, 30.0, 20.0, 20.0))])
    assert frame[30, 15].tolist() == [0, 255, 0]  # top edge
    assert frame.any()


def test_draw_associations_keeps_the_label_visible_for_boxes_at_the_top() -> None:
    frame = blank_frame()
    draw_associations(frame, [(1, (10, 0, 20, 20))])
    assert frame[24:45, 10:50].any()  # label drawn below the box, not above the frame


def test_read_fps_falls_back_for_zero_negative_and_nan() -> None:
    for bad in (0, -5, float("nan"), float("inf")):
        assert read_fps(FakeCapture([], fps=bad)) == 30.0
    assert read_fps(FakeCapture([], fps=24.0)) == 24.0


def test_seek_uses_the_capture_position_when_possible() -> None:
    cap = FakeCapture(frames(10))
    seek(cap, 4)
    assert cap.pos == 4


def test_seek_falls_back_to_reading_frames() -> None:
    cap = FakeCapture(frames(10), can_seek=False)
    seek(cap, 4)
    assert cap.pos == 4


def test_seek_past_the_end_raises() -> None:
    with pytest.raises(VideoError):
        seek(FakeCapture(frames(3), can_seek=False), 5)


def test_seek_zero_does_nothing() -> None:
    cap = FakeCapture(frames(3), can_seek=False)
    seek(cap, 0)
    assert cap.pos == 0


def test_make_writer_uses_the_frame_size_and_reports_failure() -> None:
    harness = Harness(FakeCapture([]))
    make_writer(harness.open_writer, Path("o.mp4"), 25.0, blank_frame(64, 48))
    assert harness.writers[0].args[2:] == (25.0, (64, 48))
    harness.writer_opened = False
    with pytest.raises(VideoError):
        make_writer(harness.open_writer, Path("o.mp4"), 25.0, blank_frame())


def test_process_writes_every_frame_with_the_source_fps_and_releases() -> None:
    harness = Harness(FakeCapture(frames(5), fps=25.0))
    assert run(harness) == 5
    writer = harness.writers[0]
    assert len(writer.frames) == 5 and writer.args[2] == 25.0 and writer.args[3] == (100, 80)
    assert writer.frames[0][20, 15].tolist() == [0, 255, 0]
    assert writer.released and harness.capture.released


def test_max_frames_limits_the_frames_and_does_not_read_an_extra_one() -> None:
    harness = Harness(FakeCapture(frames(10)))
    detector = Recorder()
    assert run(harness, detector, max_frames=3) == 3
    assert detector.calls == 3 and harness.capture.pos == 3


def test_start_frame_skips_frames_and_labels_stats_with_the_source_index() -> None:
    harness = Harness(FakeCapture(frames(10)))
    stats = StatsCollector()
    assert run(harness, start_frame=6, stats=stats) == 4
    assert [f["frame"] for f in stats.frames] == [6, 7, 8, 9]


def test_start_frame_beyond_the_frame_count_is_an_error_and_releases() -> None:
    harness = Harness(FakeCapture(frames(3)))
    with pytest.raises(VideoError):
        run(harness, start_frame=3)
    assert harness.capture.released and not harness.writers


def test_unknown_frame_count_does_not_block_start_frame() -> None:
    harness = Harness(FakeCapture(frames(5), total=0))
    assert run(harness, start_frame=2) == 3


def test_unopened_capture_is_an_error_and_released() -> None:
    harness = Harness(FakeCapture([], opened=False))
    with pytest.raises(VideoError):
        run(harness)
    assert harness.capture.released


def test_empty_video_is_an_error() -> None:
    with pytest.raises(VideoError):
        run(Harness(FakeCapture([], total=0)))


def test_writer_failure_releases_the_capture() -> None:
    harness = Harness(FakeCapture(frames(2)), writer_opened=False)
    with pytest.raises(VideoError):
        run(harness)
    assert harness.capture.released and harness.writers[0].released


def test_detector_error_still_releases_everything() -> None:
    harness = Harness(FakeCapture(frames(2)))
    with pytest.raises(RuntimeError):
        run(harness, Boom())
    assert harness.capture.released and harness.writers[0].released


def test_frames_without_detections_are_written_unchanged() -> None:
    harness = Harness(FakeCapture(frames(2)))
    run(harness, Recorder([]))
    assert not harness.writers[0].frames[0].any()


def test_stats_record_matches_new_tracks_and_active_trackers() -> None:
    harness = Harness(FakeCapture(frames(3)))
    stats = StatsCollector()
    run(harness, stats=stats)
    rows = [(f["detections"], f["new_tracks"], f["active_trackers"]) for f in stats.frames]
    assert rows == [(1, 1, 1), (1, 0, 1), (1, 0, 1)]


def write_clip(path: Path, count: int, width: int = 64, height: int = 48) -> None:
    """Write a small synthetic mp4v clip whose frame number is encoded in the brightness."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height))
    for index in range(count):
        writer.write(np.full((height, width, 3), 20 * index, dtype=np.uint8))
    writer.release()


def test_real_opencv_round_trip_with_start_frame_and_max_frames(tmp_path) -> None:
    source, target = tmp_path / "in.mp4", tmp_path / "out.mp4"
    write_clip(source, 8)
    tracker = MultiTracker(lambda: FakeTracker(), TrackingConfig())
    stats = StatsCollector()
    written = process_video(str(source), target, Recorder([]), tracker, start_frame=2, max_frames=4, stats=stats)
    assert written == 4 and [f["frame"] for f in stats.frames] == [2, 3, 4, 5]
    out = cv2.VideoCapture(str(target))
    assert int(out.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
    assert (int(out.get(cv2.CAP_PROP_FRAME_WIDTH)), int(out.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (64, 48)
    _, first = out.read()
    out.release()
    assert abs(float(first.mean()) - 40.0) < 15  # source frame 2, not frame 0


def test_real_opencv_missing_file_is_a_video_error(tmp_path) -> None:
    tracker = MultiTracker(lambda: FakeTracker(), TrackingConfig())
    with pytest.raises(VideoError):
        process_video(str(tmp_path / "nope.mp4"), tmp_path / "o.mp4", Recorder(), tracker)
    assert not (tmp_path / "o.mp4").exists()
