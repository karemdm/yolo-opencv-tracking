import json

import pytest

from yolotrack.stats import StatsCollector, sanitize_settings
from yolotrack.tracking import FrameResult


def make_result(ids, detections, matched, new, active) -> FrameResult:
    return FrameResult([(i, (0, 0, 1, 1)) for i in ids], detections, matched, new, 0, active)


def test_sanitize_settings_reduces_paths_to_file_names() -> None:
    clean = sanitize_settings({"input": "C:/videos/a.mp4", "output": "/tmp/out/a_proc.mp4", "model": "m.pt", "stats": "", "conf": 0.25})
    assert clean == {"input": "a.mp4", "output": "a_proc.mp4", "model": "m.pt", "stats": "", "conf": 0.25}


def test_summary_of_no_frames_is_all_zero() -> None:
    summary = StatsCollector().summary({}, 0.0)
    assert summary["frames"] == 0 and summary["detections_mean"] == 0.0 and summary["active_trackers_max"] == 0


def test_summary_counts_frames_ids_mean_and_max() -> None:
    stats = StatsCollector()
    stats.record(5, make_result([1], 1, 0, 1, 1))
    stats.record(6, make_result([1, 2], 3, 1, 1, 2))
    summary = stats.summary({"input": "d/v.mp4"}, 1.23456)
    assert summary["frames"] == 2 and summary["unique_ids"] == 2
    assert summary["detections_mean"] == 2.0 and summary["detections_max"] == 3
    assert summary["active_trackers_mean"] == 1.5 and summary["active_trackers_max"] == 2
    assert summary["elapsed_seconds"] == 1.235
    assert summary["settings"] == {"input": "v.mp4"}
    assert stats.frames[0] == {"frame": 5, "detections": 1, "matched": 0, "new_tracks": 1, "ignored": 0, "active_trackers": 1}


def test_write_creates_the_folder_and_valid_json(tmp_path) -> None:
    stats = StatsCollector()
    stats.record(0, make_result([1], 1, 0, 1, 1))
    target = tmp_path / "deep" / "stats.json"
    stats.write(str(target), {"output": str(tmp_path / "o.mp4")}, 2.0)
    report = json.loads(target.read_text(encoding="utf-8"))
    assert report["summary"]["settings"]["output"] == "o.mp4"
    assert report["frames"][0]["frame"] == 0
    assert str(tmp_path) not in target.read_text(encoding="utf-8")


def test_mean_is_rounded_to_three_decimals() -> None:
    stats = StatsCollector()
    for index, count in enumerate((1, 0, 0)):
        stats.record(index, make_result([], count, 0, 0, 0))
    assert stats.summary({}, 0)["detections_mean"] == pytest.approx(0.333)
