import argparse
import json
from pathlib import Path
from typing import Optional

import pytest

from tests.yolotrack.fakes import FakeTracker
from yolotrack import cli
from yolotrack.tracking import FrameResult
from yolotrack.video import VideoError

README = Path(__file__).resolve().parents[2] / "README.md"


class Calls:
    """Records what main() hands to process_video."""

    def __init__(self) -> None:
        self.args: tuple = ()
        self.model_path = ""
        self.error: Optional[Exception] = None

    def load_model(self, path):
        self.model_path = path
        return object()

    def process_video(self, input_path, output, detector, tracker, start_frame, max_frames, stats):
        self.args = (input_path, output, detector, tracker, start_frame, max_frames, stats)
        if self.error:
            raise self.error
        if stats is not None:
            stats.record(0, FrameResult([(1, (0, 0, 1, 1))], 1, 0, 1, 0, 1))
        return 4


def make_video(folder: Path, name: str = "v.mp4") -> Path:
    path = folder / name
    path.write_bytes(b"x")
    return path


@pytest.fixture
def calls(monkeypatch, tmp_path) -> Calls:
    make_video(tmp_path)
    monkeypatch.chdir(tmp_path)
    recorder = Calls()
    monkeypatch.setattr(cli, "load_model", recorder.load_model)
    monkeypatch.setattr(cli, "process_video", recorder.process_video)
    monkeypatch.setattr(cli, "available_trackers", lambda: {"KCF": FakeTracker, "CSRT": FakeTracker})
    monkeypatch.setattr(cli, "cuda_available", lambda: True)
    return recorder


def test_defaults_are_passed_through(calls, tmp_path, capsys) -> None:
    assert cli.main(["--input", str(tmp_path / "v.mp4")]) == 0
    input_path, output, detector, tracker, start, frames, stats = calls.args
    assert output == tmp_path / "v_proc.mp4" and start == 0 and frames is None and stats is None
    assert detector.conf == 0.25 and detector.device is None and calls.model_path == "yolov8n.pt"
    config = tracker.config
    assert (config.high_thresh, config.low_thresh, config.match_thresh) == (0.7, 0.3, 0.3)
    assert (config.new_thresh, config.buffer, config.reinit) == (0.5, 30, True)
    out = capsys.readouterr().out
    assert "Done. 4 frames saved" in out and "Elapsed time:" in out


def test_options_are_passed_through(calls, tmp_path) -> None:
    argv = ["--input", "v.mp4", "--output", str(tmp_path / "o.mp4"), "--device", "cuda", "--conf", "0.4", "--frames", "9"]
    argv += ["--start_frame", "3", "--tracker", "CSRT", "--no_reinit", "--track_buffer", "5", "--model", "m.pt"]
    assert cli.main(argv) == 0
    _, output, detector, tracker, start, frames, _ = calls.args
    assert output == tmp_path / "o.mp4" and detector.device == "cuda:0" and detector.conf == 0.4
    assert (start, frames, tracker.config.buffer, tracker.config.reinit) == (3, 9, 5, False)
    assert calls.model_path == "m.pt"


def test_output_directory_is_created(calls, tmp_path) -> None:
    assert cli.main(["--input", "v.mp4", "--output", str(tmp_path / "new") + "/"]) == 0
    assert (tmp_path / "new").is_dir()


def test_video_error_exits_non_zero_and_names_the_problem(calls, capsys) -> None:
    calls.error = VideoError("cannot open video: v.mp4")
    assert cli.main(["--input", "v.mp4"]) == 1
    assert "Error: cannot open video" in capsys.readouterr().err


def test_output_equal_to_input_exits_non_zero(calls, tmp_path, capsys) -> None:
    source = tmp_path / "v.mp4"
    assert cli.main(["--input", str(source), "--output", str(source)]) == 1
    assert "overwrite" in capsys.readouterr().err
    assert calls.args == ()


def test_stats_equal_to_output_exits_non_zero(calls, tmp_path) -> None:
    target = tmp_path / "o.mp4"
    assert cli.main(["--input", "v.mp4", "--output", str(target), "--stats", str(target)]) == 1


def test_stats_report_is_written_with_file_names_only(calls, tmp_path, capsys) -> None:
    report_path = tmp_path / "reports" / "s.json"
    assert cli.main(["--input", str(tmp_path / "v.mp4"), "--stats", str(report_path)]) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    settings = report["summary"]["settings"]
    assert settings["input"] == "v.mp4" and settings["output"] == "v_proc.mp4" and settings["stats"] == "s.json"
    assert report["summary"]["frames"] == 1 and report["summary"]["unique_ids"] == 1
    assert str(tmp_path) not in report_path.read_text(encoding="utf-8")
    assert "Statistics saved" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra",
    [
        ["--conf", "1.5"],
        ["--conf", "abc"],
        ["--track_high_thresh", "-0.1"],
        ["--match_thresh", "2"],
        ["--new_track_thresh", "1.01"],
        ["--track_buffer", "0"],
        ["--track_buffer", "x"],
        ["--frames", "0"],
        ["--frames", "-3"],
        ["--start_frame", "-1"],
        ["--tracker", "NOPE"],
        ["--device", "tpu"],
        ["--track_low_thresh", "0.8", "--track_high_thresh", "0.5"],
    ],
)
def test_invalid_arguments_exit_with_code_two(calls, extra) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--input", "v.mp4", *extra])
    assert exit_info.value.code == 2


def test_blank_input_and_missing_input_exit_with_code_two(calls) -> None:
    for argv in (["--input", "  "], []):
        with pytest.raises(SystemExit) as exit_info:
            cli.main(argv)
        assert exit_info.value.code == 2


def test_unavailable_default_tracker_exits_with_code_two(monkeypatch) -> None:
    monkeypatch.setattr(cli, "available_trackers", lambda: {"MIL": FakeTracker})
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--input", "v.mp4"])
    assert exit_info.value.code == 2


def test_new_track_thresh_below_conf_warns(calls, capsys) -> None:
    cli.main(["--input", "v.mp4", "--conf", "0.6", "--new_track_thresh", "0.5"])
    assert "effective minimum" in capsys.readouterr().err


def test_type_parsers() -> None:
    assert cli.unit_float("0") == 0.0 and cli.unit_float("1") == 1.0
    assert cli.non_negative_int("0") == 0 and cli.positive_int("1") == 1
    for parser, bad in ((cli.unit_float, "2"), (cli.positive_int, "0"), (cli.non_negative_int, "-1"), (cli.positive_int, "1.5")):
        with pytest.raises(argparse.ArgumentTypeError):
            parser(bad)


def test_format_elapsed() -> None:
    assert cli.format_elapsed(0) == "0h 0m 0s"
    assert cli.format_elapsed(3725.9) == "1h 2m 5s"


def test_every_option_is_in_the_readme_table() -> None:
    parser = cli.build_parser(["KCF", "CSRT"])
    table = cli.markdown_arguments_table(parser)
    assert table in README.read_text(encoding="utf-8")
    assert "`--no_reinit`" in table and "`--stats`" in table


def test_missing_input_exits_non_zero_before_loading_the_model(calls, capsys) -> None:
    assert cli.main(["--input", "absent.mp4"]) == 1
    assert "not found" in capsys.readouterr().err
    assert calls.model_path == ""


def test_unwritable_stats_path_exits_non_zero_with_a_message(calls, tmp_path, capsys) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    assert cli.main(["--input", "v.mp4", "--stats", str(blocker / "s.json")]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cuda_requested_without_cuda_exits_non_zero_before_loading_the_model(calls, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "cuda_available", lambda: False)
    assert cli.main(["--input", "v.mp4", "--device", "cuda"]) == 1
    assert "CUDA is not available" in capsys.readouterr().err
    assert calls.model_path == ""
