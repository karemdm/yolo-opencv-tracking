import numpy as np

from tests.yolotrack.fakes import blank_frame
from yolotrack.detector import Detection, PersonDetector, detections_from_results, device_argument


class FakeBoxes:
    def __init__(self, rows) -> None:
        self.data = np.array(rows, dtype=float) if rows else np.zeros((0, 6))


class FakeResult:
    def __init__(self, rows) -> None:
        self.boxes = FakeBoxes(rows)


class FakeModel:
    def __init__(self) -> None:
        self.calls: list = []

    def __call__(self, frame, **kwargs):
        self.calls.append(kwargs)
        return [FakeResult([[0.0, 0.0, 10.0, 10.0, 0.5, 0.0]])]


def test_device_argument() -> None:
    assert device_argument("auto") is None
    assert device_argument("cpu") == "cpu"
    assert device_argument("cuda") == "cuda:0"


def test_conversion_rounds_clips_and_drops_empty_boxes() -> None:
    rows = [
        [10.4, 5.0, 20.9, 15.0, 0.9, 0.0],
        [-10.0, -10.0, 30.0, 30.0, 0.6, 0.0],  # clipped to the frame corner
        [500.0, 5.0, 600.0, 50.0, 0.8, 0.0],  # fully outside a 100 px wide frame
    ]
    result = detections_from_results([FakeResult(rows)], 100, 80)
    assert result == [Detection((10, 5, 11, 10), 0.9), Detection((0, 0, 30, 30), 0.6)]


def test_conversion_skips_rows_with_non_finite_values() -> None:
    rows = [
        [float("nan"), 5.0, 20.0, 15.0, 0.9, 0.0],
        [10.0, 5.0, float("inf"), 15.0, 0.9, 0.0],
        [10.0, 5.0, 20.0, 15.0, float("nan"), 0.0],
        [10.0, 5.0, 20.0, 15.0, 0.7, 0.0],
    ]
    assert detections_from_results([FakeResult(rows)], 100, 80) == [Detection((10, 5, 10, 10), 0.7)]


def test_conversion_accepts_rows_with_a_track_id_column() -> None:
    rows = [[1.0, 1.0, 11.0, 21.0, 0.7, 3.0, 0.0]]
    assert detections_from_results([FakeResult(rows)], 100, 80) == [Detection((1, 1, 10, 20), 0.7)]


def test_conversion_of_an_empty_result() -> None:
    assert detections_from_results([FakeResult([])], 100, 80) == []


def test_person_detector_calls_the_model_quietly_on_the_person_class() -> None:
    model = FakeModel()
    detector = PersonDetector(model, conf=0.4, device="cpu")
    assert detector(blank_frame()) == [Detection((0, 0, 10, 10), 0.5)]
    assert model.calls == [{"classes": [0], "conf": 0.4, "device": "cpu", "verbose": False}]
