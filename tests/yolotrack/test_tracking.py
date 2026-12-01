import types

import cv2
import numpy as np
import pytest

from tests.yolotrack.fakes import FakeTracker, blank_frame
from yolotrack.detector import Detection
from yolotrack.tracking import MultiTracker, TrackingConfig, available_trackers, find_factory


class Factory:
    """Hands out scripted trackers and remembers them."""

    def __init__(self, answers=None, init_result=None) -> None:
        self.answers = answers
        self.init_result = init_result
        self.created: list = []

    def __call__(self):
        tracker = FakeTracker(self.answers, self.init_result)
        self.created.append(tracker)
        return tracker


def det(x: int, conf: float = 0.9, size: int = 10) -> Detection:
    return Detection((x, 0, size, size), conf)


def test_find_factory_direct_legacy_and_missing() -> None:
    direct = types.SimpleNamespace(TrackerKCF_create=lambda: "kcf")
    legacy = types.SimpleNamespace(legacy=types.SimpleNamespace(TrackerTLD_create=lambda: "tld"))
    assert find_factory("KCF", direct)() == "kcf"
    assert find_factory("TLD", legacy)() == "tld"
    assert find_factory("CSRT", direct) is None


def test_available_trackers_keeps_the_declared_order() -> None:
    module = types.SimpleNamespace(TrackerMIL_create=1, TrackerKCF_create=2)
    assert list(available_trackers(module)) == ["KCF", "MIL"]
    assert available_trackers(types.SimpleNamespace()) == {}


def test_a_new_confident_detection_starts_track_one() -> None:
    tracker = MultiTracker(Factory(), TrackingConfig())
    result = tracker.step(blank_frame(), [det(10)])
    assert result.associations == [(1, (10, 0, 10, 10))]
    assert (result.new_tracks, result.matched, result.ignored, result.active) == (1, 0, 0, 1)


def test_a_weak_detection_does_not_start_a_track() -> None:
    tracker = MultiTracker(Factory(), TrackingConfig(new_thresh=0.5))
    result = tracker.step(blank_frame(), [det(10, conf=0.4)])
    assert result.associations == [] and result.ignored == 1 and result.active == 0


def test_a_confident_detection_at_exactly_new_thresh_starts_a_track() -> None:
    tracker = MultiTracker(Factory(), TrackingConfig(new_thresh=0.5))
    assert tracker.step(blank_frame(), [det(10, conf=0.5)]).new_tracks == 1


def test_a_detection_over_the_prediction_keeps_the_id_even_if_weak() -> None:
    factory = Factory([(True, (10, 0, 10, 10))])
    tracker = MultiTracker(factory, TrackingConfig(reinit=False))
    tracker.step(blank_frame(), [det(10)])
    result = tracker.step(blank_frame(), [det(11, conf=0.1)])
    assert result.associations == [(1, (11, 0, 10, 10))] and result.matched == 1


def test_matched_tracker_is_reinitialised_on_the_detection_box() -> None:
    factory = Factory([(True, (10, 0, 10, 10))])
    tracker = MultiTracker(factory, TrackingConfig(reinit=True))
    tracker.step(blank_frame(), [det(10)])
    tracker.step(blank_frame(), [det(12)])
    assert len(factory.created) == 2
    assert factory.created[1].init_calls == [(12, 0, 10, 10)]
    assert tracker.tracks[1].tracker is factory.created[1]


def test_no_reinit_keeps_the_original_tracker() -> None:
    factory = Factory([(True, (10, 0, 10, 10))])
    tracker = MultiTracker(factory, TrackingConfig(reinit=False))
    tracker.step(blank_frame(), [det(10)])
    tracker.step(blank_frame(), [det(12)])
    assert len(factory.created) == 1


def test_reinit_failure_keeps_the_old_tracker() -> None:
    factory = Factory([(True, (10, 0, 10, 10))])
    tracker = MultiTracker(factory, TrackingConfig(reinit=True))
    tracker.step(blank_frame(), [det(10)])
    first = tracker.tracks[1].tracker
    factory.init_result = False
    tracker.step(blank_frame(), [det(12)])
    assert tracker.tracks[1].tracker is first and tracker.tracks[1].bbox == (12, 0, 10, 10)


def test_init_refusal_for_a_new_track_ignores_the_detection() -> None:
    tracker = MultiTracker(Factory(init_result=False), TrackingConfig())
    result = tracker.step(blank_frame(), [det(10)])
    assert (result.new_tracks, result.ignored, result.active) == (0, 1, 0)
    assert tracker.next_id == 1


def test_two_detections_on_one_tracker_start_one_new_track_for_the_second() -> None:
    factory = Factory([(True, (10, 0, 10, 10))])
    tracker = MultiTracker(factory, TrackingConfig(reinit=False))
    tracker.step(blank_frame(), [det(10)])
    result = tracker.step(blank_frame(), [det(11), det(60)])
    assert sorted(i for i, _ in result.associations) == [1, 2]
    assert result.matched == 1 and result.new_tracks == 1


def test_failed_update_falls_back_to_the_last_box() -> None:
    factory = Factory([(False, (0, 0, 0, 0))])
    tracker = MultiTracker(factory, TrackingConfig(reinit=False))
    tracker.step(blank_frame(), [det(10)])
    result = tracker.step(blank_frame(), [det(10)])
    assert result.associations == [(1, (10, 0, 10, 10))]


def test_invalid_prediction_falls_back_to_the_last_box() -> None:
    factory = Factory([(True, (float("nan"), 0, 5, 5))])
    tracker = MultiTracker(factory, TrackingConfig(reinit=False))
    tracker.step(blank_frame(), [det(10)])
    tracker.step(blank_frame(), [])
    assert tracker.tracks[1].pred_bbox == (10, 0, 10, 10)


def test_tracker_is_removed_after_buffer_frames_without_a_match() -> None:
    tracker = MultiTracker(Factory([(True, (10, 0, 10, 10))]), TrackingConfig(buffer=3, reinit=False))
    tracker.step(blank_frame(), [det(10)])
    assert [tracker.step(blank_frame(), []).active for _ in range(3)] == [1, 1, 0]


def test_a_match_resets_the_lost_counter() -> None:
    tracker = MultiTracker(Factory([(True, (10, 0, 10, 10))]), TrackingConfig(buffer=3, reinit=False))
    tracker.step(blank_frame(), [det(10)])
    tracker.step(blank_frame(), [])
    tracker.step(blank_frame(), [])
    tracker.step(blank_frame(), [det(10)])
    assert tracker.tracks[1].lost == 0
    assert tracker.step(blank_frame(), []).active == 1


def test_buffer_of_one_drops_a_tracker_at_the_first_miss() -> None:
    tracker = MultiTracker(Factory([(True, (10, 0, 10, 10))]), TrackingConfig(buffer=1, reinit=False))
    tracker.step(blank_frame(), [det(10)])
    assert tracker.step(blank_frame(), []).active == 0


def test_ids_are_never_reused() -> None:
    tracker = MultiTracker(Factory([(True, (10, 0, 10, 10))]), TrackingConfig(buffer=1, reinit=False))
    tracker.step(blank_frame(), [det(10)])
    tracker.step(blank_frame(), [])
    result = tracker.step(blank_frame(), [det(10)])
    assert result.associations[0][0] == 2


def test_tracker_ids_follow_the_best_overlap_not_the_detection_order() -> None:
    factory = Factory([(True, (0, 0, 10, 10))])
    tracker = MultiTracker(factory, TrackingConfig(reinit=False))
    tracker.step(blank_frame(), [det(0)])
    result = tracker.step(blank_frame(), [det(4), det(1)])
    ids = {box[0]: track_id for track_id, box in result.associations}
    assert ids == {1: 1, 4: 2}


class RaisingTracker(FakeTracker):
    """Tracker whose init raises cv2.error, as OpenCV does for a box covering the frame."""

    def init(self, frame, box):
        raise cv2.error("init failed")


def test_cv2_error_on_init_ignores_a_new_detection_instead_of_crashing() -> None:
    tracker = MultiTracker(RaisingTracker, TrackingConfig())
    result = tracker.step(blank_frame(), [det(10)])
    assert (result.new_tracks, result.ignored, result.active) == (0, 1, 0)


def test_cv2_error_on_reinit_keeps_the_old_tracker() -> None:
    factory = Factory([(True, (10, 0, 10, 10))])
    tracker = MultiTracker(factory, TrackingConfig(reinit=True))
    tracker.step(blank_frame(), [det(10)])
    first = tracker.tracks[1].tracker
    tracker.factory = RaisingTracker
    result = tracker.step(blank_frame(), [det(12)])
    assert tracker.tracks[1].tracker is first and result.matched == 1


def moving_square_frame(x: int) -> np.ndarray:
    """A textured frame with a bright square at column ``x``."""
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 60, (120, 160, 3), dtype=np.uint8)
    frame[40:70, x : x + 30] = 255
    return frame


def test_real_mil_tracker_accepts_the_box_types_used_and_follows_the_square() -> None:
    factory = available_trackers().get("MIL")
    if factory is None:
        pytest.skip("this OpenCV build has no MIL tracker")
    tracker = MultiTracker(factory, TrackingConfig(reinit=True))
    box = (30, 40, 30, 30)
    first = tracker.step(moving_square_frame(30), [Detection(box, 0.9)])
    assert first.associations == [(1, box)]
    second = tracker.step(moving_square_frame(34), [Detection((34, 40, 30, 30), 0.9)])
    assert second.associations == [(1, (34, 40, 30, 30))] and second.matched == 1
    tracker.step(moving_square_frame(38), [])
    pred = tracker.tracks[1].pred_bbox
    assert all(isinstance(v, float) for v in pred) and abs(pred[0] - 38) < 10


@pytest.mark.parametrize("size", [(7, 20), (20, 7), (1, 1)])
def test_a_box_below_the_minimum_size_never_gets_a_tracker(size) -> None:
    factory = Factory()
    tracker = MultiTracker(factory, TrackingConfig())
    result = tracker.step(blank_frame(), [Detection((10, 10, *size), 0.9)])
    assert result.ignored == 1 and result.active == 0 and factory.created == []


def test_reinit_on_a_tiny_box_keeps_the_old_tracker() -> None:
    factory = Factory()
    tracker = MultiTracker(factory, TrackingConfig(high_thresh=0.1, low_thresh=0.0, match_thresh=0.0))
    tracker.step(blank_frame(), [Detection((10, 10, 8, 8), 0.9)])
    first = tracker.tracks[1].tracker
    result = tracker.step(blank_frame(), [Detection((10, 10, 8, 7), 0.9)])
    assert result.matched == 1 and tracker.tracks[1].tracker is first and len(factory.created) == 1


class RaisingUpdateTracker(FakeTracker):
    """Tracker whose update raises cv2.error."""

    def update(self, frame):
        raise cv2.error("update failed")


def test_cv2_error_on_update_falls_back_to_the_last_box_instead_of_crashing() -> None:
    tracker = MultiTracker(FakeTracker, TrackingConfig())
    tracker.step(blank_frame(), [det(10)])
    tracker.tracks[1].tracker = RaisingUpdateTracker()
    result = tracker.step(blank_frame(), [det(12)])
    assert tracker.tracks[1].pred_bbox == (10, 0, 10, 10)
    assert result.matched == 1
