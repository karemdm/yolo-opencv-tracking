from yolotrack.association import is_match, match_detections


def test_is_match_strong_and_intermediate() -> None:
    assert is_match(0.8, 0.7, 0.3, 0.3)
    assert is_match(0.5, 0.7, 0.3, 0.3)


def test_is_match_rejects_weak_and_boundary_of_match_thresh() -> None:
    assert not is_match(0.2, 0.7, 0.3, 0.3)
    assert not is_match(0.3, 0.7, 0.3, 0.3)  # must exceed match_thresh
    assert not is_match(0.0, 0.0, 0.0, 0.0)  # zero overlap never matches


def test_is_match_effective_minimum_is_the_larger_of_low_and_match() -> None:
    assert not is_match(0.35, 0.7, 0.3, 0.4)
    assert not is_match(0.35, 0.7, 0.4, 0.3)
    assert is_match(0.45, 0.7, 0.4, 0.3)


def test_match_prefers_the_best_pair_whatever_the_detection_order() -> None:
    tracks = {1: (0, 0, 10, 10)}
    weak = (4, 0, 10, 10)  # iou 0.43
    strong = (1, 0, 10, 10)  # iou 0.82
    assert match_detections([weak, strong], tracks, 0.7, 0.3, 0.3) == {1: 1}
    assert match_detections([strong, weak], tracks, 0.7, 0.3, 0.3) == {0: 1}


def test_a_tracker_is_matched_at_most_once() -> None:
    tracks = {1: (0, 0, 10, 10)}
    matches = match_detections([(0, 0, 10, 10), (1, 0, 10, 10)], tracks, 0.7, 0.3, 0.3)
    assert list(matches.values()) == [1] and len(matches) == 1


def test_second_best_tracker_is_used_when_the_best_is_taken() -> None:
    tracks = {1: (0, 0, 10, 10), 2: (3, 0, 10, 10)}
    matches = match_detections([(0, 0, 10, 10), (1, 0, 10, 10)], tracks, 0.7, 0.3, 0.3)
    assert matches == {0: 1, 1: 2}


def test_no_trackers_or_no_detections() -> None:
    assert match_detections([(0, 0, 5, 5)], {}, 0.7, 0.3, 0.3) == {}
    assert match_detections([], {1: (0, 0, 5, 5)}, 0.7, 0.3, 0.3) == {}


def test_ties_are_broken_deterministically() -> None:
    tracks = {2: (0, 0, 10, 10), 1: (0, 0, 10, 10)}
    assert match_detections([(0, 0, 10, 10)], tracks, 0.7, 0.3, 0.3) == {0: 1}
