import math

import pytest

from yolotrack.geometry import box_iou, clip_box, is_valid_box, round_half_up, xyxy_to_xywh


def test_round_half_up_goes_up_on_halves() -> None:
    assert [round_half_up(v) for v in (0.5, 1.5, 2.5, 2.4, -0.5)] == [1, 2, 3, 2, 0]


def test_xyxy_to_xywh_rounds_corners_not_width() -> None:
    # truncating the width of 10.4 -> 20.9 would give 10; rounding the corners gives 11
    assert xyxy_to_xywh(10.4, 5.0, 20.9, 15.0) == (10, 5, 11, 10)


def test_clip_box_inside_is_unchanged() -> None:
    assert clip_box((10, 10, 20, 20), 100, 100) == (10, 10, 20, 20)


def test_clip_box_cuts_at_every_border() -> None:
    assert clip_box((-5, -5, 20, 20), 100, 100) == (0, 0, 15, 15)
    assert clip_box((90, 90, 20, 20), 100, 100) == (90, 90, 10, 10)


@pytest.mark.parametrize("box", [(200, 10, 20, 20), (-30, 10, 20, 20), (10, 10, 0, 5), (10, 10, 5, -1)])
def test_clip_box_returns_none_when_empty(box) -> None:
    assert clip_box(box, 100, 100) is None


def test_is_valid_box() -> None:
    assert is_valid_box((0, 0, 1, 1))
    assert not is_valid_box((0, 0, 0, 1))
    assert not is_valid_box((0, 0, 1, -1))
    assert not is_valid_box((0, 0, math.nan, 1))
    assert not is_valid_box((0, 0, math.inf, 1))


def test_iou_identical_is_one() -> None:
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)


def test_iou_half_overlap() -> None:
    # intersection 50, union 150
    assert box_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3)


def test_iou_disjoint_and_touching_are_zero() -> None:
    assert box_iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert box_iou((0, 0, 10, 10), (10, 0, 10, 10)) == 0.0


def test_iou_degenerate_box_is_zero_without_dividing_by_zero() -> None:
    assert box_iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0
    assert box_iou((0, 0, 10, 10), (0, 0, -5, 10)) == 0.0
    assert box_iou((0, 0, 10, 10), (0, 0, math.nan, 10)) == 0.0
