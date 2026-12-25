from evaluate import match, ap50
import pytest


def test_duplicates_empty_frame_and_miss():
    box = dict(x1=1, y1=2, x2=5, y2=6, score=0.8)
    ranked, miss = match([box, box], [box])
    assert ranked == [(0.8, 1), (0.8, 0)] and miss == 0
    assert match([box], []) == ([(0.8, 0)], 0)
    assert match([], [box]) == ([], 1)
    assert ap50(ranked, 1) == 1
    assert ap50([(0.9, 0)] + ranked, 1) == pytest.approx(0.5)
    assert ap50([], 1) == 0
