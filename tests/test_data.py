import numpy as np
import pytest
from prepare import split, yolo_labels
from fetch import sample


def test_conversion():
    assert yolo_labels([], 640, 480) == ""
    row = yolo_labels(np.array([1, 1, 100, 50]), 200, 100)
    assert list(map(float, row.split())) == [0, 0.25, 0.25, 0.5, 0.5]
    with pytest.raises(ValueError):
        yolo_labels([[2, 2, -3, 5]], 100, 100)


def test_grouping():
    groups = {
        f"kope{s}-00-{j}": [f"kope{s}-00-{j}_{i}.jpg" for i in range(8)]
        for s in (67, 71, 75, 81, 82)
        for j in (1, 2)
    }
    result = split(groups)
    assert result == split(groups)
    a, b = result.values()
    assert list(map(len, a.values())) == list(map(len, b.values()))
    assert sum(len({x.split("-")[0] for x in p}) for p in b.values()) == 5
    assert set(sum(a.values(), [])) == set(sum(b.values(), []))
    assert len(set(sum(a.values(), []))) == 80


def test_frame_pairing():
    class Archive:
        def namelist(self):
            return [f"root/seq/ground_truth/{i:08d}L.mat" for i in range(16)]

    pairs = list(sample(Archive()))
    assert len(pairs) == 8
    assert pairs[0][1] == "00000001L"
    assert pairs[0][-1] == "video_data/seq/frames/00000001L.jpg"
