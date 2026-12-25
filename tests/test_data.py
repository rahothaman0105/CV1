import numpy as np
import pytest

from fetch import sample
from prepare import split, yolo_labels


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
            return [f"root/seq/ground_truth/{i:08d}L.mat" for i in range(80)]

    pairs = list(sample(Archive()))
    assert len(pairs) == 40
    assert pairs[0][1] == "00000001L"
    assert pairs[0][-1] == "video_data/seq/frames/00000001L.jpg"


def test_committed_splits():
    from collections import defaultdict
    from pathlib import Path

    folder = Path("splits")
    groups = defaultdict(list)
    for part, size in [("train", 680), ("val", 200), ("test", 240)]:
        frames = (folder / f"B_{part}.txt").read_text().splitlines()
        assert len(frames) == size
        for name in frames:
            groups[name.split("_")[0]].append(name)
    assert len(groups) == 28
    assert all(len(set(names)) == len(names) == 40 for names in groups.values())
    for tag, parts in split(groups).items():
        for part, names in parts.items():
            assert (folder / f"{tag}_{part}.txt").read_text().splitlines() == names
