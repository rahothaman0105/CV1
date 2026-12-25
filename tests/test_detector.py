"""Check letterboxing and duplicate suppression at both studied resolutions."""
import numpy as np
import pytest
import detector


@pytest.mark.parametrize("side,center,height", [(512, 256, 384), (768, 384, 576)])
def test_padding_duplicates_and_clipping(monkeypatch, side, center, height):
    monkeypatch.setattr(detector, "SIZE", side)
    image = np.zeros((480, 640, 3), np.uint8)
    tensor, geometry = detector.preprocess(image)
    assert tensor.shape == (1, 3, side, side)
    assert geometry == (0, (side - height) // 2, side / 640, height / 480)
    rows = np.array(
        [
            [center, center, side, height, 0.9],
            [center, center, side, height, 0.8],
            [50, 10, 10, 5, 0.8],
        ],
        dtype=np.float32,
    )
    boxes = detector.postprocess(rows.T[None], geometry, image.shape, 0.5)
    assert len(boxes) == 1
    assert [boxes[0][k] for k in ("x1", "y1", "x2", "y2")] == [0, 0, 640, 480]
    assert boxes[0]["score"] == pytest.approx(0.9)


@pytest.mark.parametrize("side", [512, 768])
def test_thin_image(monkeypatch, side):
    monkeypatch.setattr(detector, "SIZE", side)
    tensor, geometry = detector.preprocess(np.zeros((1, 2000, 3), np.uint8))
    assert tensor.shape == (1, 3, side, side)
    assert geometry == (0, (side - 1) // 2, side / 2000, 1.0)
