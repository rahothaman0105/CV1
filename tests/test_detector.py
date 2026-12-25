import numpy as np
from detector import preprocess, postprocess


def test_padding_duplicates_and_clipping():
    image = np.zeros((480, 640, 3), np.uint8)
    _, geom = preprocess(image)
    out = np.array(
        [[[256, 256, 512, 384, 0.9], [256, 256, 512, 384, 0.8], [50, 10, 10, 5, 0.8]]],
        dtype=np.float32,
    )
    boxes = postprocess(out.transpose(0, 2, 1), geom, image.shape, 0.5)
    assert len(boxes) == 1
    assert [boxes[0][k] for k in ("x1", "y1", "x2", "y2")] == [0, 0, 640, 480]


def test_thin_image():
    assert preprocess(np.zeros((1, 2000, 3), np.uint8))[0].shape == (1, 3, 512, 512)
