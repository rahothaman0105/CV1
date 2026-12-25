"""Measure input resizing and inference on 40 resampled B validation frames."""

import json
import time
from pathlib import Path

import cv2
import numpy as np

from detector import Detector


def benchmark():
    model = Detector("model/obstacle.onnx")
    names = Path("splits/B_val.txt").read_text().splitlines()[::5]
    for i in range(5):
        model(cv2.imread("data/images/" + names[i]))
    scores = {}
    for w, h in [(640, 480), (1920, 1080)]:
        ts = []
        for n in names:
            im = cv2.resize(cv2.imread("data/images/" + n), (w, h))
            start = time.perf_counter()
            model(im)
            ts.append((time.perf_counter() - start) * 1000)
        scores[str(w)] = dict(
            frames=len(ts),
            width=w,
            height=h,
            mean_ms=np.mean(ts),
            p95_ms=np.percentile(ts, 95),
        )
        print(scores, flush=True)
    Path("experiments/input_size.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    benchmark()
