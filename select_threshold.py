"""Choose a deployment cutoff by F1 on B validation, before opening either test set."""

import json
from pathlib import Path
import cv2
from detector import Detector
from prepare import truth
from evaluate import match
from audit import verify


def tune():
    verify()
    model = Detector("model/obstacle.onnx")
    data = []
    for n in Path("splits/B_val.txt").read_text().splitlines():
        data.append((model(cv2.imread("data/images/" + n), 0.001), truth(n)))
    results = []
    for conf in [i / 100 for i in range(5, 91, 5)]:
        tp = fp = fn = 0
        for pred, gt in data:
            matches, miss = match([p for p in pred if p["score"] >= conf], gt)
            hits = sum(hit for _, hit in matches)
            tp += hits
            fp += len(matches) - hits
            fn += miss
        results.append(
            dict(conf=conf, tp=tp, fp=fp, fn=fn, f1=2 * tp / (2 * tp + fp + fn))
        )
    Path("experiments/threshold.json").write_text(json.dumps(results, indent=2))
    print(max(results, key=lambda r: r["f1"])["conf"])


if __name__ == "__main__":
    tune()
