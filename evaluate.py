"""One-class 101-point AP at IoU 0.50. Identical inference for both runtimes."""

import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import cv2
from detector import Detector, draw, SIZE
from prepare import truth
from audit import verify
import hashlib


def iou(a, b):
    w = max(0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    h = max(0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    union = sum((x["x2"] - x["x1"]) * (x["y2"] - x["y1"]) for x in (a, b)) - w * h
    return w * h / union


def match(pred, gt):
    remaining = list(gt)
    ranked = []
    for box in sorted(pred, key=lambda x: -x["score"]):
        best = max(remaining, key=lambda x: iou(x, box), default=None)
        hit = best is not None and iou(best, box) >= 0.5
        if hit:
            remaining.remove(best)
        ranked.append((box["score"], int(hit)))
    return ranked, len(remaining)


def ap50(ranked, total):
    if total == 0:
        raise ValueError("No ground truth positives")
    if not ranked:
        return 0.0
    tp = np.cumsum([hit for _, hit in sorted(ranked, key=lambda x: -x[0])])
    recall = tp / total
    precision = tp / np.arange(1, len(tp) + 1)
    return float(
        np.mean([precision[recall >= r].max(initial=0.0) for r in np.arange(101) / 100])
    )


models = {
    "B": ("runs/B/weights/final.pt", "B"),
    "ONNX": ("model/obstacle.onnx", "B"),
    "COCO": ("yolov8n.pt", "B"),
    "A": ("runs/A/weights/final.pt", "A"),
}


def evaluate(key, subset, conf):
    path, split = models[key]
    split_id = verify()
    if (
        key != "COCO"
        and Path("experiments", split, "split_id.txt").read_text() != split_id
    ):
        raise ValueError("The model training split differs from the current data")
    predict = Detector(path, boat=key == "COCO")
    names = Path(f"splits/{split}_{subset}.txt").read_text().splitlines()
    for _ in range(5):
        predict(cv2.imread("data/images/" + names[0]), 0.001)
    times, ranked = [], []
    total = fp = fn = 0
    folder = Path("data/candidates")
    folder.mkdir(exist_ok=True)
    details = {}
    for name in names:
        image = cv2.imread("data/images/" + name)
        gt = truth(name)
        start = time.perf_counter()
        boxes = predict(image, 0.001)
        times.append((time.perf_counter() - start) * 1000)
        ranked.extend(match(boxes, gt)[0])
        total += len(gt)
        visible = [b for b in boxes if b["score"] >= conf]
        matched, miss = match(visible, gt)
        extra = sum(1 - hit for _, hit in matched)
        fp += extra
        fn += miss
        details[name] = dict(boxes=visible, miss=miss, extra=extra)
        if key == "B" and subset == "test" and (miss or extra):
            draw(image, gt, (70, 230, 50))
            draw(image, visible, (0, 110, 255))
            cv2.imwrite(str(folder / f"{name[:-4]}_FN{miss}_FP{extra}.jpg"), image)
    Path(f"data/{key}_{subset}_boxes.json").write_text(json.dumps(details))
    return dict(
        model=key,
        input_size=SIZE,
        model_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        split_id=split_id,
        subset=subset,
        split=split,
        frames=len(names),
        objects=total,
        map50=ap50(ranked, total),
        mean_ms=float(np.mean(times)),
        p95_ms=float(np.percentile(times, 95)),
        threshold=conf,
        false_positives=fp,
        misses=fn,
        host=platform.platform(),
        cpu=platform.processor()
        or next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            platform.machine(),
        )
        if Path("/proc/cpuinfo").is_file()
        else platform.machine(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", choices=list(models))
    p.add_argument("--subset", choices=["val", "test"], default="val")
    p.add_argument("--conf", type=float, default=0.15)
    args = p.parse_args()
    Path("experiments").mkdir(exist_ok=True)
    for k in args.models:
        data = evaluate(k, args.subset, args.conf)
        print(data)
        Path(f"experiments/{k}_{args.subset}.json").write_text(
            json.dumps(data, indent=2)
        )
