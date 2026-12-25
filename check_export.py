"""Compare the evaluator's PyTorch and ONNX predictions on identical frames."""

import json
from pathlib import Path


def compare():
    def load(tag):
        return json.loads(Path(f"data/{tag}_test_boxes.json").read_text())

    reference, export = load("B"), load("ONNX")
    expected = set(Path("splits/B_test.txt").read_text().splitlines())
    if reference.keys() != expected or export.keys() != expected:
        raise ValueError("Re-evaluate B and ONNX on the full Split B test set.")
    count = 0
    max_pixel = max_score = 0.0
    for name in sorted(expected):
        a, b = reference[name], export[name]
        if (a["miss"], a["extra"]) != (b["miss"], b["extra"]):
            raise ValueError(f"Detection counts differ on {name}")
        for p, q in zip(a["boxes"], b["boxes"], strict=True):
            count += 1
            for key in ("x1", "y1", "x2", "y2"):
                max_pixel = max(max_pixel, abs(p[key] - q[key]))
            max_score = max(max_score, abs(p["score"] - q["score"]))
    if count == 0 or max_pixel > 0.01 or max_score > 0.0001:
        raise ValueError(f"Check export: {count} boxes, {max_pixel} px, {max_score} score")
    return dict(frames=len(expected), boxes=count, max_pixel=max_pixel, max_score=max_score)


if __name__ == "__main__":
    report = json.dumps(compare(), indent=2)
    Path("experiments/export_check.json").write_text(report + "\n")
    print(report)
