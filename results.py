"""Build the four required rows only for a consistent set of measured test runs."""

import json
import hashlib
from pathlib import Path
from math import ceil
from detector import SIZE


def table():
    split = json.loads(Path("splits/audit.json").read_text())
    rows = {
        k: json.loads(Path(f"experiments/{k}_test.json").read_text())
        for k in ["COCO", "A", "B", "ONNX"]
    }
    for k, row in rows.items():
        tag = "A" if k == "A" else "B"
        expected = split[tag + "_test"]
        if (
            row["model"],
            row["subset"],
            row["split"],
            row["split_id"],
            row["frames"],
            row["objects"],
        ) != (k, "test", tag, split["split_id"], expected["frames"], expected["boxes"]):
            raise ValueError(f"Inconsistent test data for {k}")
    if any(row["input_size"] != SIZE for row in rows.values()):
        raise ValueError("Evaluation size differs from the service")
    if len({(r["host"], r["cpu"], r["threshold"]) for r in rows.values()}) != 1:
        raise ValueError(
            "Repeat all measurements on the same computer with one frozen threshold"
        )
    if (
        hashlib.sha256(Path("model/obstacle.onnx").read_bytes()).hexdigest()
        != rows["ONNX"]["model_sha256"]
    ):
        raise ValueError("Export changed since evaluation")
    t = rows["ONNX"]["mean_ms"]
    b = rows["B"]["map50"]
    print(f"Split B mAP50 {b:.4f} on {rows['B']['cpu']} ({rows['B']['host']})")
    print("| Model | Split | mAP50 | ms per frame (CPU) |")
    print("|---|---|---:|---:|")
    labels = [
        "COCO baseline, no training",
        "Your model",
        "Your model",
        "Your model, ONNX",
    ]
    splits = ["B", "A (random frames)", "B (whole sequences)", "B (whole sequences)"]
    for label, part, r in zip(labels, splits, rows.values()):
        print(f"| {label} | {part} | {r['map50']:.4f} | {r['mean_ms']:.2f} |")
    print(f"\nA minus B {(rows['A']['map50'] - b) * 100:+.2f} percentage points")
    print(f"ONNX minus B {(rows['ONNX']['map50'] - b) * 100:+.2f} percentage points")
    print(
        f"Estimated cores at 70% utilization, single threaded: ceil(200 × {t:.3f} / 700) = {ceil(200 * t / 700)}"
    )
    print(
        f"Estimated sequential four-tile latency before merging: 4 × {t:.3f} = {4 * t:.2f} ms"
    )


if __name__ == "__main__":
    try:
        table()
    except FileNotFoundError as error:
        raise SystemExit(f"Measurements incomplete. Missing {error.filename}")
