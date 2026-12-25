"""MODD2 raw left frames. Convert MATLAB [x,y,width,height] into YOLO labels."""

from pathlib import Path
import json
import random
from io import BytesIO
from zipfile import ZipFile
import cv2
import numpy as np
from scipy.io import loadmat
from detector import draw
from audit import audit
from fetch import ROOT, sample


def split(groups):
    # All sequences sharing a recording prefix stay on the same side of B.
    b = {k: [] for k in ("train", "val", "test")}
    for seq, frames in sorted(groups.items()):
        recording = seq.split("-")[0]
        part = (
            "val"
            if recording == "kope71"
            else "test"
            if recording in ("kope75", "kope82")
            else "train"
        )
        b[part].extend(frames)
    frames = sum(b.values(), [])
    random.Random(42).shuffle(frames)
    cut = len(b["train"])
    end = cut + len(b["val"])
    a = dict(train=frames[:cut], val=frames[cut:end], test=frames[end:])
    return {"A": a, "B": b}


def yolo_labels(obstacles, w, h):
    lines = []
    for x, y, bw, bh in np.asarray(obstacles, dtype=float).reshape(-1, 4):
        if not np.isfinite([x, y, bw, bh]).all():
            raise ValueError("Non-finite box")
        # MATLAB uses one-based image coordinates.
        x1, x2 = np.clip([x - 1, x - 1 + bw], 0, w)
        y1, y2 = np.clip([y - 1, y - 1 + bh], 0, h)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid rectangle {x, y, bw, bh}")
        lines.append(
            f"0 {(x1 + x2) / (2 * w)} {(y1 + y2) / (2 * h)} {(x2 - x1) / w} {(y2 - y1) / h}\n"
        )
    return "".join(lines)


def prepare():
    for d in ("data/images", "data/labels", "data/check", "splits"):
        Path(d).mkdir(parents=True, exist_ok=True)
    groups = {}
    with ZipFile(ROOT / "labels.zip") as labels:
        for seq, frame, mat, filename in sample(labels):
            name = seq + "_" + frame + ".jpg"
            groups.setdefault(seq, []).append(name)
            image = (ROOT / filename).read_bytes()
            h, w = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR).shape[
                :2
            ]
            gt = loadmat(BytesIO(labels.read(mat)), simplify_cells=True)["annotations"]
            Path("data/images", name).write_bytes(image)
            Path("data/labels", name[:-4] + ".txt").write_text(
                yolo_labels(gt["obstacles"], w, h)
            )
    parts = split(groups)
    Path("splits/source.json").write_text(
        json.dumps(
            dict(
                dataset="MODD2 RAW left",
                frames_per_sequence=40,
                sequences={s: s for s in groups},
            ),
            indent=2,
        )
    )
    for tag, sets in parts.items():
        yaml = ["path: " + Path("data").resolve().as_posix(), "names: [obstacle]"]
        for key, names in sets.items():
            stem = f"{tag}_{key}.txt"
            Path("splits", stem).write_text("\n".join(names) + "\n")
            Path("data", stem).write_text(
                "".join("./images/" + x + "\n" for x in names)
            )
            yaml.append(f"{key}: {stem}")
        Path("data", tag + ".yaml").write_text("\n".join(yaml) + "\n")
    report = audit()
    Path("splits/audit.json").write_text(json.dumps(report, indent=2))
    for part, r in report.items():
        if part != "split_id":
            print(part, r["frames"], r["boxes"], r["empty"])
    for name in random.Random(5).sample(parts["B"]["train"], 20):
        img = cv2.imread("data/images/" + name)
        cv2.imwrite("data/check/" + name, draw(img, truth(name)))


def truth(name):
    h, w = cv2.imread("data/images/" + name).shape[:2]
    boxes = []
    for line in Path("data/labels/" + name[:-4] + ".txt").read_text().splitlines():
        _, x, y, u, v = map(float, line.split())
        boxes.append(
            dict(
                x1=(x - u / 2) * w,
                y1=(y - v / 2) * h,
                x2=(x + u / 2) * w,
                y2=(y + v / 2) * h,
                score=1.0,
            )
        )
    return boxes


if __name__ == "__main__":
    prepare()
