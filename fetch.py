"""Fetch MODD2 RAW annotations and just the selected left frames. Never publish frames."""

import shutil
import urllib.request
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

ROOT = Path("data/modd2")
BASE = "https://box.vicos.si/borja/modd2_dataset/"


def fetch(name, target, base=BASE):
    if target.exists():
        return
    tmp = target.with_suffix(".part")
    with (
        urllib.request.urlopen(base + name, timeout=180) as src,
        tmp.open("wb") as dest,
    ):
        shutil.copyfileobj(src, dest)
    tmp.replace(target)


def sample(archive):
    sequences = defaultdict(list)
    for name in archive.namelist():
        if name.endswith("L.mat"):
            sequences[name.split("/")[1]].append(name)
    for seq in sorted(sequences):
        frames = sorted(sequences[seq])
        for i in range(40):
            label = frames[int((i + 0.5) * len(frames) / 40)]
            frame = Path(label).stem
            yield seq, frame, label, f"video_data/{seq}/frames/{frame}.jpg"


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    fetch("MODD2_annotations_v2.zip", ROOT / "labels.zip")
    fetch("MODD2_video_data.zip", ROOT / "video.zip")
    with ZipFile(ROOT / "labels.zip") as labels, ZipFile(ROOT / "video.zip") as images:
        for _, _, _, path in sample(labels):
            images.extract(path, ROOT)
