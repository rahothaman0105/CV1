"""Validate both public manifests and the actual YOLO file lists before training."""

import hashlib
import json
from pathlib import Path
from collections import Counter
from itertools import combinations


def audit():
    root = Path("splits")
    source = json.loads((root / "source.json").read_text())
    sequences = source["sequences"]
    if len(set(sequences.values())) != 28:
        raise ValueError("Expected 28 distinct source folders")
    report = {}
    digest = hashlib.sha256()
    digest.update((root / "source.json").read_bytes())
    for split in "BA":
        partitions = {}
        for part in ("train", "val", "test"):
            stem = f"{split}_{part}.txt"
            names = (root / stem).read_text().splitlines()
            actual = Path("data", stem).read_text().splitlines()
            if actual != ["./images/" + n for n in names]:
                raise ValueError(f"{stem} differs from the YOLO list")
            if not names or len(set(names)) != len(names):
                raise ValueError(f"Empty or duplicated files in {stem}")
            partitions[part] = set(names)
            digest.update(stem.encode())
            digest.update("\n".join(names).encode())
        for a, b in combinations(partitions, 2):
            if partitions[a] & partitions[b]:
                raise ValueError(f"{split}: frame overlap {a}/{b}")
            if split == "B" and {x.split("-")[0] for x in partitions[a]} & {
                x.split("-")[0] for x in partitions[b]
            }:
                raise ValueError(f"B: recording overlap {a}/{b}")
        if split == "B":
            reference = partitions
        elif set.union(*partitions.values()) != set.union(*reference.values()) or any(
            len(partitions[k]) != len(reference[k]) for k in partitions
        ):
            raise ValueError("A and B must use the same frame pool and matched counts")
        for part, names in partitions.items():
            nboxes = empty = 0
            groups = Counter()
            for name in sorted(names):
                seq = name.split("_")[0]
                groups[sequences[seq]] += 1
                label = (
                    Path("data/labels", Path(name).stem + ".txt")
                    .read_text()
                    .splitlines()
                )
                if not Path("data/images", name).is_file():
                    raise ValueError(f"Missing {name}")
                empty += not label
                nboxes += len(label)
                if split == "B":
                    digest.update((name + "\n" + "\n".join(label)).encode())
            if not nboxes:
                raise ValueError("No positive boxes in " + part)
            report[f"{split}_{part}"] = dict(
                frames=len(names),
                boxes=nboxes,
                empty=empty,
                source_frame_counts=dict(groups),
            )
    report["split_id"] = digest.hexdigest()
    return report


def verify():
    current = audit()
    if current != json.loads(Path("splits/audit.json").read_text()):
        raise ValueError("Splits or labels changed. Recheck data before running.")
    return current["split_id"]


if __name__ == "__main__":
    print(verify())
