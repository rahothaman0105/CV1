"""Join the committed ONNX pieces and verify them before inference."""

from pathlib import Path
import hashlib

ROOT = Path("model")
FILE = ROOT / "obstacle.onnx"
PARTS = ROOT / "parts"


def assemble():
    expected = (ROOT / "sha256.txt").read_text().strip()
    if FILE.exists() and hashlib.sha256(FILE.read_bytes()).hexdigest() == expected:
        return FILE
    content = b"".join(p.read_bytes() for p in sorted(PARTS.glob("part*")))
    if hashlib.sha256(content).hexdigest() != expected:
        raise RuntimeError("Missing or damaged model parts. Check the clone.")
    FILE.write_bytes(content)
    return FILE


def pack():
    content = FILE.read_bytes()
    PARTS.mkdir(exist_ok=True)
    for old in PARTS.glob("part*"):
        old.unlink()
    size = 1_200_000
    for i, offset in enumerate(range(0, len(content), size)):
        (PARTS / f"part{i:02d}").write_bytes(content[offset : offset + size])
    (ROOT / "sha256.txt").write_text(hashlib.sha256(content).hexdigest() + "\n")


if __name__ == "__main__":
    print(assemble())
