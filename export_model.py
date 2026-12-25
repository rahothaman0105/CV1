"""Export the best Split B checkpoint. The service uses a single CPU-ready graph."""

from pathlib import Path

import onnx
from ultralytics import YOLO

from audit import verify
from detector import SIZE
from weights import FILE, pack


def export():
    if Path("experiments/B/split_id.txt").read_text() != verify():
        raise ValueError("Split B checkpoint and dataset must match")
    model = YOLO("runs/B/weights/final.pt")
    assert len(model.names) == 1
    saved = model.export(
        format="onnx",
        opset=18,
        imgsz=SIZE,
        device="cpu",
        batch=1,
        simplify=False,
        dynamic=False,
        half=False,
    )
    graph = onnx.load(saved, load_external_data=True)
    onnx.external_data_helper.convert_model_from_external_data(graph)
    onnx.checker.check_model(graph)
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_bytes(graph.SerializeToString())
    pack()


if __name__ == "__main__":
    export()
