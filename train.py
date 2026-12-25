"""Run the Colab fine-tune for one audited partition. Each fit starts from COCO."""

import argparse
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO, settings

from audit import verify

# Ultralytics 8.3.100 calls the former name during validation.
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid


settings.update(
    {
        k: False
        for k in (
            "wandb",
            "mlflow",
            "comet",
            "clearml",
            "hub",
            "neptune",
            "dvc",
            "raytune",
            "tensorboard",
        )
        if k in settings
    }
)


def fit(tag):
    split_id = verify()
    assert tag in ("B", "A")
    checkpoint = Path("yolov8n.pt")
    if not checkpoint.exists():
        from fetch import fetch

        fetch(
            "yolov8n.pt",
            checkpoint,
            "https://github.com/ultralytics/assets/releases/download/v8.3.0/",
        )
    assert (
        hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        == "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
    )
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime first.")
    out = Path("experiments") / tag
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    model = YOLO(str(checkpoint))

    def budget(trainer):
        if time.monotonic() - start > 90 * 60:
            trainer.stop = True

    model.add_callback("on_train_batch_end", budget)
    model.train(
        data=str(Path("data", tag + ".yaml").resolve()),
        project=str(Path("runs").resolve()),
        name=tag,
        exist_ok=False,
        epochs=20,
        patience=5,
        imgsz=768,
        batch=8,
        device=0,
        workers=2,
        seed=42,
        deterministic=True,
        freeze=10,
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,
        warmup_epochs=1,
        amp=True,
        cache=False,
        hsv_h=0.01,
        hsv_s=0.25,
        hsv_v=0.25,
        fliplr=0.5,
        flipud=0.0,
        scale=0.15,
        translate=0.04,
        degrees=2.0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        plots=False,
        save=True,
        save_period=-1,
        verbose=False,
        val=True,
    )
    run = Path(model.trainer.save_dir)
    target = Path("runs", tag, "weights", "final.pt")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run / "weights" / "best.pt", target)
    (out / "split_id.txt").write_text(split_id)
    for src in (run / "results.csv", run / "args.yaml"):
        shutil.copy2(src, out / src.name)
    meta = {
        "device": torch.cuda.get_device_name(0),
        "seconds": round(time.monotonic() - start, 2),
        "torch": str(torch.__version__),
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    print(tag, meta)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=["A", "B"])
    fit(p.parse_args().tag)
