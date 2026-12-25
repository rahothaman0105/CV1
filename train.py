"""Fine-tune YOLOv8n's box and class predictors with the rest frozen."""

from pathlib import Path
from time import perf_counter
import csv
import random
import shutil
import sys
import cv2
import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.utils.loss import v8DetectionLoss
from detector import SIZE, preprocess, postprocess
from evaluate import match, ap50
from prepare import truth
from audit import verify
from weights import pack

BATCH = 8
EPOCHS = 20


def initialize():
    model = YOLO("yolov8n.pt").model.cpu().float().eval()
    model.requires_grad_(False)
    head = model.model[-1]
    # Keep the pretrained COCO boat channel as the initial obstacle classifier.
    assert model.names[8] == "boat"
    for branch in head.cv3:
        old = branch[-1]
        new = nn.Conv2d(old.in_channels, 1, 1)
        with torch.no_grad():
            new.weight.copy_(old.weight[8:9])
            new.bias.copy_(old.bias[8:9])
        branch[-1] = new
    for branch in head.cv2:
        branch[-1].requires_grad_(True)
    head.nc = 1
    head.no = 4 * head.reg_max + 1
    model.names = {0: "obstacle"}
    model.nc = model.yaml["nc"] = 1
    model.args = get_cfg()
    return model


@torch.no_grad()
def cache_features(model, names):
    # Frozen layers give the same features on every epoch. Compute them once.
    head = model.model[-1]
    saved = {}

    def capture(layer, inputs):
        saved[layer] = inputs[0]

    layers = [branch[-1] for branch in [*head.cv2, *head.cv3]]
    hooks = [layer.register_forward_pre_hook(capture) for layer in layers]
    cache = {}
    for name in names:
        image = cv2.imread("data/images/" + name)
        x, geometry = preprocess(image)
        model(torch.from_numpy(x))
        cache[name] = (
            [saved[layer] for layer in layers],
            geometry,
            image.shape,
            truth(name),
        )
    for hook in hooks:
        hook.remove()
    return cache


def predict(head, batch):
    inputs = [torch.cat(items) for items in zip(*(entry[0] for entry in batch))]
    return [
        torch.cat([head.cv2[i][-1](inputs[i]), head.cv3[i][-1](inputs[i + 3])], dim=1)
        for i in range(3)
    ]


def targets(batch):
    rows = []
    for idx, (_, geometry, _, boxes) in enumerate(batch):
        left, top, sx, sy = geometry
        for box in boxes:
            a, b, c, d = [box[k] for k in ("x1", "y1", "x2", "y2")]
            rows.append(
                [
                    idx,
                    0,
                    (left + sx * (a + c) / 2) / SIZE,
                    (top + sy * (b + d) / 2) / SIZE,
                    sx * (c - a) / SIZE,
                    sy * (d - b) / SIZE,
                ]
            )
    t = torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)
    return dict(batch_idx=t[:, 0], cls=t[:, 1], bboxes=t[:, 2:])


@torch.no_grad()
def validate(head, validation):
    ranked = []
    total = 0
    for entry in validation:
        _, geometry, shape, gt = entry
        raw = head._inference(predict(head, [entry])).numpy()
        preds = postprocess(raw, geometry, shape, 0.001)
        ranked.extend(match(preds, gt)[0])
        total += len(gt)
    return ap50(ranked, total)


def train(tag):
    start = perf_counter()
    split_id = verify()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rng = random.Random(42)
    logs = Path("experiments", tag)
    weights = Path("runs", tag, "weights")
    weights.mkdir(exist_ok=True, parents=True)
    logs.mkdir(exist_ok=True, parents=True)
    model = initialize()
    head = model.model[-1]
    criterion = v8DetectionLoss(model)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.003, weight_decay=0.001
    )
    names = Path(f"splits/{tag}_train.txt").read_text().splitlines()
    val = Path(f"splits/{tag}_val.txt").read_text().splitlines()
    print("Caching frozen features for", tag, flush=True)
    cache = cache_features(model, names + val)
    best = -1
    checkpoint = weights / "best.pt"
    with (logs / "results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_loss", "validation_ap50", "elapsed_s"])
        for epoch in range(1, EPOCHS + 1):
            rng.shuffle(names)
            losses = []
            for i in range(0, len(names), BATCH):
                batch = [cache[n] for n in names[i : i + BATCH]]
                optimizer.zero_grad()
                parts, _ = criterion(predict(head, batch), targets(batch))
                loss = parts.sum() / len(batch)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            score = validate(head, [cache[n] for n in val])
            row = [
                epoch,
                sum(losses) / len(losses),
                score,
                round(perf_counter() - start, 2),
            ]
            print(tag, row, flush=True)
            writer.writerow(row)
            stream.flush()
            if score > best:
                best = score
                torch.save(
                    dict(model=model, train_args=vars(model.args), epoch=epoch),
                    checkpoint,
                )
    (logs / "split_id.txt").write_text(split_id)
    if tag == "B":
        exported = YOLO(str(checkpoint)).export(
            format="onnx",
            device="cpu",
            imgsz=SIZE,
            opset=17,
            simplify=False,
            dynamic=False,
        )
        shutil.copy(exported, "model/obstacle.onnx")
        pack()


if __name__ == "__main__":
    if sys.argv[1:] not in (["A"], ["B"]):
        raise SystemExit("python train.py B or python train.py A")
    train(sys.argv[1])
