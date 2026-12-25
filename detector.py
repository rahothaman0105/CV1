"""Shared YOLOv8 preprocessing, inference and class-specific suppression."""

import cv2
import numpy as np
import onnxruntime as ort

cv2.setNumThreads(1)
SIZE = 768


def preprocess(image):
    h, w = image.shape[:2]
    scale = min(SIZE / h, SIZE / w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[y : y + nh, x : x + nw] = cv2.resize(image, (nw, nh))
    tensor = (
        np.ascontiguousarray(
            canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
        )
        / 255
    )
    return tensor, (x, y, nw / w, nh / h)


def postprocess(output, transform, shape, threshold, boat=False):
    rows = output[0].T
    if rows.shape[1] != (84 if boat else 5):
        raise ValueError(f"Unexpected detection head {output.shape}")
    scores = rows[:, 12 if boat else 4]  # COCO boat index 8
    keep = scores >= threshold
    if boat:
        keep &= rows[:, 4:].argmax(1) == 8
    xywh = rows[keep, :4].copy()
    if not len(xywh):
        return []
    xywh[:, :2] -= xywh[:, 2:] / 2
    scores = scores[keep]
    indices = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.0, 0.5)
    x, y, sx, sy = transform
    h, w = shape[:2]
    result = []
    for i in np.asarray(indices).flatten()[:300]:
        a, b, c, d = xywh[i].tolist()
        x1, x2 = np.clip([(a - x) / sx, (a + c - x) / sx], 0, w).tolist()
        y1, y2 = np.clip([(b - y) / sy, (b + d - y) / sy], 0, h).tolist()
        if x2 > x1 and y2 > y1:
            result.append(dict(x1=x1, y1=y1, x2=x2, y2=y2, score=float(scores[i])))
    return result


class Detector:
    def __init__(self, path, boat=False):
        self.boat = boat
        if str(path).endswith(".onnx"):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            session = ort.InferenceSession(
                str(path), opts, providers=["CPUExecutionProvider"]
            )
            name = session.get_inputs()[0].name
            self.run = lambda x: session.run(None, {name: x})[0]
        else:
            import torch
            from ultralytics import YOLO

            torch.set_num_threads(1)
            model = YOLO(str(path)).model.cpu().float().eval()
            model.fuse()

            @torch.inference_mode()
            def infer(x):
                return model(torch.from_numpy(x))[0].numpy()

            self.run = infer

    def __call__(self, image, threshold=0.15):
        x, transform = preprocess(image)
        return postprocess(self.run(x), transform, image.shape, threshold, self.boat)


def draw(image, boxes, color=(0, 190, 255)):
    h, w = image.shape[:2]
    scale = max(0.5, min(2.5, w / 1120))
    thickness = max(1, round(scale * 2))
    for box in boxes:
        x, y, u, v = [round(box[k]) for k in ("x1", "y1", "x2", "y2")]
        cv2.rectangle(image, (x, y), (u, v), color, thickness + 1)
        label = f"{box['score']:.2f}"
        (width, height), base = cv2.getTextSize(label, 0, scale, thickness)
        pad = thickness + 2
        left = max(0, min(x, w - width - 2 * pad))
        top = y - height - base - 2 * pad
        if top < 0:
            top = max(0, min(y, h - height - base - 2 * pad))
        cv2.rectangle(
            image,
            (left, top),
            (left + width + 2 * pad, top + height + base + 2 * pad),
            color,
            -1,
        )
        cv2.putText(
            image,
            label,
            (left + pad, top + height + pad),
            0,
            scale,
            (18, 26, 38),
            thickness,
            cv2.LINE_AA,
        )
    return image
