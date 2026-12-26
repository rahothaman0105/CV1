import hashlib
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, Query
from fastapi.responses import FileResponse
from detector import Detector, draw, SIZE
from weights import assemble

app = FastAPI()
path = assemble()
detector = Detector(path)
# Validate the actual output shape and warm up before advertising readiness.
detector(np.zeros((480, 640, 3), np.uint8))
version = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
folder = Path(tempfile.mkdtemp())
lock = threading.Lock()
confidence = Query(0.15, ge=0.001, le=1)


@app.get("/health")
def health():
    return dict(
        model=f"YOLOv8n MODD2 Split B ({SIZE}px)",
        version=version,
        ready=True,
    )


def read(file):
    data = file.file.read(64 * 1024**2 + 1)
    if len(data) > 64 * 1024**2:
        raise HTTPException(413, "Maximum upload is 64 MiB")
    if not data:
        raise HTTPException(400, "Empty upload")
    return data


def save(suffix):
    for p in folder.glob("*"):
        if p.exists() and time.time() - p.stat().st_mtime > 900:
            p.unlink(missing_ok=True)
    return folder / (uuid4().hex + suffix)


@app.get("/results/{name}")
def result(name: str):
    p = folder / name
    if p.parent != folder or not p.is_file():
        raise HTTPException(404, "Result missing or expired")
    return FileResponse(p)


@app.post("/detect")
def detect(file: UploadFile, conf: float = confidence, annotate: bool = False):
    data = read(file)
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None:
        raise HTTPException(400, "Cannot decode image. Try JPEG or PNG.")
    with lock:
        boxes = detector(image, conf)
        if not annotate:
            return boxes
        dest = save(".jpg")
        if not cv2.imwrite(str(dest), draw(image, boxes)):
            raise HTTPException(500, "Unable to save the annotated image")
        return dict(boxes=boxes, annotated="/results/" + dest.name)


def check_clip(src):
    # Containers can report missing or inaccurate counts. Scan before inference
    # so long clips fail quickly, even when the header looks valid.
    cap = cv2.VideoCapture(str(src), cv2.CAP_FFMPEG)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 0 < fps <= 120:
            raise HTTPException(400, "Use a readable constant-rate clip up to 120 fps.")
        count = 0
        while cap.grab():
            count += 1
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)
            if count == 1:
                start = timestamp
            elapsed = (timestamp - start) / 1000 + 1 / fps
            if max(count / fps, elapsed) > 20.001:
                raise HTTPException(400, "Clip exceeds 20 seconds")
        if count < 2:
            raise HTTPException(400, "Video needs at least two readable frames.")
        return fps, count
    finally:
        cap.release()


@app.post("/detect/video")
def video(file: UploadFile, conf: float = confidence):
    with lock, tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "input.mp4"
        src.write_bytes(read(file))
        fps, count = check_clip(src)
        cap = cv2.VideoCapture(str(src), cv2.CAP_FFMPEG)
        frames = []
        # Pipe frames to H.264 to avoid a second, potentially huge, temporary AVI.
        out = save(".mp4")
        proc = None
        try:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                if len(frames) >= count:
                    raise HTTPException(400, "Inconsistent video decoding")
                if proc is None:
                    h, w = image.shape[:2]
                    proc = subprocess.Popen(
                        [
                            "ffmpeg",
                            "-loglevel",
                            "error",
                            "-f",
                            "rawvideo",
                            "-pix_fmt",
                            "bgr24",
                            "-s",
                            f"{w}x{h}",
                            "-r",
                            str(fps),
                            "-i",
                            "pipe:0",
                            "-an",
                            "-vf",
                            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                            "-c:v",
                            "libx264",
                            "-threads",
                            "2",
                            "-preset",
                            "veryfast",
                            "-pix_fmt",
                            "yuv420p",
                            "-movflags",
                            "+faststart",
                            str(out),
                        ],
                        stdin=subprocess.PIPE,
                    )
                boxes = detector(image, conf)
                frames.append(dict(frame=len(frames), boxes=boxes))
                proc.stdin.write(draw(image, boxes).tobytes())
            if proc is None or len(frames) != count:
                raise HTTPException(400, "Incomplete or corrupt video")
            proc.stdin.close()
            if proc.wait(timeout=60):
                raise HTTPException(500, "MP4 encoding failed")
            return dict(frames=frames, fps=fps, annotated="/results/" + out.name)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise HTTPException(500, "Check FFmpeg and available storage") from exc
        finally:
            cap.release()
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            if proc is None or proc.returncode:
                out.unlink(missing_ok=True)
