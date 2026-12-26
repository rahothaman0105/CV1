from pathlib import Path
import cv2
from fastapi.testclient import TestClient
from api import app, detector

client = TestClient(app)


def test_image():
    f = Path("examples/distant.jpg")
    assert client.get("/health").json()["ready"]
    expected = detector(cv2.imread(str(f)))
    assert expected
    assert client.post("/detect", files={"file": f.read_bytes()}).json() == expected
    result = client.post("/detect?annotate=true", files={"file": f.read_bytes()}).json()
    assert result["boxes"] == expected
    assert client.get(result["annotated"]).content.startswith(b"\xff\xd8")


def test_video():
    result = client.post(
        "/detect/video", files={"file": Path("examples/clip.mp4").read_bytes()}
    ).json()
    assert len(result["frames"]) == 12
    assert client.get(result["annotated"]).content[4:8] == b"ftyp"


def test_bad_input():
    for route in ["/detect", "/detect/video"]:
        assert client.post(route, files={"file": b"junk"}).status_code == 400
    assert client.post("/detect?conf=2", files={"file": b"x"}).status_code == 422


def test_long_clip(tmp_path):
    path = tmp_path / "long.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 1, (64, 64))
    for _ in range(21):
        writer.write(
            cv2.resize(
                cv2.imread("examples/boat.jpg", cv2.IMREAD_REDUCED_COLOR_8), (64, 64)
            )
        )
    writer.release()
    assert (
        "20 seconds"
        in client.post("/detect/video", files={"file": path.read_bytes()}).text
    )


def test_png_and_threshold():
    image = cv2.imread("examples/boat.jpg")
    data = cv2.imencode(".png", image)[1].tobytes()
    for threshold in (0.05, 0.99):
        result = client.post(f"/detect?conf={threshold}", files={"file": data})
        assert result.json() == detector(image, threshold)
    assert client.get("/results/missing.jpg").status_code == 404


def test_twenty_seconds(tmp_path):
    file = tmp_path / "limit.avi"
    writer = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"MJPG"), 1, (64, 64))
    frame = cv2.resize(cv2.imread("examples/boat.jpg"), (64, 64))
    for _ in range(20):
        writer.write(frame)
    writer.release()
    result = client.post("/detect/video", files={"file": file.read_bytes()}).json()
    assert [x["frame"] for x in result["frames"]] == list(range(20))
    out = tmp_path / "out.mp4"
    out.write_bytes(client.get(result["annotated"]).content)
    cap = cv2.VideoCapture(str(out))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 20
    assert cap.get(cv2.CAP_PROP_FPS) == 1
    cap.release()


def test_streamed_webm_without_a_frame_count():
    import subprocess

    # Writing to a pipe leaves the WebM duration and frame count unspecified.
    clip = subprocess.check_output([
        "ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
        "color=size=160x120:rate=4:duration=1", "-c:v", "libvpx",
        "-f", "webm", "pipe:1",
    ])
    response = client.post("/detect/video", files={"file": ("stream.webm", clip)})
    assert response.status_code == 200, response.text
    assert len(response.json()["frames"]) == 4


def test_long_clip_without_a_frame_count():
    import subprocess

    clip = subprocess.check_output([
        "ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
        "color=size=160x120:rate=1:duration=21", "-c:v", "libvpx",
        "-f", "webm", "pipe:1",
    ])
    response = client.post("/detect/video", files={"file": ("long.webm", clip)})
    assert response.status_code == 400
    assert "20 seconds" in response.json()["detail"]
