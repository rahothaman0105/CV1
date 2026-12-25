# Reproducing the experiment

## Data

The authors' [MODD2 download page](https://data.vicos.si/borja/viamaro/index.html) provides distinct RAW and rectified files. Use RAW left camera data and the matching v2 RAW annotation ZIP. The original MODD link was unavailable. MODD2 was explicitly allowed in the revised CV-1 brief.

On Python 3.12 in a separate environment, from the repository root, use the following commands. Allow about 6.1 GB for the raw ZIP and additional space for dependencies, samples and checkpoints.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r training.txt
python fetch.py
python prepare.py
python audit.py
```

On Windows cmd use `.venv\Scripts\activate`. For a manual download place MODD2_video_data.zip at data/modd2/video.zip and MODD2_annotations_v2.zip at data/modd2/labels.zip. The original run used ZIP byte ranges to retrieve selected members. fetch.py uses the simpler full archive download and extracts the same filenames.

For each sequence, sort the annotated frame names and take the middle frame of each of eight equal index ranges. Pair by sequence and frame ID. A missing annotation is never assumed to be empty. The RAW archive index contained 11,738 left images but only 11,703 matched annotation files. All 224 samples have labels, including 49 explicitly empty frames. Coordinates are interpreted as one-based MATLAB x, y, width and height, clipped and converted to normalized YOLO boxes.

Inspect the 20 seeded overlays in data/check before training. On review, several targets near the horizon were much smaller than the text marking them. Some tilted frames also showed large brightness changes. Automatic checks verify split membership, frame counts, recording separation and label identity.

| Partition | B recording groups | B sequences | Frames in either split | B objects | A objects |
|---|---|---:|---:|---:|---:|
| Train | kope67, kope81 | 17 | 136 | 283 | 238 |
| Validation | kope71 | 5 | 40 | 47 | 59 |
| Test | kope75, kope82 | 6 | 48 | 40 | 73 |

A shuffles the same frame pool with seed 42 and matches B's partition sizes. B keeps sequence prefixes together, which also guards against nearby clips of the same recording. This does not prove geographical independence.

## Training and measurement

```sh
python evaluate.py COCO --subset val --conf 0.15
python train.py B
python train.py A
python select_threshold.py
python evaluate.py B ONNX COCO A --subset test --conf 0.15
python check_export.py
python results.py
python -m pytest -q
```

Retraining writes new checkpoints, logs and exported model parts. Use a separate clone to preserve the measured release. YOLOv8n weights are fetched on first use. The untrained baseline keeps only predictions whose top COCO class is boat. Its vocabulary lacks dedicated buoy and floating debris categories.

Both training runs independently start from COCO. The original boat classifier channel initializes one obstacle output. Only the final box and classification convolutions at three scales learn, 12,723 parameters in all. Frozen features are computed once and cached in RAM per run. This allows short CPU runs without repeated backbone work. It also excludes fresh augmentation each epoch. The detector remains in evaluation mode for fixed batch-normalization statistics while PyTorch computes gradients for the six trainable layers.

Both runs use the same 768-pixel letterbox, seed 42, batch 8, Ultralytics detection loss and AdamW (learning rate 0.003, weight decay 0.001). Two epochs were fixed in advance from the original 512 B validation peak. The [A log](experiments/A/results.csv) peaks at epoch two. The [B log](experiments/B/results.csv) peaks at epoch one (64.21%) then drops to 61.77%. Both use the second epoch to reproduce the fixed comparison. The original validation cutoff of 0.15 stays fixed. The [new sweep](experiments/threshold.json) is diagnostic only.

The [resolution study](experiments/resolution.csv) rotated kope67, kope71 and kope81 as held-out groups. Each fit used the other two groups, excluding the B test groups throughout. AP50 is averaged equally across groups. Of 215 targets with short sides below eight pixels at 512, hits at 0.15 rose from 11 to 47, while total false positives across all sizes rose from 86 to 130. On 40 validation frames after three warmups, 512 averaged 120.9 ms and 768 averaged 255.9 ms. The test table was measured separately.

B exports static FP32 ONNX, opset 17. A repeat export reproduced the original 768 preview graph and weights byte for byte. The packaged file preserves the tested preview version a6a8a7052f53. Retraining can change metadata and hashes. Run check_export.py after evaluating to compare the saved PyTorch and ONNX boxes.

AP50 uses one-to-one greedy matching at IoU ≥ 0.50, score floor 0.001, NMS IoU 0.50 and interpolated precision at 101 recall levels. Operating-point errors are counted separately at 0.15. CPU mean times include resize, normalization, inference, box decoding and NMS after five warmups. They exclude image loading, HTTP, drawing and encoding. Shared-host timings vary. The benchmark used original 1278 × 958 images.

The API and evaluation import the same detector. Nginx proxies requests to FastAPI, which uses ONNX Runtime and encodes video incrementally through FFmpeg. The model was split to fit the upload interface. weights.py joins the parts and verifies SHA-256 automatically during Docker build or local API startup. No training packages are installed in the serving image.

## Verification and attribution

The 768 preview ran on a Windows 11 i7 laptop with 16 GB RAM using Docker Desktop. The two example images showed one box each, and the 12-frame video showed an annotated result. The final checkout still needs an end-to-end Compose run on an 8 GB machine. Run `python check_ui.py` with Playwright and Chromium against the running gateway to exercise the browser, downloads, slider, bad files and API agreement.

- [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics), version 8.3.100 and COCO checkpoint, AGPL-3.0. See LICENSE.
- [MODD2 dataset and evaluation project](https://github.com/bborja/modd), Bovcon and colleagues. The repository contains sequence identifiers and metrics only, without dataset images.
- CC0 examples from Wikimedia Commons — [A sail boat](https://commons.wikimedia.org/wiki/File:A_sail_boat.JPG) and [Sailboat in the ocean](https://commons.wikimedia.org/wiki/File:Sailboat_in_the_ocean.jpg). The 12-frame clip repeats the first photograph.
- OpenAI Codex helped implement and run the pipeline, inspect overlays and failures, test the product and draft these notes.
