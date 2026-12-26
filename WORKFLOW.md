# Reproducing Harbour

## From frame to request

The web page sends one image or clip to the Nginx gateway. FastAPI decodes each frame. The API and evaluator both call `Detector` in [detector.py](detector.py). It preserves aspect ratio, pads to 768 × 768, converts BGR to RGB and scales by 255. After the network runs, non-maximum suppression at IoU 0.50 removes overlapping boxes, then the code reverses the padding and scaling. The service uses ONNX Runtime with one inference thread. FFmpeg streams annotated video to disk without keeping the whole decoded video in RAM.

Some playable videos have no reliable frame count in the header. Before running the model, `check_clip` scans frames and checks both timestamps and frame count divided by fps against the 20-second limit. This adds one decoding pass but avoids running the detector on an overlong clip. The second pass runs inference once per frame. Use constant-rate clips because the annotated output uses a single frame rate.

## Data and splits

The revised brief allows [MODD2](https://data.vicos.si/borja/viamaro/index.html) from Bovcon and colleagues. Use the RAW left camera and the matching RAW v2 annotations. Sort labelled frame IDs and sample the middle of each of 40 equal index intervals per sequence. There are 28 sequences, including shorter clips from common recording groups. Pair images and annotations by sequence and frame, with no assumption that a missing annotation means empty water. The MATLAB rectangles use one-based x, y, width and height. Clip them to image bounds and normalize to YOLO centres and sizes.

| Partition | Split B recording prefixes | B sequences | Frames per split | B boxes | A boxes |
|---|---|---:|---:|---:|---:|
| Train | kope67, kope81 | 17 | 680 | 1,407 | 1,118 |
| Validation | kope71 | 5 | 200 | 238 | 321 |
| Test | kope75, kope82 | 6 | 240 | 210 | 416 |

Counts are raw label rows. Both training lists include three repeated box rows that Ultralytics removes. No duplicate rows occur in validation or test. B has 119 empty training frames and 86 empty test frames. A shuffles the same 1,120 names with seed 42. All 28 sequences appear in each A partition. B keeps recording prefixes together. This guards against neighbouring clips leaking across partitions, but cannot establish geographic independence.

## Run the experiment

The service needs only Docker Compose. For retraining use a separate clone because training and measurement overwrite artifacts. Install a CUDA-capable PyTorch and matching torchvision on a GPU machine or use the preinstalled pair on free Colab. On a CPU environment for evaluation, use the following setup with Python 3.12.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r training.txt
```

On a GPU skip the CPU wheel command. Keep the CUDA pair installed. The [Colab environment](experiments/colab_versions.json) used PyTorch 2.14.1+cu130. The training code bridges NumPy's retired trapz name to trapezoid if necessary. The exporter needs onnxscript.

```sh
python fetch.py
python prepare.py
python audit.py
```

The Colab run fetched selected ZIP members with byte ranges. The repository downloader extracts the same members from the full archive. Reserve about 6.1 GB for the video ZIP plus space for images and dependencies. For a manual download save MODD2_video_data.zip as data/modd2/video.zip and MODD2_annotations_v2.zip as data/modd2/labels.zip, then run the commands above. Inspect the 20 seeded training overlays in data/check. Look at the tiny boxes along the horizon, where a few pixels can change the match.

```sh
python train.py B
python train.py A
python export_model.py
```

Each fit starts from the same COCO YOLOv8n checkpoint. Freezing the first ten modules preserves generic low-level features while allowing the rest to adapt to the waterline. The final checkpoint used for evaluation is the best by Ultralytics validation fitness. The training script copies it to runs/A/weights/final.pt or runs/B/weights/final.pt. Both runs used AdamW at 0.001, batch 8, seed 42, patience 5 and 20 epochs. Small rolls, shifts, horizontal flips and colour changes approximate camera movement and changing light. Vertical flips and mosaic are disabled to keep the sea below the sky. The 768 input retains more detail on small objects and costs more CPU time than 512. The [earlier resolution study](experiments/resolution.csv) used the previous training recipe.

Both Colab runs reached 20 epochs on a Tesla T4. B took 441.83 s and A took 438.57 s. The uploaded logs preserve the original Colab run directory names and settings. The shipped B export is FP32 opset 18. PyTorch produced 18 and could not downgrade Resize to 17. The repository requests 18 directly. Export metadata and retraining results may vary across environments.

## CPU evaluation

Use the generated checkpoint paths and yolov8n.pt from training, or run just the ONNX evaluation with the included weights after fetching and preparing the data. The unmodified baseline counts a detection only if boat is the highest-scoring COCO class. Its label vocabulary does not cover all MODD2 obstacles.

```sh
python weights.py
python select_threshold.py
python evaluate.py ONNX B A COCO --subset test --conf 0.15
python check_export.py
python results.py
python input_size.py
python -m pytest -q
```

AP50 matches boxes in descending score order to one unused label at IoU ≥ 0.50. Precision is interpolated at 101 recall levels with a score floor of 0.001. There is one class. Counts at 0.15 describe the operating point separately. The cutoff stays fixed from the previous project version. On 200 B validation images, 0.05 caught 184 targets with 28 false alarms and 0.15 caught 159 with five. The [sweep](experiments/threshold.json) documents that tradeoff.

Timings include preprocessing, inference and box processing after five warmups at batch size one. They exclude image loading, HTTP, overlay drawing and encoding. The host was a shared Linux Xeon Platinum 8573C. Times vary with host load. The [export comparison](experiments/export_check.json) checks every B frame. See [Colab's separate eight-image check](experiments/colab_export.json) for raw tensor agreement. The [comparison](experiments/comparison.json) uses gpu for T4-trained ONNX on CPU, previous for the earlier CPU-trained ONNX and gpuval for validation. Original means the earlier 48 test images or 40 validation images. Additional means later frames from those same recordings.

The [input-size benchmark](experiments/input_size.json) measures the same exported graph on every fifth B validation image after resampling it to 640 × 480 or 1920 × 1080. The 40 images are proxies for camera streams. Resampling the source is outside timing. Both cases use the same padded 768 × 768 network input. Host load can obscure small timing differences.

The training set grew from 136 to 680 images. More modules, augmentation, optimization settings and training duration also changed. No single change can be credited for the gain. Some test frames were inspected during the earlier project. Treat this as a comparison on held-out recordings and reserve a fresh trip for an independent claim.

## Where Split B struggles

The validation recordings all came from `kope71`. On the [same exported detector](experiments/comparison.json), mAP50 fell from 84.75% on validation to 56.28% on the two test recording groups, a 28.47 percentage point gap. A single group gave a limited picture of how the model would perform on another trip.

Each row below covers 40 test frames. Counts use 0.15 confidence and IoU ≥ 0.50. The empty sequence still counts towards overall false alarms.

| Sequence | Found / labelled | Missed | False alarms | AP50 |
|---|---:|---:|---:|---:|
| kope75-00-00013780-00014195 | 46 / 53 | 7 | 1 | 95.93% |
| kope75-00-00021500-00022160 | 4 / 44 | 40 | 3 | 14.43% |
| kope75-00-00037550-00037860 | 0 / 0 | 0 | 0 | Undefined |
| kope75-00-00062200-00062500 | 10 / 35 | 25 | 8 | 26.75% |
| kope82-00-00011177-00011797 | 34 / 56 | 22 | 13 | 66.11% |
| kope82-00-00012030-00012700 | 15 / 22 | 7 | 9 | 72.29% |

The second sequence contributed 40 of 101 misses (39.6%). Its median labelled width and height after resizing were about 35 and 14 pixels. In frame `00021524L` a grey boat blends into the waterfront. Small size and low contrast are plausible contributors. I would test overlapping crops on validation trips and compare small-object recall, false alarms and CPU time before changing the model.

The review tool keeps the original 0.15 cutoff. The [validation sweep](experiments/threshold.json) shows why I would revisit that choice if missed obstacles carried a higher cost. On `kope71-01-00011520-00011800`, AP50 reached 82.91% but only 6 of 32 obstacles cleared the cutoff and matched a label. A good ranking can still leave many detections below a fixed threshold. A navigation system would need an explicit missed-obstacle limit and fresh trips for evaluation.

## Verification and credits

Run `python check_ui.py` with Playwright and Chromium against the running gateway to check the slider, downloads, bad files and JSON consistency. The new build was exercised with a native Nginx proxy, FastAPI and CPU inference on Linux. Full Docker Compose startup on a physical 8 GB laptop remains unverified.

- [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics), 8.3.100 and pretrained COCO checkpoint, AGPL-3.0. See LICENSE.
- [MODD2 dataset project](https://github.com/bborja/modd). No dataset images are committed.
- CC0 examples from Wikimedia Commons — [A sail boat](https://commons.wikimedia.org/wiki/File:A_sail_boat.JPG) and [Sailboat in the ocean](https://commons.wikimedia.org/wiki/File:Sailboat_in_the_ocean.jpg). The 12-frame clip repeats the first photograph.
- OpenAI Codex assisted with code, the Colab notebook, troubleshooting, CPU runs, tests, failure analysis and documentation. The candidate ran the GPU training and export in Colab.
