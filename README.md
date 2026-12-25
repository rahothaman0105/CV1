# Harbour • MODD2 obstacle detector

**20.68% mAP50 on unseen recordings (Split B).** The exported model found 11 of 40 annotated obstacles and raised 20 false positives on 48 test frames at confidence 0.15. It is a prototype for offline review. I would not rely on it for navigation.

## Run on a CPU

From a fresh clone with Docker Compose run `docker compose up`. Open [localhost:8080](http://localhost:8080). The first build needs internet for base images and packages. The Split B ONNX weights ship in the repository. No GPU, dataset or local Python installation is needed.

Try `examples/distant.jpg` first. For `examples/boat.jpg`, lower confidence from 0.15 to 0.10 and rerun to reveal the missed hull. Upload `examples/clip.mp4` and save both outputs. The clip repeats a still to check encoding. Use JPEG/PNG images up to 16 MP or constant-rate MP4 clips up to 20 s and 120 fps. Upload limit is 64 MiB. Annotated downloads are temporary and videos are silent.

```sh
curl http://localhost:8080/health
curl -F file=@examples/distant.jpg 'http://localhost:8080/detect?conf=0.15'
curl -F file=@examples/distant.jpg 'http://localhost:8080/detect?annotate=true'
curl -F file=@examples/clip.mp4 http://localhost:8080/detect/video
```

The image endpoint returns a list of pixel corners (x1, y1, x2, y2) and scores. With annotate=true it returns boxes plus an annotated URL. Video returns zero-based frames with boxes, fps and an annotated URL. Prefix result URLs with http://localhost:8080.

## Results

[MODD2 RAW](https://github.com/bborja/modd) • 224 left frames, eight per sequence • one obstacle class • 512 × 512 input • batch one, one inference thread on AMD EPYC 9V74, Linux CPU workspace.

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---:|---:|
| COCO baseline, no training | B | 0.2829 | 203.81 |
| Your model | A (random frames) | 0.2826 | 197.41 |
| Your model | B (whole sequences) | 0.2068 | 213.80 |
| Your model, ONNX | B (whole sequences) | 0.2068 | 199.30 |

Split A scored 7.58 percentage points higher. Familiar backgrounds can help A because related frames span partitions. Different test composition also matters (73 annotated objects in A versus 40 in B). I would quote B to a customer because it holds out all clips from two recording groups. Both tests are small.

The COCO boat baseline beat B by 7.61 points. At 0.15, tuning reduced false positives from 62 to 20 but increased misses from 28 to 29. Freezing most layers made CPU training practical while limiting adaptation to tiny objects. Export retained all 31 predictions within 0.001 pixel and was about 6.8% faster in this run.

## Five Split B failures

Frame IDs refer to original left-camera files. Images are kept outside Git for the walkthrough. Causes are hypotheses to test.

| Sequence | Frame | Visible failure and next check |
|---|---|---|
| kope75-00-00013780-00014195 | 00013858L | The dinghy box covers the hull but cuts off the rider. IoU is 0.485, just below 0.50. Check box consistency for occupied boats and add similar training examples. |
| kope75-00-00013780-00014195 | 00014170L | A cabin boat is cut off by the left edge and missed. Try training with partial boats at image borders. |
| kope75-00-00037550-00037860 | 00037841L | A small patch at the far right near the waterline scored 0.18 on a frame annotated as empty. Review the boundary and add verified empty shoreline examples. |
| kope75-00-00062200-00062500 | 00062369L | The foreground mooring post is missed while two marina boats are flagged. Include more posts and distinguish navigable water from docked background vessels. |
| kope82-00-00011177-00011797 | 00011215L | Two targets are only 12 × 10 and 10 × 13 pixels. Both are missed after shrinking to about 4–5 pixels. Compare overlapping crops on new validation footage. |

[Reproduction, training logs and credits](WORKFLOW.md) · [Split audit](splits/audit.json) · [Measurements](experiments)

OpenAI Codex assisted with implementation, tests, experiment execution, error analysis and documentation. The training code uses Ultralytics YOLOv8n and its detection loss. See WORKFLOW.md for verification limits.
