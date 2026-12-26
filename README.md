# Harbour · Marine obstacle detector

**Split B scored 56.28% mAP50 on six held-out MODD2 sequences.** At 0.15 confidence, ONNX found 109 of 210 obstacles with 34 false alarms in 240 frames (76.22% precision, 51.90% recall). With 101 misses, this is a footage review tool, unsafe for autonomous navigation.

## Start on a CPU

Run `docker compose up` from the repository root and open [localhost:8080](http://localhost:8080). The first build downloads dependencies and verifies the bundled ONNX weights. No GPU, dataset or local Python required.

Try `examples/distant.jpg` at 0.15, then rerun at 0.60. The boat scores 0.53 and disappears. In `examples/boat.jpg` a 0.96 box cuts off the mast. The sample clip repeats one photo for 12 frames.

```sh
curl http://localhost:8080/health
curl -F "file=@examples/distant.jpg" "http://localhost:8080/detect?conf=0.15"
curl -F "file=@examples/clip.mp4" http://localhost:8080/detect/video
```

Use `curl.exe` in Windows PowerShell. Add `&annotate=true` to the image URL for a download path alongside the boxes. Video returns per-frame boxes and a silent clip path. Prefix paths with `http://localhost:8080`. Limits are 64 MiB, 16 MP for JPEG/PNG and 20 seconds at up to 120 fps for constant-rate clips (MP4 recommended).

## What generalizes?

MODD2 RAW, 40 left-camera frames per sequence. Both splits have 680 training, 200 validation and 240 test frames. I trained YOLOv8n twice at 768 × 768 for 20 epochs on a Colab Tesla T4. The COCO boat baseline lacks buoy and post classes.

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---:|---:|
| COCO baseline, no training | B | 0.3002 | 184.82 |
| Your model | A (random frames) | 0.7976 | 190.98 |
| Your model | B (whole sequences) | 0.5628 | 179.96 |
| Your model, ONNX | B (whole sequences) | 0.5628 | 164.01 |

**I would quote B to a customer.** A scored 23.48 percentage points higher. All 28 sequences appear in both training and test in A, often with nearly identical views. B separates recording groups. Object counts also differ (416 vs 210). Earlier experiments exposed B results, so a new harbour needs an independent test.

**Where B struggles.** Validation used one recording group and scored 84.75% mAP50. Test used two other groups and scored 56.28%. One sequence accounted for [40 of 101 misses](WORKFLOW.md#where-split-b-struggles).

**Why 0.15?** I kept the review tool’s default to limit false alarms. On B validation, 0.05 gave the best F1 tested (0.818 vs 0.791). At 0.15 false alarms fell from 28 to 5, but misses rose from 54 to 79. AP50 uses ranked predictions across scores.

**Export.** All four rows use a Linux Xeon Platinum 8573C (one thread, batch one). ONNX cut mean detector time by 8.9% and matched all 143 displayed PyTorch boxes within 0.001 pixel.

**Laptop.** Windows 11, Docker Desktop, i7-13620H, 16 GB. Repeating one 640 × 480 image 100 times after 10 warm-ups gave 317.56 ms/frame (3.15 fps), p95 417.12 ms. Both benchmarks include preprocessing and box filtering, excluding HTTP and codecs. A separate video snapshot showed 359 MiB across containers. Peak memory and an 8 GB laptop remain unverified.

## Five Split B failures at 0.15

Original left-camera frame IDs. Dataset frames stay out of Git.

| Sequence | Frame | Observation and next experiment |
|---|---|---|
| kope75-00-00013780-00014195 | 00013806L | Small boat on the right scores 0.119 despite IoU 0.85. Check false alarms at a lower cutoff. |
| kope75-00-00021500-00022160 | 00021524L | Grey boat blends into the waterfront at 29 × 11 pixels. Test overlapping crops. |
| kope75-00-00062200-00062500 | 00062271L | Partial hull box by the dock (score 0.63, IoU 0.416). Add more docked boats. |
| kope75-00-00062200-00062500 | 00062391L | Missed tall timber post on the right. Add post examples and measure their recall separately. |
| kope82-00-00011177-00011797 | 00011619L | Dark quay against bright water scores 0.51 on an empty label file. Review fixed-structure labels. |

[Workflow and credits](WORKFLOW.md) · [Splits](splits) · [Measurements](experiments) · [Export check](experiments/export_check.json) · [Compose test](.github/workflows/compose.yml)

OpenAI Codex assisted with the code, Colab notebook, troubleshooting, tests, evaluation, failure analysis, documentation and scaling estimates. Training used Ultralytics YOLOv8n.
