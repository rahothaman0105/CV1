# Harbour · Marine obstacle detector

**Split B scored 56.28% mAP50 on held-out MODD2 recordings.** At confidence 0.15, the deployed detector found 109 of 210 labelled obstacles with 34 false alarms across 240 frames. Missing 101 obstacles makes this a prototype for reviewing footage, unsafe for autonomous navigation.

## Run on a CPU

From the repository root run `docker compose up` and open [localhost:8080](http://localhost:8080). The first build downloads packages. The Split B ONNX model ships in verified parts. The service needs no GPU, dataset or Colab account.

Try `examples/distant.jpg` at 0.15 and then 0.60. The small boat scores around 0.53 and disappears at the higher cutoff. In `examples/boat.jpg` a high-scoring box cuts off the mast. Try `examples/clip.mp4` to check video and JSON downloads. The clip repeats one photograph. Use JPEG/PNG images up to 16 MP or constant-rate MP4 up to 20 seconds and 120 fps. The upload limit is 64 MiB. Annotated videos are silent.

```sh
curl http://localhost:8080/health
curl -F file=@examples/distant.jpg 'http://localhost:8080/detect?conf=0.15'
curl -F file=@examples/boat.jpg 'http://localhost:8080/detect?annotate=true'
curl -F file=@examples/clip.mp4 http://localhost:8080/detect/video
```

The image API returns pixel corners (x1, y1, x2, y2) and score. Request annotation for boxes and a temporary download URL. Video returns zero-based frame numbers, boxes, fps and an annotated URL. Prefix relative URLs with http://localhost:8080.

## What generalizes?

1,120 MODD2 RAW left-camera images from 28 sequences. Both YOLOv8n fits used the same 768-pixel input and 20 epochs on a Colab Tesla T4. Timings below are batch one on Linux, Xeon Platinum 8573C, one CPU inference thread.

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---:|---:|
| COCO baseline, no training | B | 0.3002 | 184.82 |
| Your model | A (random frames) | 0.7976 | 190.98 |
| Your model | B (whole sequences) | 0.5628 | 179.96 |
| Your model, ONNX | B (whole sequences) | 0.5628 | 164.01 |

I would quote B to a customer. A scored 23.48 percentage points higher, but every sequence appears in both training and test. Nearby frames can share the same boats and backgrounds. The test sets also have different object counts (416 in A, 210 in B). B holds out two recording groups. Some of these frames were examined in earlier experiments, and independent harbour testing is still needed.

On the same 240 B images, the [earlier model](https://github.com/rahothaman0105/CV1/tree/b09ff4d20d503f4d826a76e9338c4fae8680abb6) scored 32.47%. This run used five times as many training frames, more trainable layers and mild augmentation. Keeping 0.15 instead of 0.05 on validation avoided 23 false alarms at the cost of 25 more misses. ONNX matched all 143 displayed PyTorch boxes within 0.001 pixel and cut mean CPU time by 8.9%.

## Five Split B failures

Original left frame IDs at 0.15. Images are shown privately for the walkthrough and excluded from Git.

| Sequence | Frame | Observation and next experiment |
|---|---|---|
| kope75-00-00013780-00014195 | 00013806L | The near boat scores 0.89. A smaller boat on the right scores 0.119 despite IoU 0.85. Check lower thresholds against the false alarm budget. |
| kope75-00-00021500-00022160 | 00021524L | A grey boat blends into the waterfront. Its label shrinks to about 29 × 11 pixels. Test overlapping crops. |
| kope75-00-00062200-00062500 | 00062271L | A 0.63 box covers only part of the hull against the dock (IoU 0.416). Add more examples of boats touching the quay. |
| kope75-00-00062200-00062500 | 00062391L | The large timber post on the right is missed. Its tall, narrow shape differs from a hull. Train and measure posts separately. |
| kope82-00-00011177-00011797 | 00011619L | The dark quay wall against bright water scores 0.51 on an empty label file. Review fixed-structure policy before using such walls as negatives. |

[Workflow and credits](WORKFLOW.md) · [Split audit](splits/audit.json) · [Measurements](experiments) · [Export check](experiments/export_check.json)

OpenAI Codex assisted with code, the Colab notebook, troubleshooting, evaluation, failure analysis and documentation. Training used Ultralytics YOLOv8n.
