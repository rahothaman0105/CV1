# Harbour • MODD2 obstacle detector

**Split B on held-out recordings scored 36.25% mAP50.** At confidence 0.15 the ONNX model found 15 of 40 labelled obstacles and raised 20 false alarms in 48 frames. This prototype misses too many hazards for autonomous navigation.

## Run on a CPU

From a fresh clone with Docker Compose run `docker compose up`. Open [localhost:8080](http://localhost:8080). The first build needs internet for base images and packages. The Split B ONNX weights ship in the repository. No GPU, dataset or local Python installation is needed.

Try `examples/distant.jpg` first. For `examples/boat.jpg`, run at 0.15, then raise the slider to 0.25 and rerun. The hull scores about 0.195 and disappears at the higher cutoff. Upload `examples/clip.mp4` and save both outputs. The clip repeats a still to check encoding. Use JPEG/PNG images up to 16 MP or constant-rate MP4 clips up to 20 s and 120 fps. Upload limit is 64 MiB. Annotated downloads are temporary and videos are silent.

```sh
curl http://localhost:8080/health
curl -F file=@examples/distant.jpg 'http://localhost:8080/detect?conf=0.15'
curl -F file=@examples/distant.jpg 'http://localhost:8080/detect?annotate=true'
curl -F file=@examples/clip.mp4 http://localhost:8080/detect/video
```

The image endpoint returns a list of pixel corners (x1, y1, x2, y2) and scores. With annotate=true it returns boxes plus an annotated URL. Video returns zero-based frames with boxes, fps and an annotated URL. Prefix result URLs with http://localhost:8080.

## Results

[MODD2 RAW](https://github.com/bborja/modd) · 224 left-camera frames across 28 sequences · 768 × 768 input · one class · Linux on AMD EPYC 9V74, batch one and one CPU inference thread.

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---:|---:|
| COCO baseline, no training | B | 0.3461 | 313.10 |
| Your model | A (random frames) | 0.3647 | 336.86 |
| Your model | B (whole sequences) | 0.3625 | 321.97 |
| Your model, ONNX | B (whole sequences) | 0.3625 | 228.20 |

I would report B to a customer because clips from the same recording stay together. A permits familiar backgrounds and scored 0.22 percentage points higher. The test sets contain different objects (73 in A and 40 in B). This small gap cannot establish performance in another harbour.

At 0.15 the COCO boat baseline found 19 objects with 63 false alarms. Fine-tuning reduced false alarms to 20 but missed four more objects. The AP gain reflects ranking across thresholds. ONNX retained all 35 output boxes within 0.001 pixel and reduced mean CPU time by 29% in this run.

**Follow-up experiment.** The [first 512 run](https://github.com/rahothaman0105/CV1/tree/a79709261e61930e53ffe0ef3baf42db0e262cc4) scored 20.68% on B. Tiny misses motivated a larger input. Average AP50 across three development recording groups rose from 27.87% to 43.17%, at about twice the inference cost on validation. The table reuses previously inspected test groups. Independent trips are still needed.

## Five Split B failures

Original left-camera IDs at 0.15. Dataset images are reserved for the walkthrough and excluded from Git. Causes are hypotheses.

| Sequence | Frame | Evidence and next experiment |
|---|---|---|
| kope75-00-00021500-00022160 | 00022119L | The boat is found, but the 17-pixel-wide label at the right edge is missed. A nearby box falls to its left. Try cropped training examples with partial targets. |
| kope75-00-00037550-00037860 | 00037608L | A 0.17 box spans the quay in a frame labelled empty. Its long waterline resembles a hull. Add verified empty shoreline examples. |
| kope75-00-00062200-00062500 | 00062369L | The tall foreground post is missed while a background boat scores 0.18. Add more vertical hazards and review which docked boats qualify as obstacles. |
| kope82-00-00011177-00011797 | 00011215L | Both targets are missed. Their 10-pixel short sides shrink to about six pixels. Test overlapping crops on separate validation trips. |
| kope82-00-00011177-00011797 | 00011681L | The 0.75 box extends below the central label into the water. IoU is only 0.409. Review reflection boundaries and train on consistent tight boxes. |

[Reproduction, logs and credits](WORKFLOW.md) · [Split audit](splits/audit.json) · [Measurements](experiments)

OpenAI Codex assisted with coding, tests, training and evaluation runs, failure analysis and documentation. The training implementation uses Ultralytics YOLOv8n and its loss.
