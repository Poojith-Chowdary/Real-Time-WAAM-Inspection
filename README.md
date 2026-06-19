# Real-Time WAAM Weld Inspection Pipeline

A computer vision pipeline for inspecting Wire Arc Additive Manufacturing (WAAM) video in real time. It locates the actual wire-to-pool contact point and segments the weld bead in a contact-centered region — instead of just thresholding the brightest blob in the frame, which is usually the arc, not the pool.

## The core problem

In WAAM / wire-arc welding video, the welding arc is the brightest object in the frame, but it isn't the thing you actually want to inspect — the deposited weld bead is. A naive "find the brightest blob" approach locks onto the arc almost every time. This pipeline instead:

1. Estimates the welding wire/torch direction from the frame.
2. Projects forward to find the wire-to-pool **contact point**.
3. Builds a contact-centered region of interest (ROI) and segments the actual bead/pool inside it, separate from the arc.

## Pipeline overview

| Script | Role |
|---|---|
| `waam_batch_processor_fail_safe.py` | Core inspection engine — contact-point detection, ROI-guided segmentation, feature extraction, and a fail-safe `WAAMInspector` that processes frame batches or full videos in parallel and writes CSV/JSON reports + overlays. |
| `waam_realtime_25fps_batched_logged.py` | Real-time demo runner — fuses the OpenCV geometry pass with a YOLO classifier (good / warning / bad) to hit ~25 FPS by running the expensive inspector sparsely, caching/locking the ROI across frames, batching YOLO inference on the GPU, and logging raw + smoothed defect probabilities per frame. |
| `evaluate_yolo_classifier_metrics.py` | Evaluates the trained YOLO classifier against a held-out labeled test set — confusion matrices, ROC/PR curves, per-class metrics, and a generated report. |
| `make_waam_review_set.py` | Builds a balanced human-review set by sampling representative frames across PASS/WARNING/FAIL/uncertain/spatter buckets from batch results, without requiring every frame to be labeled. |

### Key design choices in the real-time runner

- **Sparse heavy inspection.** The OpenCV geometry pass (`waam_batch_processor_fail_safe.py`) is the expensive step, so it only runs every N frames (`--inspect-every`); intermediate frames reuse a cached ROI.
- **ROI locking.** After a few consistent detections, the ROI is locked to the median of recent boxes rather than re-detected every time, cutting compute further.
- **Batched GPU inference.** YOLO classification runs on a batch of cropped ROIs at once rather than one frame at a time.
- **Probability smoothing.** Both raw and a rolling-window-smoothed good/warning/bad probability are logged per frame, and a fusion step combines the geometry verdict with the YOLO verdict into a final PASS/WARNING/FAIL call.
- **Fail-safe defaults.** If the inspector throws on a frame, the pipeline logs a warning and keeps going rather than crashing the run.

## Results

Evaluated with `evaluate_yolo_classifier_metrics.py` against a held-out labeled test set:

![Confusion matrix](results/confusion_matrix_counts_teal.png)
![ROC curves](results/roc_curves.png)
![PR curves](results/pr_curves.png)

## Demo media

- `media/input.mp4` — raw WAAM source video
- `media/a100_output.mp4` — annotated output from a run on an NVIDIA A100
- `media/jetson_output.mp4` — annotated output from a run on an NVIDIA Jetson

## Running it

```bash
pip install opencv-python numpy matplotlib tqdm ultralytics pandas scikit-learn
```

**Batch inspection on extracted frames:**
```bash
python waam_batch_processor_fail_safe.py --frames-dir data/frames --output results_v3 --sample 1 --workers 4 --save-overlays --overlay-limit 5
```

**Real-time demo on a video** (requires a trained YOLO classification model):
```bash
python waam_realtime_25fps_batched_logged.py \
  --source media/input.mp4 \
  --yolo-model path/to/best.pt \
  --output realtime_output.mp4 \
  --target-fps 25 \
  --inspect-every 20 \
  --batch-size 64 \
  --device 0 --half \
  --lock-roi-after 3 \
  --min-accepted-yolo-conf 0.85
```

**Evaluate a trained classifier:**
```bash
python evaluate_yolo_classifier_metrics.py --model path/to/best.pt --data dl_dataset --split test --device 0 --output metrics_out
```

**Build a review set for manual labeling:**
```bash
python make_waam_review_set.py --results-csv results_v3/all_frame_results.csv --frames-dir data/frames --output review_set_v1 --target 800
```

Tuning notes for the contact-point detector (`--contact-down-px`, `--contact-forward-px`, `--fixed-contact`, `--fixed-roi`) are documented in the docstring at the top of `waam_batch_processor_fail_safe.py`.
