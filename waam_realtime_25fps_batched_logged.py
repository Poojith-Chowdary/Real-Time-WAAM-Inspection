#!/usr/bin/env python3
"""
WAAM 25 FPS batched video inspection demo with per-frame YOLO probabilities
===========================================================================

This script is optimized for offline/near-real-time demo generation from a WAAM
video. It targets 25-30 FPS processing by avoiding the expensive OpenCV WAAM
inspection on every frame and by running YOLO classification in GPU batches.

Key design:
    1. Run the heavy OpenCV WAAM inspector sparsely: every --inspect-every frames.
    2. Cache/reuse the most recent weld ROI for intermediate frames.
    3. Run YOLO classification on ROI crops in batches, not one image at a time.
    4. Log raw and smoothed good/warning/bad probabilities for every output frame.
    5. Save a bad-location CSV that maps suspicious frames to timestamp/frame path.

Honesty note:
    --min-accepted-yolo-conf 0.85 is a confidence gate, not true test accuracy.
    True accuracy is measured by validating against a held-out labeled test set.

Required file in the same folder:
    waam_batch_processor_v5_fail_safe.py

Example:
    python waam_realtime_25fps_batched_logged.py \
      --source data/waam_vid/videos/250312-110206-video_1.mp4 \
      --frames-dir data/frames \
      --yolo-model runs/classify/waam_dl_runs/waam_cls_roi_v2/weights/best.pt \
      --output realtime_batched_25fps_video_1.mp4 \
      --target-fps 25 \
      --inspect-every 20 \
      --batch-size 64 \
      --imgsz 320 \
      --device 0 \
      --half \
      --lock-roi-after 3 \
      --min-accepted-yolo-conf 0.85 \
      --save-csv realtime_batched_25fps_video_1.frame_results.csv \
      --bad-locations-csv realtime_batched_25fps_video_1.bad_locations.csv \
      --no-hard-fail
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from waam_batch_processor_v5_fail_safe import WAAMConfig, WAAMInspector, RobustBaseline
except Exception as exc:
    print("ERROR: Could not import waam_batch_processor_v5_fail_safe.py")
    print("Place this script in the same folder as waam_batch_processor_v5_fail_safe.py")
    print(f"Import error: {exc}")
    sys.exit(1)

STATUS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "PASS": (0, 210, 0),
    "WARNING": (0, 180, 255),
    "FAIL": (0, 0, 255),
}
SEVERITY = {"PASS": 0, "WARNING": 1, "FAIL": 2}
EXPECTED_CLASS_KEYS = ("good", "warning", "bad")


# ----------------------------- small utilities -----------------------------

def parse_source(source: str):
    if source.isdigit() and not Path(source).exists():
        return int(source)
    return source


def clamp_box(x: int, y: int, w: int, h: int, W: int, H: int) -> Tuple[int, int, int, int]:
    x = max(0, min(int(x), W - 1))
    y = max(0, min(int(y), H - 1))
    w = max(1, min(int(w), W - x))
    h = max(1, min(int(h), H - y))
    return x, y, w, h


def parse_roi(text: str) -> Optional[Tuple[int, int, int, int]]:
    if not text:
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError("--fixed-roi must be x,y,w,h")
    return tuple(int(float(p)) for p in parts)  # type: ignore[return-value]


def safe_list_to_str(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "|".join(str(v) for v in value)
    return str(value)


def put_text_shadow(img, text: str, org: Tuple[int, int], scale: float,
                    color: Tuple[int, int, int], thickness: int = 2):
    x, y = org
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def normalize_prob_dict(prob_dict: Optional[Dict[str, float]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if prob_dict:
        for k, v in prob_dict.items():
            try:
                out[str(k).lower()] = float(v)
            except Exception:
                out[str(k).lower()] = 0.0
    for key in EXPECTED_CLASS_KEYS:
        out.setdefault(key, 0.0)
    return out


def top_class_from_probs(prob_dict: Dict[str, float]) -> Tuple[str, float]:
    probs = normalize_prob_dict(prob_dict)
    label = max(EXPECTED_CLASS_KEYS, key=lambda k: probs.get(k, 0.0))
    return label, float(probs.get(label, 0.0))


class ProbabilitySmoother:
    def __init__(self, window: int = 3):
        self.history: Deque[Dict[str, float]] = deque(maxlen=max(1, int(window)))

    def update(self, probs: Dict[str, float]) -> Dict[str, float]:
        self.history.append(normalize_prob_dict(probs))
        return self.current()

    def current(self) -> Dict[str, float]:
        if not self.history:
            return normalize_prob_dict({})
        avg = {k: 0.0 for k in EXPECTED_CLASS_KEYS}
        for p in self.history:
            for k in EXPECTED_CLASS_KEYS:
                avg[k] += float(p.get(k, 0.0))
        n = float(len(self.history))
        return {k: avg[k] / n for k in EXPECTED_CLASS_KEYS}


class MinimalResult:
    """Fallback result object if the inspector has not run yet."""
    def __init__(self):
        self.verdict = "WARNING"
        self.confidence = 0.0
        self.width_mm = 0.0
        self.height_mm = 0.0
        self.area_mm2 = 0.0
        self.centroid_x = 0.0
        self.centroid_y = 0.0
        self.contact_x = 0.0
        self.contact_y = 0.0
        self.contact_to_pool_distance_px = 0.0
        self.spatter_count = 0
        self.dark_ratio = 0.0
        self.detection_method = "not_inspected_yet"
        self.bbox_x = self.bbox_y = self.bbox_w = self.bbox_h = 0
        self.roi_x = self.roi_y = self.roi_w = self.roi_h = 0
        self.layer1_defects = []
        self.layer2_anomalies = []
        self.layer3_defects = ["NOT_INSPECTED_YET"]


# ----------------------------- path mapping --------------------------------

def infer_original_frame_path(source: str, frames_dir: str, frame_idx: int) -> str:
    """Fast direct mapping from video name to extracted frame file."""
    if not frames_dir:
        return ""
    root = Path(frames_dir)
    if not root.exists():
        return ""
    stem = Path(str(source)).stem
    for ext in ("png", "jpg", "jpeg"):
        p = root / f"{stem}_frame_{frame_idx:06d}.{ext}"
        if p.exists():
            return str(p)
    return ""


# ----------------------------- ROI and YOLO --------------------------------

def crop_from_box(frame: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    H, W = frame.shape[:2]
    x, y, w, h = clamp_box(*box, W, H)
    return frame[y:y + h, x:x + w].copy()


def get_roi_from_result(frame: np.ndarray, result, pad: int = 40,
                        fixed_roi: Optional[Tuple[int, int, int, int]] = None) -> Tuple[Tuple[int, int, int, int], str]:
    H, W = frame.shape[:2]
    if fixed_roi is not None:
        return clamp_box(*fixed_roi, W, H), "fixed_roi"

    if result is not None and getattr(result, "bbox_w", 0) > 0 and getattr(result, "bbox_h", 0) > 0:
        x = int(getattr(result, "bbox_x", 0)) - pad
        y = int(getattr(result, "bbox_y", 0)) - pad
        w = int(getattr(result, "bbox_w", 0)) + 2 * pad
        h = int(getattr(result, "bbox_h", 0)) + 2 * pad
        return clamp_box(x, y, w, h, W, H), "cached_bbox"

    if result is not None and getattr(result, "roi_w", 0) > 0 and getattr(result, "roi_h", 0) > 0:
        x = int(getattr(result, "roi_x", 0))
        y = int(getattr(result, "roi_y", 0))
        w = int(getattr(result, "roi_w", 0))
        h = int(getattr(result, "roi_h", 0))
        return clamp_box(x, y, w, h, W, H), "cached_roi"

    # Conservative central process-zone fallback.
    w = int(W * 0.42)
    h = int(H * 0.35)
    x = (W - w) // 2
    y = int(H * 0.25)
    return clamp_box(x, y, w, h, W, H), "center_fallback"


def load_yolo_model(model_path: str):
    if not model_path:
        return None
    try:
        from ultralytics import YOLO
    except Exception as exc:
        print("ERROR: ultralytics is not installed. Install with: python -m pip install ultralytics")
        raise exc
    return YOLO(model_path)


def predict_yolo_batch(model, crops: List[np.ndarray], imgsz: int, device: str,
                       half: bool, batch_size: int) -> Tuple[List[str], List[float], List[Dict[str, float]], float]:
    if model is None or not crops:
        n = len(crops)
        return ["none"] * n, [0.0] * n, [normalize_prob_dict({}) for _ in range(n)], 0.0

    tic = time.time()
    outputs = model.predict(
        crops,
        imgsz=imgsz,
        device=device,
        half=half,
        batch=max(1, int(batch_size)),
        verbose=False,
    )
    elapsed_ms = (time.time() - tic) * 1000.0

    labels: List[str] = []
    confs: List[float] = []
    probs_list: List[Dict[str, float]] = []
    for r in outputs:
        probs = r.probs
        top1 = int(probs.top1)
        conf = float(probs.top1conf)
        name = str(r.names[top1]).lower()
        prob_dict: Dict[str, float] = {}
        try:
            arr = probs.data.detach().cpu().numpy().astype(float)
            for idx, p in enumerate(arr):
                prob_dict[str(r.names[int(idx)]).lower()] = float(p)
        except Exception:
            pass
        labels.append(name)
        confs.append(conf)
        probs_list.append(normalize_prob_dict(prob_dict))
    return labels, confs, probs_list, elapsed_ms


# ----------------------------- decisions -----------------------------------

def fuse_decision(cv_verdict: str, yolo_label: str, yolo_conf: float,
                  min_accepted_conf: float, bad_thr: float, warning_thr: float,
                  low_conf_as_warning: bool = True) -> Tuple[str, str, str, bool]:
    cvv = cv_verdict if cv_verdict in SEVERITY else "WARNING"
    y = yolo_label.lower().strip()
    accepted = bool(y != "none" and yolo_conf >= min_accepted_conf)

    if y == "none":
        yolo_verdict = "PASS"
        reason = "opencv_only_no_yolo"
    elif not accepted:
        yolo_verdict = "WARNING" if low_conf_as_warning else "PASS"
        reason = f"yolo_low_conf_{y}_{yolo_conf:.2f}_gate_{min_accepted_conf:.2f}"
    elif y == "bad" and yolo_conf >= bad_thr:
        yolo_verdict = "FAIL"
        reason = f"accepted_yolo_bad_{yolo_conf:.2f}"
    elif y == "warning" and yolo_conf >= warning_thr:
        yolo_verdict = "WARNING"
        reason = f"accepted_yolo_warning_{yolo_conf:.2f}"
    elif y == "good":
        yolo_verdict = "PASS"
        reason = f"accepted_yolo_good_{yolo_conf:.2f}"
    else:
        yolo_verdict = "WARNING"
        reason = "yolo_uncertain_label"

    final = cvv if SEVERITY[cvv] >= SEVERITY[yolo_verdict] else yolo_verdict
    return final, yolo_verdict, reason, accepted


def should_save_event_frame(final_verdict: str, probs: Dict[str, float], bad_prob_thr: float) -> bool:
    return final_verdict in {"WARNING", "FAIL"} or probs.get("bad", 0.0) >= bad_prob_thr


# ----------------------------- drawing -------------------------------------

def draw_fast_overlay(frame: np.ndarray, result, roi_box: Tuple[int, int, int, int],
                      final_verdict: str, yolo_label: str, yolo_conf: float,
                      raw_probs: Dict[str, float], smooth_label: str,
                      smooth_conf: float, smooth_probs: Dict[str, float],
                      frame_idx: int, timestamp: float, avg_fps: float,
                      inspection_updated: bool, yolo_updated: bool,
                      roi_source: str) -> np.ndarray:
    out = frame.copy()
    H, W = out.shape[:2]
    color = STATUS_COLORS.get(final_verdict, (255, 255, 255))

    # Top bar.
    bar_h = 76
    cv2.rectangle(out, (0, 0), (W, bar_h), (18, 18, 18), -1)
    cv2.rectangle(out, (0, 0), (W, bar_h), color, 4)
    put_text_shadow(out, f"WAAM QUALITY: {final_verdict}", (18, 50), 1.15, color, 3)
    put_text_shadow(out, f"frame={frame_idx}  t={timestamp:.2f}s  avg_fps={avg_fps:.1f}", (560, 49), 0.65, (240, 240, 240), 1)

    # ROI box.
    x, y, w, h = roi_box
    cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 180), 2)
    put_text_shadow(out, f"YOLO ROI ({roi_source})", (x, max(96, y - 8)), 0.52, (255, 0, 180), 1)

    # Optional weld bbox and center if available.
    if getattr(result, "bbox_w", 0) > 0 and getattr(result, "bbox_h", 0) > 0:
        bx = int(getattr(result, "bbox_x", 0))
        by = int(getattr(result, "bbox_y", 0))
        bw = int(getattr(result, "bbox_w", 0))
        bh = int(getattr(result, "bbox_h", 0))
        cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (255, 255, 0), 2)
    cx = float(getattr(result, "centroid_x", 0.0))
    cy = float(getattr(result, "centroid_y", 0.0))
    if cx > 1 and cy > 1:
        cv2.circle(out, (int(cx), int(cy)), 5, (255, 255, 0), -1)

    # Side panel.
    panel_w, panel_h = 460, 250
    x0 = max(0, W - panel_w - 12)
    y0 = bar_h + 12
    overlay = out.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, 0.62, out, 0.38, 0)
    cv2.rectangle(out, (x0, y0), (x0 + panel_w, y0 + panel_h), color, 2)

    lines = [
        f"OpenCV: {getattr(result, 'verdict', 'NA')} conf={float(getattr(result, 'confidence', 0.0)):.2f} {'UPDATE' if inspection_updated else 'cached'}",
        f"YOLO raw: {yolo_label} conf={yolo_conf:.2f} {'UPDATE' if yolo_updated else 'cached'}",
        f"YOLO smooth: {smooth_label} conf={smooth_conf:.2f}",
        f"Width={float(getattr(result, 'width_mm', 0.0)):.2f}mm  Area={float(getattr(result, 'area_mm2', 0.0)):.1f}mm2",
        f"Spatter={int(getattr(result, 'spatter_count', 0))}  Align={float(getattr(result, 'contact_to_pool_distance_px', 0.0)):.1f}px",
        f"Method={str(getattr(result, 'detection_method', ''))[:35]}",
    ]
    yy = y0 + 30
    for line in lines:
        put_text_shadow(out, line, (x0 + 14, yy), 0.52, (245, 245, 245), 1)
        yy += 29

    # Probability bars.
    bx0, by0 = 18, H - 112
    cv2.rectangle(out, (bx0 - 10, by0 - 28), (bx0 + 470, by0 + 80), (0, 0, 0), -1)
    put_text_shadow(out, "YOLO smoothed probabilities", (bx0, by0 - 6), 0.55, (255, 255, 255), 1)
    for i, lab in enumerate(EXPECTED_CLASS_KEYS):
        p = float(smooth_probs.get(lab, 0.0))
        ybar = by0 + 24 + i * 24
        lab_color = STATUS_COLORS["PASS" if lab == "good" else "WARNING" if lab == "warning" else "FAIL"]
        put_text_shadow(out, f"{lab:7s} {p:.2f}", (bx0, ybar), 0.48, (255, 255, 255), 1)
        cv2.rectangle(out, (bx0 + 120, ybar - 14), (bx0 + 120 + int(280 * p), ybar + 4), lab_color, -1)
        cv2.rectangle(out, (bx0 + 120, ybar - 14), (bx0 + 400, ybar + 4), (200, 200, 200), 1)

    return out


# ----------------------------- CSV logging ---------------------------------

FIELDNAMES = [
    "source", "raw_frame_number", "processed_frame_number", "timestamp_sec",
    "original_frame_path", "saved_event_frame_path",
    "inspection_updated", "yolo_updated", "roi_source",
    "opencv_verdict", "final_verdict", "yolo_verdict", "decision_reason",
    "opencv_confidence",
    "yolo_raw_label", "yolo_raw_confidence",
    "yolo_smooth_label", "yolo_smooth_confidence", "yolo_accepted_by_conf_gate", "confidence_gate",
    "yolo_raw_prob_good", "yolo_raw_prob_warning", "yolo_raw_prob_bad",
    "yolo_smooth_prob_good", "yolo_smooth_prob_warning", "yolo_smooth_prob_bad",
    "width_mm", "height_mm", "area_mm2", "centroid_x", "centroid_y",
    "contact_x", "contact_y", "contact_to_pool_distance_px",
    "spatter_count", "dark_ratio", "detection_method",
    "roi_x", "roi_y", "roi_w", "roi_h",
    "bbox_x", "bbox_y", "bbox_w", "bbox_h",
    "layer1_defects", "layer2_anomalies", "layer3_defects",
    "avg_processing_fps", "chunk_yolo_ms",
]


def make_row(args, source: str, result, raw_idx: int, processed_idx: int, timestamp: float,
             original_frame_path: str, saved_event_frame_path: str,
             inspection_updated: bool, yolo_updated: bool, roi_source: str,
             roi_box: Tuple[int, int, int, int], final_verdict: str, yolo_verdict: str,
             decision_reason: str, raw_label: str, raw_conf: float, raw_probs: Dict[str, float],
             smooth_label: str, smooth_conf: float, smooth_probs: Dict[str, float],
             accepted: bool, avg_fps: float, chunk_yolo_ms: float) -> Dict[str, object]:
    x, y, w, h = roi_box
    return {
        "source": str(source),
        "raw_frame_number": raw_idx,
        "processed_frame_number": processed_idx,
        "timestamp_sec": f"{timestamp:.4f}",
        "original_frame_path": original_frame_path,
        "saved_event_frame_path": saved_event_frame_path,
        "inspection_updated": int(bool(inspection_updated)),
        "yolo_updated": int(bool(yolo_updated)),
        "roi_source": roi_source,
        "opencv_verdict": getattr(result, "verdict", ""),
        "final_verdict": final_verdict,
        "yolo_verdict": yolo_verdict,
        "decision_reason": decision_reason,
        "opencv_confidence": f"{float(getattr(result, 'confidence', 0.0)):.4f}",
        "yolo_raw_label": raw_label,
        "yolo_raw_confidence": f"{float(raw_conf):.4f}",
        "yolo_smooth_label": smooth_label,
        "yolo_smooth_confidence": f"{float(smooth_conf):.4f}",
        "yolo_accepted_by_conf_gate": int(bool(accepted)),
        "confidence_gate": f"{float(args.min_accepted_yolo_conf):.4f}",
        "yolo_raw_prob_good": f"{float(raw_probs.get('good', 0.0)):.4f}",
        "yolo_raw_prob_warning": f"{float(raw_probs.get('warning', 0.0)):.4f}",
        "yolo_raw_prob_bad": f"{float(raw_probs.get('bad', 0.0)):.4f}",
        "yolo_smooth_prob_good": f"{float(smooth_probs.get('good', 0.0)):.4f}",
        "yolo_smooth_prob_warning": f"{float(smooth_probs.get('warning', 0.0)):.4f}",
        "yolo_smooth_prob_bad": f"{float(smooth_probs.get('bad', 0.0)):.4f}",
        "width_mm": f"{float(getattr(result, 'width_mm', 0.0)):.4f}",
        "height_mm": f"{float(getattr(result, 'height_mm', 0.0)):.4f}",
        "area_mm2": f"{float(getattr(result, 'area_mm2', 0.0)):.4f}",
        "centroid_x": f"{float(getattr(result, 'centroid_x', 0.0)):.2f}",
        "centroid_y": f"{float(getattr(result, 'centroid_y', 0.0)):.2f}",
        "contact_x": f"{float(getattr(result, 'contact_x', 0.0)):.2f}",
        "contact_y": f"{float(getattr(result, 'contact_y', 0.0)):.2f}",
        "contact_to_pool_distance_px": f"{float(getattr(result, 'contact_to_pool_distance_px', 0.0)):.4f}",
        "spatter_count": int(getattr(result, "spatter_count", 0)),
        "dark_ratio": f"{float(getattr(result, 'dark_ratio', 0.0)):.4f}",
        "detection_method": getattr(result, "detection_method", ""),
        "roi_x": x, "roi_y": y, "roi_w": w, "roi_h": h,
        "bbox_x": getattr(result, "bbox_x", ""),
        "bbox_y": getattr(result, "bbox_y", ""),
        "bbox_w": getattr(result, "bbox_w", ""),
        "bbox_h": getattr(result, "bbox_h", ""),
        "layer1_defects": safe_list_to_str(getattr(result, "layer1_defects", "")),
        "layer2_anomalies": safe_list_to_str(getattr(result, "layer2_anomalies", "")),
        "layer3_defects": safe_list_to_str(getattr(result, "layer3_defects", "")),
        "avg_processing_fps": f"{float(avg_fps):.4f}",
        "chunk_yolo_ms": f"{float(chunk_yolo_ms):.4f}",
    }


# ----------------------------- main ----------------------------------------

def create_config(args) -> WAAMConfig:
    return WAAMConfig(
        mm_per_pixel=args.mm_per_pixel,
        fps=args.fps,
        contact_forward_px=args.contact_forward_px,
        contact_down_px=args.contact_down_px,
        no_hard_fail=args.no_hard_fail,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Batched 25 FPS WAAM video demo with per-frame probability logging")
    parser.add_argument("--source", required=True, help="Video file path or camera index")
    parser.add_argument("--output", default="waam_batched_output.mp4", help="Annotated output video")
    parser.add_argument("--target-fps", type=float, default=25.0, help="Output video FPS. Use 25 for 25 FPS source videos.")
    parser.add_argument("--frame-step", type=int, default=1, help="Read/process every Nth frame. 1 means all frames.")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after this many processed frames; 0 means all.")
    parser.add_argument("--codec", default="mp4v", help="OpenCV output codec, e.g. mp4v, XVID, MJPG")
    parser.add_argument("--output-scale", type=float, default=1.0, help="Resize output video for faster writing, e.g. 0.75 or 0.5")

    parser.add_argument("--inspect-every", type=int, default=20, help="Run heavy OpenCV inspector every N processed frames")
    parser.add_argument("--lock-roi-after", type=int, default=3, help="After N successful inspections, lock the median ROI and stop running heavy inspector. 0 disables locking.")
    parser.add_argument("--fixed-roi", default="", help="Optional fixed ROI as x,y,w,h. If set, OpenCV inspector is skipped unless --inspect-with-fixed-roi is used.")
    parser.add_argument("--inspect-with-fixed-roi", action="store_true", help="Still run sparse OpenCV inspector even when --fixed-roi is provided")
    parser.add_argument("--roi-pad", type=int, default=40)

    parser.add_argument("--yolo-model", required=True, help="YOLO classification model best.pt")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--device", default="0")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64, help="YOLO batch size for crop inference")
    parser.add_argument("--min-accepted-yolo-conf", type=float, default=0.85)
    parser.add_argument("--yolo-bad-thr", type=float, default=0.85)
    parser.add_argument("--yolo-warning-thr", type=float, default=0.85)
    parser.add_argument("--low-conf-as-warning", action="store_true", default=True)
    parser.add_argument("--smoothing-window", type=int, default=3)

    parser.add_argument("--frames-dir", default="", help="Optional extracted frames dir for path mapping")
    parser.add_argument("--save-csv", default="", help="Per-frame CSV path. Default: <output>.frame_results.csv")
    parser.add_argument("--bad-locations-csv", default="", help="Bad/warning locations CSV path. Default: <output>.bad_locations.csv")
    parser.add_argument("--save-event-frames", action="store_true", help="Save suspicious annotated frames. Slows processing.")
    parser.add_argument("--event-frame-dir", default="")
    parser.add_argument("--event-bad-prob-thr", type=float, default=0.45)
    parser.add_argument("--event-frame-limit", type=int, default=150)
    parser.add_argument("--event-min-gap", type=int, default=10)

    parser.add_argument("--baseline-json", default="")
    parser.add_argument("--mm-per-pixel", type=float, default=0.10)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--contact-forward-px", type=int, default=45)
    parser.add_argument("--contact-down-px", type=int, default=70)
    parser.add_argument("--no-hard-fail", action="store_true")

    args = parser.parse_args()

    source = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"ERROR: could not open source: {args.source}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(src_fps) or src_fps <= 0:
        src_fps = args.fps
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if W <= 0 or H <= 0:
        ok, tmp = cap.read()
        if not ok:
            raise SystemExit("ERROR: could not read first frame")
        H, W = tmp.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    out_W = int(W * max(0.1, min(1.0, args.output_scale)))
    out_H = int(H * max(0.1, min(1.0, args.output_scale)))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True) if Path(args.output).parent != Path('.') else None
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*args.codec), float(args.target_fps), (out_W, out_H))
    if not writer.isOpened():
        raise SystemExit(f"ERROR: could not create output video: {args.output}")

    cfg = create_config(args)
    baseline = RobustBaseline()
    if args.baseline_json:
        baseline.load(Path(args.baseline_json))
    inspector = WAAMInspector(cfg, baseline=baseline)
    model = load_yolo_model(args.yolo_model)

    fixed_roi = parse_roi(args.fixed_roi)
    cached_result = MinimalResult()
    cached_roi: Optional[Tuple[int, int, int, int]] = fixed_roi
    roi_history: List[Tuple[int, int, int, int]] = []
    roi_locked = fixed_roi is not None
    smoother = ProbabilitySmoother(args.smoothing_window)

    csv_path = Path(args.save_csv) if args.save_csv else Path(args.output).with_suffix(".frame_results.csv")
    bad_csv_path = Path(args.bad_locations_csv) if args.bad_locations_csv else Path(args.output).with_suffix(".bad_locations.csv")
    summary_path = Path(args.output).with_suffix(".summary.json")
    csv_file = open(csv_path, "w", newline="")
    bad_file = open(bad_csv_path, "w", newline="")
    csv_writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
    bad_writer = csv.DictWriter(bad_file, fieldnames=FIELDNAMES)
    csv_writer.writeheader()
    bad_writer.writeheader()

    event_dir = None
    if args.save_event_frames:
        event_dir = Path(args.event_frame_dir) if args.event_frame_dir else Path(args.output).with_suffix("").parent / f"{Path(args.output).stem}_event_frames"
        event_dir.mkdir(parents=True, exist_ok=True)

    print("Starting BATCHED FAST WAAM video inspection")
    print(f"  source: {args.source}")
    print(f"  output: {args.output}")
    print(f"  source fps: {src_fps:.2f}, output fps: {args.target_fps:.2f}, size: {W}x{H}, raw frames: {total_raw}")
    print(f"  output scale: {args.output_scale:.2f} -> {out_W}x{out_H}")
    print(f"  inspect every: {args.inspect_every}; lock ROI after: {args.lock_roi_after}; fixed ROI: {fixed_roi}")
    print(f"  YOLO batch size: {args.batch_size}; imgsz={args.imgsz}; half={args.half}")
    print(f"  CSV: {csv_path}")
    print(f"  bad locations CSV: {bad_csv_path}")

    chunk: List[Dict[str, object]] = []
    raw_idx = 0
    processed = 0
    inspected_count = 0
    events_saved = 0
    last_event_frame = -10**9
    verdict_counts = Counter()
    t0 = time.time()

    def process_chunk(records: List[Dict[str, object]]) -> None:
        nonlocal processed, events_saved, last_event_frame
        if not records:
            return
        crops = [r["crop"] for r in records]  # type: ignore[list-item]
        labels, confs, probs_list, yolo_ms = predict_yolo_batch(model, crops, args.imgsz, args.device, args.half, args.batch_size)

        for r, raw_label, raw_conf, raw_probs in zip(records, labels, confs, probs_list):
            frame = r["frame"]  # type: ignore[assignment]
            result = r["result"]
            raw_frame = int(r["raw_idx"])
            timestamp = float(r["timestamp"])
            roi_box = r["roi_box"]  # type: ignore[assignment]
            roi_source = str(r["roi_source"])
            inspection_updated = bool(r["inspection_updated"])

            smooth_probs = smoother.update(raw_probs)
            smooth_label, smooth_conf = top_class_from_probs(smooth_probs)
            final_verdict, yolo_verdict, reason, accepted = fuse_decision(
                str(getattr(result, "verdict", "WARNING")),
                smooth_label,
                smooth_conf,
                args.min_accepted_yolo_conf,
                args.yolo_bad_thr,
                args.yolo_warning_thr,
                args.low_conf_as_warning,
            )
            verdict_counts[final_verdict] += 1
            elapsed = time.time() - t0
            avg_fps = (processed + 1) / max(elapsed, 1e-9)

            overlay = draw_fast_overlay(
                frame, result, roi_box, final_verdict,
                raw_label, raw_conf, raw_probs, smooth_label, smooth_conf, smooth_probs,
                raw_frame, timestamp, avg_fps,
                inspection_updated=inspection_updated,
                yolo_updated=True,
                roi_source=roi_source,
            )
            if args.output_scale != 1.0:
                overlay_to_write = cv2.resize(overlay, (out_W, out_H), interpolation=cv2.INTER_AREA)
            else:
                overlay_to_write = overlay
            writer.write(overlay_to_write)

            saved_event_path = ""
            if event_dir is not None and events_saved < args.event_frame_limit:
                if raw_frame - last_event_frame >= args.event_min_gap and should_save_event_frame(final_verdict, smooth_probs, args.event_bad_prob_thr):
                    event_name = f"frame_{raw_frame:06d}_{final_verdict}_yolo-{smooth_label}_{smooth_conf:.2f}_bad-{smooth_probs.get('bad',0.0):.2f}.jpg"
                    event_path = event_dir / event_name
                    cv2.imwrite(str(event_path), overlay)
                    saved_event_path = str(event_path)
                    events_saved += 1
                    last_event_frame = raw_frame

            original_frame_path = infer_original_frame_path(str(args.source), args.frames_dir, raw_frame)
            row = make_row(
                args=args,
                source=str(args.source),
                result=result,
                raw_idx=raw_frame,
                processed_idx=processed,
                timestamp=timestamp,
                original_frame_path=original_frame_path,
                saved_event_frame_path=saved_event_path,
                inspection_updated=inspection_updated,
                yolo_updated=True,
                roi_source=roi_source,
                roi_box=roi_box,
                final_verdict=final_verdict,
                yolo_verdict=yolo_verdict,
                decision_reason=reason,
                raw_label=raw_label,
                raw_conf=raw_conf,
                raw_probs=raw_probs,
                smooth_label=smooth_label,
                smooth_conf=smooth_conf,
                smooth_probs=smooth_probs,
                accepted=accepted,
                avg_fps=avg_fps,
                chunk_yolo_ms=yolo_ms,
            )
            csv_writer.writerow(row)
            if final_verdict in {"WARNING", "FAIL"} or float(smooth_probs.get("bad", 0.0)) >= args.event_bad_prob_thr:
                bad_writer.writerow(row)
            processed += 1

        records.clear()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if raw_idx % max(1, args.frame_step) != 0:
            raw_idx += 1
            continue

        timestamp = raw_idx / src_fps if src_fps > 0 else processed / args.fps
        inspection_updated = False

        # Sparse heavy inspection unless ROI is locked/fixed.
        should_inspect = (processed == 0) or (processed % max(1, args.inspect_every) == 0)
        if fixed_roi is not None and not args.inspect_with_fixed_roi:
            should_inspect = False
        if roi_locked and args.lock_roi_after > 0 and fixed_roi is None:
            should_inspect = False

        if should_inspect:
            try:
                res, seg = inspector.inspect(frame, video_id="live", frame_number=raw_idx, timestamp_sec=timestamp, source=str(args.source))
                cached_result = res
                roi_box_tmp, roi_src_tmp = get_roi_from_result(frame, cached_result, pad=args.roi_pad, fixed_roi=None)
                cached_roi = roi_box_tmp
                if roi_src_tmp in {"cached_bbox", "cached_roi"}:
                    roi_history.append(roi_box_tmp)
                    inspected_count += 1
                    if args.lock_roi_after > 0 and inspected_count >= args.lock_roi_after:
                        arr = np.array(roi_history[-args.lock_roi_after:], dtype=np.float32)
                        med = np.median(arr, axis=0)
                        cached_roi = tuple(int(v) for v in med)  # type: ignore[assignment]
                        roi_locked = True
                inspection_updated = True
            except Exception as exc:
                print(f"WARNING: inspector failed on frame {raw_idx}: {exc}")

        if cached_roi is not None:
            roi_box = clamp_box(*cached_roi, W, H)
            roi_source = "locked_roi" if roi_locked else "cached_roi_sparse"
        else:
            roi_box, roi_source = get_roi_from_result(frame, cached_result, pad=args.roi_pad, fixed_roi=fixed_roi)
        crop = crop_from_box(frame, roi_box)

        chunk.append({
            "frame": frame,
            "crop": crop,
            "result": cached_result,
            "raw_idx": raw_idx,
            "timestamp": timestamp,
            "roi_box": roi_box,
            "roi_source": roi_source,
            "inspection_updated": inspection_updated,
        })

        if len(chunk) >= max(1, args.batch_size):
            process_chunk(chunk)
            if processed % 100 == 0:
                elapsed = time.time() - t0
                print(f"processed={processed} raw_frame={raw_idx} avg_fps={processed / max(elapsed, 1e-9):.1f}")

        raw_idx += 1
        if args.max_frames > 0 and processed + len(chunk) >= args.max_frames:
            break

    process_chunk(chunk)

    cap.release()
    writer.release()
    csv_file.close()
    bad_file.close()

    elapsed = time.time() - t0
    summary = {
        "source": args.source,
        "output": args.output,
        "processed_frames": processed,
        "elapsed_sec": elapsed,
        "average_processing_fps": processed / max(elapsed, 1e-9),
        "source_fps": src_fps,
        "target_fps": args.target_fps,
        "inspect_every": args.inspect_every,
        "lock_roi_after": args.lock_roi_after,
        "roi_locked": roi_locked,
        "cached_roi": cached_roi,
        "batch_size": args.batch_size,
        "imgsz": args.imgsz,
        "half": args.half,
        "verdict_counts": dict(verdict_counts),
        "csv": str(csv_path),
        "bad_locations_csv": str(bad_csv_path),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("Done.")
    print(f"  processed frames: {processed}")
    print(f"  elapsed: {elapsed:.2f}s")
    print(f"  average processing fps: {processed / max(elapsed, 1e-9):.2f}")
    print(f"  output video: {args.output}")
    print(f"  per-frame CSV: {csv_path}")
    print(f"  bad locations CSV: {bad_csv_path}")
    print(f"  summary JSON: {summary_path}")


if __name__ == "__main__":
    main()
