#!/usr/bin/env python3
"""
WAAM Batch Processor v5 - fail-safe multi-geometry WAAM inspection
=========================================================

This version is designed for Xiris-style WAAM / wire-arc additive manufacturing
video where the saturated arc is brighter than the real welding contact point.

The important change from v2 is that the algorithm does NOT classify the largest
bright blob as the weld pool. It first estimates the welding wire/torch direction,
projects to the wire-to-pool contact zone, and segments the deposited bead/pool
in a contact-centered ROI below the arc.

Typical commands
----------------
Quick check on extracted frames:
    python waam_batch_processor_v5_fail_safe.py --frames-dir data/frames --output test_results_v3 --sample 50 --workers 4 --save-overlays --overlay-limit 3

Full frame run:
    python waam_batch_processor_v5_fail_safe.py --frames-dir data/frames --output results_v3 --sample 1 --workers 4 --save-overlays --overlay-limit 5

Direct video run, only if extracted frames are not available:
    python waam_batch_processor_v5_fail_safe.py --video-dir data/waam_vid/videos --output video_results_v3 --sample 1 --workers 4 --save-overlays --overlay-limit 5

Tuning the contact point
------------------------
If the magenta cross is too high, increase --contact-down-px.
If it is too low, decrease --contact-down-px.
If it is too far left/right, adjust --contact-forward-px.

For fixed-camera datasets, you can lock the contact point or ROI:
    --fixed-contact 580,407
    --fixed-roi 408,327,440,240

Dependencies:
    pip install opencv-python numpy matplotlib tqdm
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from tqdm import tqdm
    HAS_TQDM = True
except Exception:
    HAS_TQDM = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# Data structures
# =============================================================================

@dataclass
class WAAMConfig:
    mm_per_pixel: float = 0.10
    fps: float = 25.0

    # Contact detector. These defaults fit the uploaded sample: the wire enters
    # from the left and points down/right toward the weld pool.
    wire_search_x0_frac: float = 0.05
    wire_search_x1_frac: float = 0.75
    wire_search_y0_frac: float = 0.10
    wire_search_y1_frac: float = 0.65
    wire_slope_min: float = 0.04
    wire_slope_max: float = 0.75
    wire_min_length_frac: float = 0.08
    contact_forward_px: int = 45
    contact_down_px: int = 70
    fixed_contact_x: int = -1
    fixed_contact_y: int = -1

    # Contact-centered ROI used for segmentation of actual bead/pool.
    roi_left_px: int = 170
    roi_right_px: int = 270
    roi_up_px: int = 80
    roi_down_px: int = 160
    pool_start_above_contact_px: int = 15
    fixed_roi_x: int = -1
    fixed_roi_y: int = -1
    fixed_roi_w: int = -1
    fixed_roi_h: int = -1

    # Ignore overlays/watermarks. These are safe for 1280x1024 Xiris frames.
    ignore_timestamp: bool = True
    timestamp_rect: Tuple[int, int, int, int] = (0, 0, 190, 75)
    ignore_watermark: bool = True
    watermark_rect_from_bottom: Tuple[int, int, int] = (0, 370, 65)  # x, w, h_from_bottom
    border_ignore_px: int = 4

    # Segmentation thresholds for contact-centered pool/bead mask.
    pool_threshold_percentile: float = 50.0
    pool_dark_exclude_percentile: float = 20.0
    min_pool_area_px: int = 350
    max_pool_area_fraction_in_roi: float = 0.88
    max_contact_to_pool_distance_px: float = 80.0

    # Physical limits. Adjust after camera calibration.
    min_width_mm: float = 4.0
    max_width_mm: float = 60.0
    min_area_mm2: float = 3.0
    max_area_mm2: float = 5000.0

    # Statistical and temporal limits.
    z_limit_warning: float = 2.75
    z_limit_fail: float = 4.00
    rolling_window: int = 20
    sudden_change_mm: float = 8.0
    sudden_change_fraction: float = 0.35

    # Defect proxies.
    spatter_min_area_px: int = 8
    spatter_max_area_px: int = 900
    spatter_warning_count: int = 6
    porosity_dark_ratio_warning: float = 0.14
    porosity_component_warning: int = 4
    low_solidity_warning: float = 0.58

    # Confidence thresholds.
    min_confidence_fail: float = 0.25
    min_confidence_warning: float = 0.55
    # If enabled, any hard FAIL is downgraded to WARNING. This is useful for
    # final dataset triage when false FAILs are worse than manual-review flags.
    # It does not hide the defect tokens; they remain in the CSV/report.
    no_hard_fail: bool = False


@dataclass
class ContactDetection:
    found: bool = False
    method: str = "none"
    contact_x: float = 0.0
    contact_y: float = 0.0
    confidence: float = 0.0
    line_x1: int = 0
    line_y1: int = 0
    line_x2: int = 0
    line_y2: int = 0
    line_slope: float = 0.0
    line_intercept: float = 0.0
    roi_x: int = 0
    roi_y: int = 0
    roi_w: int = 0
    roi_h: int = 0


@dataclass
class SegmentationResult:
    mask: np.ndarray
    valid_mask: np.ndarray
    threshold: int
    component_count: int
    chosen_area_px: float
    contact: ContactDetection


@dataclass
class FeatureSet:
    active: bool = False
    area_px: float = 0.0
    area_mm2: float = 0.0
    width_px: float = 0.0
    width_mm: float = 0.0
    bbox_width_px: float = 0.0
    bbox_height_px: float = 0.0
    height_mm: float = 0.0
    contact_width_px: float = 0.0
    contact_width_mm: float = 0.0
    centroid_x: float = 0.0
    centroid_y: float = 0.0
    bbox_x: int = 0
    bbox_y: int = 0
    bbox_w: int = 0
    bbox_h: int = 0
    aspect_ratio: float = 0.0
    solidity: float = 0.0
    circularity: float = 0.0
    coverage_in_roi: float = 0.0
    mean_intensity: float = 0.0
    max_intensity: int = 0
    saturation_ratio: float = 0.0
    contact_to_pool_distance_px: float = 9999.0


@dataclass
class InspectionResult:
    video_id: str
    frame_number: int
    timestamp_sec: float
    source: str
    verdict: str
    confidence: float

    active: bool
    detection_method: str
    contact_x: float
    contact_y: float
    contact_confidence: float
    line_x1: int
    line_y1: int
    line_x2: int
    line_y2: int
    roi_x: int
    roi_y: int
    roi_w: int
    roi_h: int

    threshold: int
    area_px: float
    area_mm2: float
    width_px: float
    width_mm: float
    contact_width_mm: float
    height_mm: float
    centroid_x: float
    centroid_y: float
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    aspect_ratio: float
    solidity: float
    circularity: float
    coverage_in_roi: float
    saturation_ratio: float
    contact_to_pool_distance_px: float

    width_z_score: float
    area_z_score: float
    rolling_width_delta_mm: float

    spatter_count: int
    dark_component_count: int
    dark_ratio: float

    layer1_defects: List[str] = field(default_factory=list)
    layer2_anomalies: List[str] = field(default_factory=list)
    layer3_defects: List[str] = field(default_factory=list)


@dataclass
class VideoSummary:
    video_id: str
    source_type: str
    frames_processed: int
    active_frames: int
    pass_count: int
    warning_count: int
    fail_count: int
    pass_rate_percent: float
    mean_width_mm: float
    std_width_mm: float
    mean_area_mm2: float
    estimated_active_segments: int
    first_timestamp_sec: float
    last_timestamp_sec: float
    top_defects: Dict[str, int]


# =============================================================================
# Utility functions
# =============================================================================

def natural_sort_key(value) -> List[object]:
    text = str(value)
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def safe_float(value: float, default: float = 0.0) -> float:
    try:
        if value is None or not np.isfinite(value):
            return default
        return float(value)
    except Exception:
        return default


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, data) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def image_extensions() -> set:
    return {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def video_extensions() -> set:
    return {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv"}


def is_in_excluded_scan_dir(path: Path) -> bool:
    excluded = {"overlays", "reports", "baseline", "inspections", "__pycache__"}
    return any(part in excluded for part in path.parts)


def parse_pair(text: Optional[str]) -> Tuple[int, int]:
    if not text:
        return -1, -1
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2:
        raise ValueError("Expected format x,y")
    return int(parts[0]), int(parts[1])


def parse_rect(text: Optional[str]) -> Tuple[int, int, int, int]:
    if not text:
        return -1, -1, -1, -1
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError("Expected format x,y,w,h")
    return int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])


# =============================================================================
# Input discovery
# =============================================================================

def extract_video_id_from_path(path: Path, root: Optional[Path] = None) -> Optional[str]:
    patterns = [
        re.compile(r"(?:^|[-_])video[-_]?([A-Za-z0-9]+)(?=[-_]|$)", re.IGNORECASE),
        re.compile(r"(?:^|[-_])vid[-_]?([A-Za-z0-9]+)(?=[-_]|$)", re.IGNORECASE),
    ]

    candidates = [path.stem]
    if root is not None:
        try:
            candidates.extend(reversed(path.relative_to(root).parts[:-1]))
        except Exception:
            candidates.extend(reversed(path.parts[:-1]))
    else:
        candidates.extend(reversed(path.parts[:-1]))

    for candidate in candidates:
        for pattern in patterns:
            match = pattern.search(candidate)
            if match:
                return match.group(1)
    return None


def extract_frame_number_from_path(path: Path) -> Optional[int]:
    patterns = [
        re.compile(r"(?:^|[-_])frame[-_]?([0-9]+)(?=[._-]|$)", re.IGNORECASE),
        re.compile(r"(?:^|[-_])f[-_]?([0-9]+)(?=[._-]|$)", re.IGNORECASE),
    ]
    for pattern in patterns:
        match = pattern.search(path.name)
        if match:
            return int(match.group(1))
    numbers = re.findall(r"\d+", path.stem)
    return int(numbers[-1]) if numbers else None


def collect_frame_groups(frames_dir: Optional[str]) -> Dict[str, List[Path]]:
    if not frames_dir:
        return {}

    root = Path(frames_dir).expanduser().resolve()
    if not root.exists():
        print(f"WARNING: frames directory does not exist: {root}")
        return {}

    frames = sorted(
        [p for p in root.rglob("*") if p.is_file() and not is_in_excluded_scan_dir(p.relative_to(root)) and p.suffix.lower() in image_extensions()],
        key=natural_sort_key,
    )

    print(f"Found {len(frames):,} image files under {root}")

    groups: Dict[str, List[Path]] = defaultdict(list)
    unmatched: List[Path] = []
    for frame_path in frames:
        video_id = extract_video_id_from_path(frame_path, root)
        if video_id is None:
            if frame_path.parent != root:
                video_id = frame_path.parent.name
            else:
                unmatched.append(frame_path)
                continue
        groups[str(video_id)].append(frame_path)

    for video_id in list(groups.keys()):
        groups[video_id] = sorted(groups[video_id], key=natural_sort_key)

    if unmatched:
        print(f"WARNING: {len(unmatched):,} image files could not be assigned to a video ID.")
        print("First unmatched examples:")
        for p in unmatched[:5]:
            print(f"  - {p.name}")

    return dict(groups)


def collect_video_files(video_dir: Optional[str]) -> List[Path]:
    if not video_dir:
        return []

    root = Path(video_dir).expanduser().resolve()
    if not root.exists():
        print(f"WARNING: video directory does not exist: {root}")
        return []

    videos = sorted(
        [p for p in root.rglob("*") if p.is_file() and not is_in_excluded_scan_dir(p.relative_to(root)) and p.suffix.lower() in video_extensions()],
        key=natural_sort_key,
    )
    print(f"Found {len(videos):,} video files under {root}")
    return videos


def video_id_from_video_file(video_path: Path) -> str:
    vid = extract_video_id_from_path(video_path, video_path.parent)
    if vid is not None:
        return str(vid)
    return video_path.stem


# =============================================================================
# Baseline
# =============================================================================

class RobustBaseline:
    def __init__(self) -> None:
        self.is_trained = False
        self.width_center = 0.0
        self.width_scale = 1.0
        self.area_center = 0.0
        self.area_scale = 1.0
        self.training_count = 0

    @staticmethod
    def _robust_center_scale(values: Sequence[float], floor: float) -> Tuple[float, float]:
        arr = np.asarray([v for v in values if np.isfinite(v) and v > 0], dtype=float)
        if arr.size == 0:
            return 0.0, floor
        if arr.size >= 20:
            lo, hi = np.percentile(arr, [5, 95])
            arr = arr[(arr >= lo) & (arr <= hi)]
        center = float(np.median(arr))
        mad = float(np.median(np.abs(arr - center)))
        scale = 1.4826 * mad
        if scale < floor:
            scale = float(np.std(arr))
        scale = max(scale, floor)
        return center, scale

    def train_from_features(self, features: Sequence[FeatureSet]) -> None:
        valid = [f for f in features if f.active and f.width_mm > 0 and f.area_mm2 > 0]
        if len(valid) < 10:
            raise ValueError(f"Need at least 10 valid feature samples for baseline, got {len(valid)}")
        widths = [f.width_mm for f in valid]
        areas = [f.area_mm2 for f in valid]
        self.width_center, self.width_scale = self._robust_center_scale(widths, floor=0.5)
        self.area_center, self.area_scale = self._robust_center_scale(areas, floor=2.0)
        self.training_count = len(valid)
        self.is_trained = True

    def z_width(self, width_mm: float) -> float:
        if not self.is_trained or width_mm <= 0:
            return 0.0
        return (width_mm - self.width_center) / max(self.width_scale, 1e-6)

    def z_area(self, area_mm2: float) -> float:
        if not self.is_trained or area_mm2 <= 0:
            return 0.0
        return (area_mm2 - self.area_center) / max(self.area_scale, 1e-6)

    def to_dict(self) -> Dict[str, float]:
        return {
            "is_trained": self.is_trained,
            "width_center_mm": self.width_center,
            "width_scale_mm": self.width_scale,
            "area_center_mm2": self.area_center,
            "area_scale_mm2": self.area_scale,
            "training_count": self.training_count,
        }

    def save(self, path: Path) -> None:
        write_json(path, self.to_dict())

    def load(self, path: Path) -> None:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        self.is_trained = bool(data.get("is_trained", True))
        self.width_center = float(data["width_center_mm"])
        self.width_scale = float(data["width_scale_mm"])
        self.area_center = float(data["area_center_mm2"])
        self.area_scale = float(data["area_scale_mm2"])
        self.training_count = int(data.get("training_count", 0))


# =============================================================================
# Contact-aware segmentation and feature extraction
# =============================================================================

class ContactGuidedSegmenter:
    def __init__(self, config: WAAMConfig) -> None:
        self.cfg = config

    def valid_region_mask(self, shape: Tuple[int, int]) -> np.ndarray:
        h, w = shape[:2]
        valid = np.ones((h, w), dtype=np.uint8) * 255
        b = max(0, int(self.cfg.border_ignore_px))
        if b > 0:
            valid[:b, :] = 0
            valid[-b:, :] = 0
            valid[:, :b] = 0
            valid[:, -b:] = 0
        if self.cfg.ignore_timestamp:
            x, y, rw, rh = self.cfg.timestamp_rect
            valid[max(0, y):min(h, y + rh), max(0, x):min(w, x + rw)] = 0
        if self.cfg.ignore_watermark:
            x, rw, rh = self.cfg.watermark_rect_from_bottom
            y0 = max(0, h - rh)
            valid[y0:h, max(0, x):min(w, x + rw)] = 0
        return valid

    def _find_arc_bbox(self, gray: np.ndarray, valid_mask: np.ndarray) -> Tuple[Optional[Tuple[int, int, int, int]], int]:
        """Locate the main bright arc/halo so wire Hough cannot jump to bead ridges."""
        h, w = gray.shape[:2]
        vals = gray[valid_mask > 0]
        if vals.size == 0:
            return None, 0

        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        # Use a lower cap than v2 so the lower halo/contact area remains connected.
        threshold = int(np.clip(np.percentile(blur[valid_mask > 0], 94), 160, 220))
        bright = np.zeros_like(gray, dtype=np.uint8)
        bright[(blur >= threshold) & (valid_mask > 0)] = 255
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        image_area = max(h * w, 1)
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < 900 or area > 0.50 * image_area:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            cx = x + bw / 2.0
            cy = y + bh / 2.0
            centrality = 1.0 - min(0.80, abs(cx - w / 2.0) / max(w / 2.0, 1.0))
            vertical_bonus = 1.0 if cy > 0.10 * h else 0.4
            # Prefer a vertically extended process plume over thin bead/ridge lines.
            shape_bonus = min(1.5, max(0.5, bh / max(float(bw), 1.0)))
            score = area * centrality * vertical_bonus * shape_bonus
            candidates.append((score, (x, y, bw, bh)))

        if not candidates:
            return None, threshold
        return max(candidates, key=lambda item: item[0])[1], threshold

    def _detect_wire_contact(self, gray: np.ndarray, valid_mask: np.ndarray) -> ContactDetection:
        h, w = gray.shape[:2]

        if self.cfg.fixed_contact_x >= 0 and self.cfg.fixed_contact_y >= 0:
            return ContactDetection(
                found=True,
                method="fixed_contact",
                contact_x=float(np.clip(self.cfg.fixed_contact_x, 0, w - 1)),
                contact_y=float(np.clip(self.cfg.fixed_contact_y, 0, h - 1)),
                confidence=1.0,
            )

        arc_bbox, arc_threshold = self._find_arc_bbox(gray, valid_mask)
        if arc_bbox is not None:
            ax, ay, aw, ah = arc_bbox

            # Search only in a band that can plausibly contain the incoming wire. This
            # prevents Hough from selecting the deposited layer rings below the weld.
            x0 = max(0, int(ax - 0.55 * w))
            x1 = min(w, int(ax + aw + 90))
            y0 = max(70, int(ay - 0.16 * h))
            y1 = min(h, int(ay + 0.68 * ah))
            if y1 - y0 < 120:
                y1 = min(h, int(ay + ah))

            roi = gray[y0:y1, x0:x1]
            roi_valid = valid_mask[y0:y1, x0:x1]
            if roi.size > 0 and np.count_nonzero(roi_valid) > 0:
                try:
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    roi_eq = clahe.apply(roi)
                except Exception:
                    roi_eq = roi

                edges = cv2.Canny(roi_eq, 45, 130)
                edges = cv2.bitwise_and(edges, roi_valid)
                min_length = max(80, int(self.cfg.wire_min_length_frac * w))
                lines = cv2.HoughLinesP(
                    edges,
                    1,
                    np.pi / 180.0,
                    threshold=60,
                    minLineLength=min_length,
                    maxLineGap=35,
                )

                candidates: List[Tuple[float, int, int, int, int, float, float]] = []
                if lines is not None:
                    target_x = ax + 0.35 * aw
                    target_y = ay + 0.42 * ah
                    for line in lines[:, 0, :]:
                        lx1, ly1, lx2, ly2 = map(int, line)
                        lx1 += x0
                        lx2 += x0
                        ly1 += y0
                        ly2 += y0
                        if lx2 < lx1:
                            lx1, ly1, lx2, ly2 = lx2, ly2, lx1, ly1
                        dx = lx2 - lx1
                        dy = ly2 - ly1
                        if dx < min_length:
                            continue
                        slope = dy / max(dx, 1)
                        if slope < self.cfg.wire_slope_min or slope > self.cfg.wire_slope_max:
                            continue
                        if lx1 > ax + 15:
                            continue
                        # Endpoint must approach the upper/middle bright process region.
                        if lx2 < ax - 35 or lx2 > ax + aw + 75:
                            continue
                        if ly2 < ay - 45 or ly2 > ay + 0.82 * ah:
                            continue

                        length = math.hypot(dx, dy)
                        dist = math.hypot(lx2 - target_x, ly2 - target_y)
                        score = length - 0.90 * dist - 42.0 * abs(slope - 0.29)
                        candidates.append((score, lx1, ly1, lx2, ly2, length, slope))

                if candidates:
                    candidates.sort(reverse=True, key=lambda item: item[0])
                    score, lx1, ly1, lx2, ly2, length, slope = candidates[0]
                    intercept = float(np.median([ly1 - slope * lx1, ly2 - slope * lx2]))
                    contact_x = float(lx2 + self.cfg.contact_forward_px)
                    contact_y = float(slope * contact_x + intercept + self.cfg.contact_down_px)
                    # Keep the contact in the lower half of the bright process zone, but
                    # do not force it to the bottom of the plume.
                    contact_y = max(contact_y, float(ay + 0.52 * ah))
                    contact_x = float(np.clip(contact_x, 0, w - 1))
                    contact_y = float(np.clip(contact_y, 0, h - 1))
                    confidence = float(np.clip(0.55 + 0.45 * min(length / max(0.35 * w, 1), 1.0), 0.0, 1.0))

                    return ContactDetection(
                        found=True,
                        method="wire_hough_arc_constrained",
                        contact_x=contact_x,
                        contact_y=contact_y,
                        confidence=confidence,
                        line_x1=lx1,
                        line_y1=ly1,
                        line_x2=lx2,
                        line_y2=ly2,
                        line_slope=float(slope),
                        line_intercept=float(intercept),
                    )

            # Arc-constrained fallback: place contact in lower arc/halo instead of the
            # brightest upper plume. This is much safer than the old x+0.55*w, y+h+offset.
            contact_x = float(np.clip(ax + 0.55 * aw, 0, w - 1))
            contact_y = float(np.clip(ay + 0.66 * ah, 0, h - 1))
            return ContactDetection(
                found=True,
                method="arc_bbox_lower_contact_fallback",
                contact_x=contact_x,
                contact_y=contact_y,
                confidence=0.50,
            )

        # Multi-geometry fallback for videos where the side wire is not visible or the
        # nozzle/process zone is nearly vertical/centered. This prevents later videos
        # from being marked as FAIL only because the angled-wire Hough detector failed.
        # It is deliberately lower-confidence than true wire detection.
        fallback = self._detect_centered_process_zone_contact(gray, valid_mask)
        if fallback.found:
            return fallback

        return ContactDetection(found=False, method="no_contact", confidence=0.0)

    def _detect_centered_process_zone_contact(self, gray: np.ndarray, valid_mask: np.ndarray) -> ContactDetection:
        """Fallback contact estimate for vertical/centered WAAM geometry.

        It finds a dominant process-zone/halo component and places the contact point
        in the lower portion of that component, avoiding the brightest upper plume.
        This is not as strong as wire-tip detection, so confidence is intentionally
        moderate.
        """
        h, w = gray.shape[:2]
        vals = gray[valid_mask > 0]
        if vals.size < 100:
            return ContactDetection(found=False, method="no_process_zone", confidence=0.0)

        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        # Use a relaxed percentile because some centered-geometry videos have lower
        # contrast than the side-wire videos.
        threshold = int(np.clip(np.percentile(blur[valid_mask > 0], 91.5), 120, 215))
        bright = np.zeros_like(gray, dtype=np.uint8)
        bright[(blur >= threshold) & (valid_mask > 0)] = 255
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

        contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        image_area = max(h * w, 1)
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < 1200 or area > 0.65 * image_area:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if bw < 25 or bh < 25:
                continue
            cx = x + bw / 2.0
            cy = y + bh / 2.0
            # Prefer components in the central process area, not timestamp/watermark or
            # far-edge reflections.
            centrality = 1.0 - min(0.85, abs(cx - w / 2.0) / max(w / 2.0, 1.0))
            height_bonus = min(1.6, max(0.7, bh / max(float(bw), 1.0)))
            lower_bonus = 0.7 + 0.6 * min(1.0, cy / max(h, 1))
            score = area * centrality * height_bonus * lower_bonus
            candidates.append((score, x, y, bw, bh, area))

        if not candidates:
            return ContactDetection(found=False, method="no_process_zone", confidence=0.0)

        _, x, y, bw, bh, area = max(candidates, key=lambda item: item[0])
        # Contact point estimate: lower-middle of the process zone, biased toward the
        # deposited layer region instead of the saturated plume center.
        contact_x = float(np.clip(x + 0.52 * bw, 0, w - 1))
        contact_y = float(np.clip(y + 0.68 * bh, 0, h - 1))
        confidence = float(np.clip(0.32 + 0.25 * min(area / max(0.05 * image_area, 1), 1.0), 0.30, 0.57))

        return ContactDetection(
            found=True,
            method="centered_process_zone_fallback",
            contact_x=contact_x,
            contact_y=contact_y,
            confidence=confidence,
        )

    def _roi_from_contact(self, gray_shape: Tuple[int, int], contact: ContactDetection) -> Tuple[int, int, int, int]:
        h, w = gray_shape[:2]
        if self.cfg.fixed_roi_x >= 0 and self.cfg.fixed_roi_y >= 0 and self.cfg.fixed_roi_w > 0 and self.cfg.fixed_roi_h > 0:
            x0 = int(np.clip(self.cfg.fixed_roi_x, 0, w - 1))
            y0 = int(np.clip(self.cfg.fixed_roi_y, 0, h - 1))
            x1 = int(np.clip(x0 + self.cfg.fixed_roi_w, x0 + 1, w))
            y1 = int(np.clip(y0 + self.cfg.fixed_roi_h, y0 + 1, h))
            return x0, y0, x1, y1

        cx = int(round(contact.contact_x))
        cy = int(round(contact.contact_y))
        x0 = max(0, cx - int(self.cfg.roi_left_px))
        x1 = min(w, cx + int(self.cfg.roi_right_px))
        y0 = max(0, cy - int(self.cfg.roi_up_px))
        y1 = min(h, cy + int(self.cfg.roi_down_px))
        return x0, y0, x1, y1

    def segment(self, frame: np.ndarray) -> SegmentationResult:
        if frame is None:
            raise ValueError("segment() received None frame")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()
        valid_mask = self.valid_region_mask(gray.shape)
        contact = self._detect_wire_contact(gray, valid_mask)

        mask = np.zeros_like(gray, dtype=np.uint8)
        threshold = 0
        component_count = 0
        chosen_area = 0.0

        if not contact.found:
            fallback = self._segment_global_process_pool(gray, valid_mask)
            if fallback is not None:
                return fallback
            return SegmentationResult(mask, valid_mask, threshold, component_count, chosen_area, contact)

        x0, y0, x1, y1 = self._roi_from_contact(gray.shape, contact)
        contact.roi_x = int(x0)
        contact.roi_y = int(y0)
        contact.roi_w = int(x1 - x0)
        contact.roi_h = int(y1 - y0)

        roi = gray[y0:y1, x0:x1]
        roi_valid = valid_mask[y0:y1, x0:x1]
        if roi.size == 0 or np.count_nonzero(roi_valid) == 0:
            return SegmentationResult(mask, valid_mask, threshold, component_count, chosen_area, contact)

        # Only analyze the lower/contact zone. This line is the key difference from v2:
        # rows above the contact point are rejected so the saturated arc column cannot be
        # selected as the weld pool.
        row_mask = np.zeros_like(roi, dtype=np.uint8)
        start = max(0, int(round(contact.contact_y - self.cfg.pool_start_above_contact_px)) - y0)
        row_mask[start:, :] = 255
        row_mask = cv2.bitwise_and(row_mask, roi_valid)

        valid_pixels = roi[row_mask > 0]
        if valid_pixels.size < 100:
            return SegmentationResult(mask, valid_mask, threshold, component_count, chosen_area, contact)

        blur = cv2.GaussianBlur(roi, (5, 5), 0)
        base = int(np.percentile(valid_pixels, self.cfg.pool_threshold_percentile))
        threshold = int(np.clip(base + 5, 60, 220))
        dark_cutoff = int(np.percentile(valid_pixels, self.cfg.pool_dark_exclude_percentile))

        # Medium/bright lower pool + bead boundary edges.
        warm = np.zeros_like(roi, dtype=np.uint8)
        warm[(blur >= threshold) & (row_mask > 0)] = 255

        canny_low = max(20, threshold - 60)
        canny_high = min(255, threshold + 55)
        edges = cv2.Canny(blur, canny_low, canny_high)
        edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 3)), iterations=1)
        edges[row_mask == 0] = 0

        local_mask = cv2.bitwise_or(warm, edges)
        # Remove very dark wire/tool shadows. The contact is often dark, but the bead/pool
        # boundary and surrounding molten metal are not in the darkest tail.
        local_mask[blur < dark_cutoff] = 0
        local_mask[row_mask == 0] = 0

        local_mask = cv2.morphologyEx(local_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 11)))
        local_mask = cv2.morphologyEx(local_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5)))

        num, labels, stats, centroids = cv2.connectedComponentsWithStats(local_mask, 8)
        component_count = max(0, num - 1)
        candidates = []
        roi_area = max(local_mask.size, 1)
        cx = float(contact.contact_x)
        cy = float(contact.contact_y)
        for i in range(1, num):
            lx, ly, lw, lh, area = stats[i]
            if area < self.cfg.min_pool_area_px:
                continue
            if area > self.cfg.max_pool_area_fraction_in_roi * roi_area:
                continue
            ccx, ccy = centroids[i]
            gx = x0 + float(ccx)
            gy = y0 + float(ccy)
            dist = math.hypot((gx - cx) / 1.4, gy - cy)
            expanded_contains_contact = (
                x0 + lx - 60 <= cx <= x0 + lx + lw + 90 and
                y0 + ly - 70 <= cy <= y0 + ly + lh + 90
            )
            contact_bonus = 1.6 if expanded_contains_contact else 0.75
            lower_bonus = 1.0 + 0.45 * max(0.0, gy - cy) / max(float(self.cfg.roi_down_px), 1.0)
            score = (float(area) / (1.0 + dist / 130.0)) * contact_bonus * lower_bonus
            candidates.append((score, i, area))

        if candidates:
            _, chosen_label, chosen_area = max(candidates, key=lambda item: item[0])
            chosen = (labels == chosen_label).astype(np.uint8) * 255
            mask[y0:y1, x0:x1] = chosen

        # Fail-safe: if the contact-guided ROI produced no valid pool, use a
        # global process-zone/pool detector. This prevents whole camera-geometry
        # groups from becoming FAIL only because the wire/contact detector is not
        # visible in that view.
        if np.count_nonzero(mask) == 0:
            fallback = self._segment_global_process_pool(gray, valid_mask)
            if fallback is not None:
                return fallback

        return SegmentationResult(mask, valid_mask, threshold, component_count, float(chosen_area), contact)

    def _segment_global_process_pool(self, gray: np.ndarray, valid_mask: np.ndarray) -> Optional[SegmentationResult]:
        """Find the active weld/pool region without relying on visible wire contact.

        This is the final safety net for vertical/nozzle-on views where the wire
        is hidden or the torch geometry is different. It deliberately searches in
        the central-lower process region and uses local contrast + gradient rather
        than the single brightest blob, so it avoids selecting only the upper arc.
        The returned contact point is the mask centroid, so the inspection can
        continue with moderate confidence instead of producing a detector FAIL.
        """
        h, w = gray.shape[:2]
        if h < 40 or w < 40:
            return None

        search = valid_mask.copy()
        # Central/lower process-zone search. This covers the vertical/nozzle
        # geometry in videos 81-110 while avoiding timestamp, watermark, and the
        # upper nozzle body.
        search[:int(0.43 * h), :] = 0
        search[int(0.90 * h):, :] = 0
        search[:, :int(0.25 * w)] = 0
        search[:, int(0.75 * w):] = 0

        if np.count_nonzero(search) < 500:
            return None

        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            eq = clahe.apply(gray)
        except Exception:
            eq = gray.copy()

        # Local-contrast image: highlights pool/bead boundaries even when the
        # absolute brightness is low.
        background = cv2.GaussianBlur(eq, (0, 0), sigmaX=35, sigmaY=35)
        local_contrast = cv2.subtract(eq, background)

        blur = cv2.GaussianBlur(eq, (5, 5), 0)
        sx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.convertScaleAbs(cv2.magnitude(sx, sy))

        grad_vals = grad[search > 0]
        local_vals = local_contrast[search > 0]
        if grad_vals.size < 100 or local_vals.size < 100:
            return None

        grad_thr = int(np.percentile(grad_vals, 90))
        local_thr = int(np.percentile(local_vals, 86))

        edge_mask = np.zeros_like(gray, dtype=np.uint8)
        edge_mask[(grad >= grad_thr) & (search > 0)] = 255
        contrast_mask = np.zeros_like(gray, dtype=np.uint8)
        contrast_mask[(local_contrast >= local_thr) & (search > 0)] = 255

        candidate_mask = cv2.bitwise_or(edge_mask, contrast_mask)
        candidate_mask = cv2.morphologyEx(
            candidate_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 17)),
        )
        candidate_mask = cv2.morphologyEx(
            candidate_mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5)),
        )
        # Re-apply the search mask after morphology so components cannot grow into
        # side reflections or lower unrelated structures.
        candidate_mask[search == 0] = 0

        num, labels, stats, centroids = cv2.connectedComponentsWithStats(candidate_mask, 8)
        if num <= 1:
            return None

        candidates: List[Tuple[float, int, int, int, int, int, int, float, float]] = []
        image_area = max(h * w, 1)
        for i in range(1, num):
            x, y, bw, bh, area = stats[i]
            if area < self.cfg.min_pool_area_px:
                continue
            if area > 0.25 * image_area:
                continue
            if bw < 25 or bh < 15:
                continue
            cx, cy = centroids[i]
            if cy < 0.50 * h:
                continue
            ratio = float(bw) / max(float(bh), 1.0)
            if ratio < 0.25 or ratio > 7.0:
                continue

            centrality = 1.0 - min(0.90, abs(float(cx) - w / 2.0) / max(w / 2.0, 1.0))
            lower_bonus = 0.50 + 2.25 * min(1.0, max(0.0, (float(cy) - 0.50 * h) / max(0.28 * h, 1.0)))
            y_band = math.exp(-((float(cy) - 0.67 * h) / max(0.28 * h, 1.0)) ** 2)
            shape_bonus = 1.0 if 0.45 <= ratio <= 5.0 else 0.65
            top_touch_penalty = 0.60 if y <= int(0.43 * h) + 3 and cy < 0.62 * h else 1.0

            # Sub-linear area keeps a huge nozzle/plume component from beating a
            # smaller but lower pool/bead component.
            score = (float(area) ** 0.86) * (0.35 + centrality) * (0.45 + y_band) * lower_bonus * shape_bonus * top_touch_penalty
            candidates.append((score, i, int(x), int(y), int(bw), int(bh), int(area), float(cx), float(cy)))

        if not candidates:
            return None

        _, chosen_label, x, y, bw, bh, area, cx, cy = max(candidates, key=lambda item: item[0])
        mask = (labels == chosen_label).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 9)))
        mask[search == 0] = 0

        # Refine contact/ROI from the final mask.
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(c))
        if area < self.cfg.min_pool_area_px:
            return None
        x, y, bw, bh = cv2.boundingRect(c)
        m = cv2.moments(c)
        if m["m00"] > 0:
            cx = float(m["m10"] / m["m00"])
            cy = float(m["m01"] / m["m00"])
        else:
            cx = x + bw / 2.0
            cy = y + bh / 2.0

        contact = ContactDetection(
            found=True,
            method="global_visual_pool_fallback",
            contact_x=float(np.clip(cx, 0, w - 1)),
            contact_y=float(np.clip(cy, 0, h - 1)),
            confidence=0.62,
            roi_x=int(x),
            roi_y=int(y),
            roi_w=int(bw),
            roi_h=int(bh),
        )

        return SegmentationResult(
            mask=mask,
            valid_mask=valid_mask,
            threshold=int(max(grad_thr, local_thr)),
            component_count=max(0, num - 1),
            chosen_area_px=float(area),
            contact=contact,
        )


class FeatureExtractor:
    def __init__(self, config: WAAMConfig) -> None:
        self.cfg = config

    def extract(self, frame: np.ndarray, seg: SegmentationResult) -> FeatureSet:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()
        mask = seg.mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return FeatureSet(active=False)

        c = max(contours, key=cv2.contourArea)
        area_px = float(cv2.contourArea(c))
        if area_px < self.cfg.min_pool_area_px:
            return FeatureSet(active=False, area_px=area_px)

        x, y, w, h = cv2.boundingRect(c)
        moments = cv2.moments(c)
        if moments["m00"] > 0:
            cx = float(moments["m10"] / moments["m00"])
            cy = float(moments["m01"] / moments["m00"])
        else:
            cx = x + w / 2.0
            cy = y + h / 2.0

        perimeter = float(cv2.arcLength(c, True))
        hull = cv2.convexHull(c)
        hull_area = float(cv2.contourArea(hull))
        solidity = area_px / hull_area if hull_area > 1e-6 else 0.0
        circularity = (4.0 * math.pi * area_px / (perimeter * perimeter)) if perimeter > 1e-6 else 0.0

        # Use row-width percentiles instead of bbox width. This avoids reporting the
        # entire saturated arc width and follows layer/bead width around the contact zone.
        rows = mask[y:y + h, x:x + w] > 0
        row_counts = np.sum(rows, axis=1).astype(float)
        nonzero_rows = row_counts[row_counts > 0]
        width_px = float(np.percentile(nonzero_rows, 90)) if nonzero_rows.size else float(w)

        contact_width_px = width_px
        if seg.contact.found:
            contact_y = int(round(seg.contact.contact_y))
            yy0 = max(0, contact_y - 10)
            yy1 = min(mask.shape[0], contact_y + 55)
            contact_rows = np.sum(mask[yy0:yy1, :] > 0, axis=1).astype(float)
            contact_rows = contact_rows[contact_rows > 0]
            if contact_rows.size:
                contact_width_px = float(np.percentile(contact_rows, 85))

        pixels = gray[mask > 0]
        mean_intensity = float(np.mean(pixels)) if pixels.size else 0.0
        max_intensity = int(np.max(pixels)) if pixels.size else 0
        saturation_ratio = float(np.count_nonzero(pixels >= 250) / pixels.size) if pixels.size else 0.0
        roi_area = max(seg.contact.roi_w * seg.contact.roi_h, 1)
        coverage_in_roi = float(np.count_nonzero(mask) / roi_area)

        # Distance from contact point to detected pool/bead mask.
        contact_dist = 9999.0
        if seg.contact.found:
            contact_x = int(round(seg.contact.contact_x))
            contact_y = int(round(seg.contact.contact_y))
            ys, xs = np.where(mask > 0)
            if xs.size:
                # Compute exact min distance for active pixels. This is fine for ~31k frames.
                dx = xs.astype(float) - float(contact_x)
                dy = ys.astype(float) - float(contact_y)
                contact_dist = float(np.sqrt(np.min(dx * dx + dy * dy)))

        mm = self.cfg.mm_per_pixel
        return FeatureSet(
            active=True,
            area_px=area_px,
            area_mm2=area_px * mm * mm,
            width_px=width_px,
            width_mm=width_px * mm,
            bbox_width_px=float(w),
            bbox_height_px=float(h),
            height_mm=float(h) * mm,
            contact_width_px=contact_width_px,
            contact_width_mm=contact_width_px * mm,
            centroid_x=cx,
            centroid_y=cy,
            bbox_x=int(x),
            bbox_y=int(y),
            bbox_w=int(w),
            bbox_h=int(h),
            aspect_ratio=(float(w) / float(h)) if h > 0 else 0.0,
            solidity=solidity,
            circularity=circularity,
            coverage_in_roi=coverage_in_roi,
            mean_intensity=mean_intensity,
            max_intensity=max_intensity,
            saturation_ratio=saturation_ratio,
            contact_to_pool_distance_px=contact_dist,
        )


# =============================================================================
# Inspector
# =============================================================================

class WAAMInspector:
    def __init__(self, config: WAAMConfig, baseline: Optional[RobustBaseline] = None) -> None:
        self.cfg = config
        self.segmenter = ContactGuidedSegmenter(config)
        self.extractor = FeatureExtractor(config)
        self.baseline = baseline or RobustBaseline()
        self.recent_widths: deque = deque(maxlen=config.rolling_window)

    def reset_temporal_state(self) -> None:
        self.recent_widths.clear()

    def inspect(self, frame: np.ndarray, video_id: str, frame_number: int, timestamp_sec: float, source: str) -> Tuple[InspectionResult, SegmentationResult]:
        seg = self.segmenter.segment(frame)
        features = self.extractor.extract(frame, seg)
        confidence = self._confidence(features, seg)
        layer1 = self._layer1_checks(features, seg, confidence)
        layer2, z_width, z_area, rolling_delta = self._layer2_checks(features)
        layer3, spatter_count, dark_components, dark_ratio = self._layer3_checks(frame, seg, features)
        verdict = self._make_verdict(layer1, layer2, layer3, confidence)

        if features.active and features.width_mm > 0:
            self.recent_widths.append(features.width_mm)

        c = seg.contact
        result = InspectionResult(
            video_id=str(video_id),
            frame_number=int(frame_number),
            timestamp_sec=float(timestamp_sec),
            source=str(source),
            verdict=verdict,
            confidence=float(confidence),
            active=bool(features.active),
            detection_method=str(c.method),
            contact_x=float(c.contact_x),
            contact_y=float(c.contact_y),
            contact_confidence=float(c.confidence),
            line_x1=int(c.line_x1),
            line_y1=int(c.line_y1),
            line_x2=int(c.line_x2),
            line_y2=int(c.line_y2),
            roi_x=int(c.roi_x),
            roi_y=int(c.roi_y),
            roi_w=int(c.roi_w),
            roi_h=int(c.roi_h),
            threshold=int(seg.threshold),
            area_px=float(features.area_px),
            area_mm2=float(features.area_mm2),
            width_px=float(features.width_px),
            width_mm=float(features.width_mm),
            contact_width_mm=float(features.contact_width_mm),
            height_mm=float(features.height_mm),
            centroid_x=float(features.centroid_x),
            centroid_y=float(features.centroid_y),
            bbox_x=int(features.bbox_x),
            bbox_y=int(features.bbox_y),
            bbox_w=int(features.bbox_w),
            bbox_h=int(features.bbox_h),
            aspect_ratio=float(features.aspect_ratio),
            solidity=float(features.solidity),
            circularity=float(features.circularity),
            coverage_in_roi=float(features.coverage_in_roi),
            saturation_ratio=float(features.saturation_ratio),
            contact_to_pool_distance_px=float(features.contact_to_pool_distance_px),
            width_z_score=float(z_width),
            area_z_score=float(z_area),
            rolling_width_delta_mm=float(rolling_delta),
            spatter_count=int(spatter_count),
            dark_component_count=int(dark_components),
            dark_ratio=float(dark_ratio),
            layer1_defects=layer1,
            layer2_anomalies=layer2,
            layer3_defects=layer3,
        )
        return result, seg

    def _confidence(self, f: FeatureSet, seg: SegmentationResult) -> float:
        if not seg.contact.found:
            return 0.0
        if not f.active:
            return min(0.20, seg.contact.confidence * 0.25)

        area_score = min(1.0, f.area_px / max(self.cfg.min_pool_area_px * 5, 1))
        contact_score = 1.0 - min(1.0, f.contact_to_pool_distance_px / max(self.cfg.max_contact_to_pool_distance_px, 1.0))
        shape_score = 1.0
        if f.solidity < 0.35:
            shape_score *= 0.6
        if f.bbox_h <= 0 or f.bbox_w <= 0:
            shape_score *= 0.2
        coverage_score = 1.0
        if f.coverage_in_roi < 0.005:
            coverage_score = f.coverage_in_roi / 0.005
        elif f.coverage_in_roi > 0.80:
            coverage_score = max(0.2, 1.0 - (f.coverage_in_roi - 0.80) / 0.20)

        return float(np.clip(
            0.30 * seg.contact.confidence +
            0.25 * area_score +
            0.25 * contact_score +
            0.10 * shape_score +
            0.10 * coverage_score,
            0.0,
            1.0,
        ))

    def _layer1_checks(self, f: FeatureSet, seg: SegmentationResult, confidence: float) -> List[str]:
        defects: List[str] = []
        if not seg.contact.found:
            defects.append("NO_WIRE_CONTACT_FOUND")
            return defects
        if not f.active or f.area_mm2 < self.cfg.min_area_mm2:
            defects.append("NO_POOL_AT_CONTACT")
            return defects
        if f.contact_to_pool_distance_px > self.cfg.max_contact_to_pool_distance_px:
            defects.append("POOL_NOT_ALIGNED_WITH_WIRE_CONTACT")
        if f.width_mm < self.cfg.min_width_mm:
            defects.append("UNDERFILL_NARROW_BEAD")
        if f.width_mm > self.cfg.max_width_mm:
            defects.append("EXCESSIVE_BEAD_WIDTH_OR_OVERHEATING")
        if f.area_mm2 > self.cfg.max_area_mm2:
            defects.append("EXCESSIVE_POOL_AREA")
        if f.aspect_ratio > 7.0 or f.aspect_ratio < 0.05:
            defects.append("IRREGULAR_POOL_ASPECT_RATIO")
        if confidence < self.cfg.min_confidence_fail:
            defects.append("LOW_SEGMENTATION_CONFIDENCE")
        return defects

    def _layer2_checks(self, f: FeatureSet) -> Tuple[List[str], float, float, float]:
        anomalies: List[str] = []
        if not f.active:
            return anomalies, 0.0, 0.0, 0.0

        z_w = self.baseline.z_width(f.width_mm)
        z_a = self.baseline.z_area(f.area_mm2)

        if self.baseline.is_trained:
            if abs(z_w) >= self.cfg.z_limit_fail:
                anomalies.append("WIDTH_STATISTICAL_OUTLIER_FAIL")
            elif abs(z_w) >= self.cfg.z_limit_warning:
                anomalies.append("WIDTH_STATISTICAL_OUTLIER_WARNING")
            if abs(z_a) >= self.cfg.z_limit_fail:
                anomalies.append("AREA_STATISTICAL_OUTLIER_FAIL")
            elif abs(z_a) >= self.cfg.z_limit_warning:
                anomalies.append("AREA_STATISTICAL_OUTLIER_WARNING")

        rolling_delta = 0.0
        if len(self.recent_widths) >= max(5, min(10, self.cfg.rolling_window)):
            recent_median = float(np.median(np.asarray(self.recent_widths, dtype=float)))
            rolling_delta = abs(f.width_mm - recent_median)
            limit = max(self.cfg.sudden_change_mm, self.cfg.sudden_change_fraction * max(recent_median, 1e-6))
            if rolling_delta > limit:
                anomalies.append("SUDDEN_WIDTH_CHANGE")
        return anomalies, z_w, z_a, rolling_delta

    def _layer3_checks(self, frame: np.ndarray, seg: SegmentationResult, f: FeatureSet) -> Tuple[List[str], int, int, float]:
        defects: List[str] = []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()
        if not f.active or np.count_nonzero(seg.mask) == 0:
            return defects, 0, 0, 0.0

        # Spatter proxy: small bright components outside the contact ROI/pool.
        high_threshold = max(int(seg.threshold) + 45, 210)
        candidate = np.zeros_like(gray, dtype=np.uint8)
        pool_dilated = cv2.dilate(seg.mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
        candidate[(gray >= high_threshold) & (seg.valid_mask > 0) & (pool_dilated == 0)] = 255
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        spatter_count = 0
        for c in contours:
            area = cv2.contourArea(c)
            x, y, w, h = cv2.boundingRect(c)
            if self.cfg.spatter_min_area_px <= area <= self.cfg.spatter_max_area_px and w <= 80 and h <= 80:
                spatter_count += 1
        if spatter_count >= self.cfg.spatter_warning_count:
            defects.append("SPATTER")

        # Dark inclusion proxy inside the selected contact pool/bead mask.
        inner = cv2.erode(seg.mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        pool_pixels = gray[inner > 0]
        dark_ratio = 0.0
        dark_component_count = 0
        if pool_pixels.size > 200:
            low = min(130, int(np.percentile(pool_pixels, 8)))
            dark = np.zeros_like(gray, dtype=np.uint8)
            dark[(gray <= low) & (inner > 0)] = 255
            dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            dark_ratio = float(np.count_nonzero(dark) / max(np.count_nonzero(inner), 1))
            dark_contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for dc in dark_contours:
                if 6 <= cv2.contourArea(dc) <= 1000:
                    dark_component_count += 1
            if dark_ratio >= self.cfg.porosity_dark_ratio_warning and dark_component_count >= self.cfg.porosity_component_warning:
                defects.append("POROSITY_OR_DARK_INCLUSIONS")

        if f.solidity > 0 and f.solidity < self.cfg.low_solidity_warning:
            defects.append("IRREGULAR_POOL_BOUNDARY")
        return defects, spatter_count, dark_component_count, dark_ratio

    def _make_verdict(self, layer1: List[str], layer2: List[str], layer3: List[str], confidence: float) -> str:
        # Hard FAIL should mean a likely manufacturing defect, not merely that one
        # detector was uncertain. Detector failures and low confidence are reported
        # as WARNING/manual-review conditions so entire camera-geometry groups are
        # not falsely failed.
        fail_tokens = {
            "POOL_NOT_ALIGNED_WITH_WIRE_CONTACT",
            "EXCESSIVE_BEAD_WIDTH_OR_OVERHEATING",
            "EXCESSIVE_POOL_AREA",
            "WIDTH_STATISTICAL_OUTLIER_FAIL",
            "AREA_STATISTICAL_OUTLIER_FAIL",
        }
        all_tokens = set(layer1) | set(layer2) | set(layer3)
        if all_tokens & fail_tokens:
            return "WARNING" if self.cfg.no_hard_fail else "FAIL"
        if confidence < self.cfg.min_confidence_warning:
            return "WARNING"
        if layer1 or layer2 or layer3:
            return "WARNING"
        return "PASS"


# =============================================================================
# Overlay rendering
# =============================================================================

def draw_overlay(frame: np.ndarray, result: InspectionResult, mask: np.ndarray) -> np.ndarray:
    out = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()

    # ROI: green rectangle.
    if result.roi_w > 0 and result.roi_h > 0:
        cv2.rectangle(out, (result.roi_x, result.roi_y), (result.roi_x + result.roi_w, result.roi_y + result.roi_h), (0, 255, 0), 2)

    # Wire line: yellow. Contact point: magenta cross.
    if result.line_x2 > 0 or result.line_y2 > 0:
        cv2.line(out, (result.line_x1, result.line_y1), (result.line_x2, result.line_y2), (0, 255, 255), 3)
    if result.contact_x > 0 or result.contact_y > 0:
        cv2.drawMarker(out, (int(round(result.contact_x)), int(round(result.contact_y))), (255, 0, 255), cv2.MARKER_CROSS, 28, 3)

    # Contact-guided pool/bead mask: red contour. This is the mask used for inspection.
    if np.count_nonzero(mask) > 0:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (0, 0, 255), 2)

    # Bbox/centroid of selected contact pool: blue center, cyan bbox.
    if result.bbox_w > 0 and result.bbox_h > 0:
        cv2.rectangle(out, (result.bbox_x, result.bbox_y), (result.bbox_x + result.bbox_w, result.bbox_y + result.bbox_h), (255, 255, 0), 1)
        cv2.circle(out, (int(result.centroid_x), int(result.centroid_y)), 5, (255, 0, 0), -1)

    verdict_color = (0, 200, 0) if result.verdict == "PASS" else ((0, 165, 255) if result.verdict == "WARNING" else (0, 0, 255))
    text_lines = [
        f"{result.video_id} frame {result.frame_number}  {result.timestamp_sec:.2f}s",
        f"{result.verdict}  conf={result.confidence:.2f}  method={result.detection_method}",
        f"contact=({result.contact_x:.0f},{result.contact_y:.0f})  dist={result.contact_to_pool_distance_px:.1f}px",
        f"width={result.width_mm:.2f}mm  area={result.area_mm2:.1f}mm2  spatter={result.spatter_count}",
    ]
    if result.layer1_defects or result.layer2_anomalies or result.layer3_defects:
        defects = result.layer1_defects + result.layer2_anomalies + result.layer3_defects
        text_lines.append("; ".join(defects[:3]))

    x0, y0 = 12, 85
    for i, line in enumerate(text_lines):
        y = y0 + i * 26
        cv2.putText(out, line, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        color = verdict_color if i == 1 else (255, 255, 255)
        cv2.putText(out, line, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    return out


# =============================================================================
# Frame/video iteration
# =============================================================================

def iter_frames_from_paths(paths: Sequence[Path], sample_every: int, fps: float) -> Iterator[Tuple[int, float, np.ndarray, str]]:
    sample_every = max(1, int(sample_every))
    for index, path in enumerate(paths):
        if index % sample_every != 0:
            continue
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            print(f"WARNING: could not read frame: {path}")
            continue
        frame_num = extract_frame_number_from_path(path)
        if frame_num is None:
            frame_num = index
        timestamp = frame_num / fps if fps > 0 else index
        yield int(frame_num), float(timestamp), frame, str(path)


def iter_frames_from_video(video_path: Path, sample_every: int) -> Iterator[Tuple[int, float, np.ndarray, str]]:
    sample_every = max(1, int(sample_every))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"WARNING: could not open video: {video_path}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0 or not np.isfinite(fps):
        fps = 25.0
    frame_num = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_num % sample_every == 0:
            timestamp = frame_num / fps
            yield int(frame_num), float(timestamp), frame, str(video_path)
        frame_num += 1
    cap.release()


# =============================================================================
# Baseline training helpers
# =============================================================================

def learn_baseline_from_samples(samples_dir: str, config: WAAMConfig) -> RobustBaseline:
    root = Path(samples_dir).expanduser().resolve()
    baseline = RobustBaseline()
    if not root.exists():
        print(f"WARNING: good-samples directory does not exist: {root}")
        return baseline
    sample_paths = sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in image_extensions()], key=natural_sort_key)
    if len(sample_paths) < 10:
        print(f"WARNING: only {len(sample_paths)} good-sample images found; need at least 10")
        return baseline
    inspector = WAAMInspector(config)
    features: List[FeatureSet] = []
    for path in sample_paths:
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        seg = inspector.segmenter.segment(frame)
        feat = inspector.extractor.extract(frame, seg)
        if feat.active:
            features.append(feat)
    if len(features) >= 10:
        baseline.train_from_features(features)
        print(
            f"Baseline trained from {baseline.training_count} samples: "
            f"width={baseline.width_center:.2f}+/-{baseline.width_scale:.2f} mm, "
            f"area={baseline.area_center:.1f}+/-{baseline.area_scale:.1f} mm2"
        )
    else:
        print(f"WARNING: only {len(features)} valid contact-pool features extracted from good samples")
    return baseline


# =============================================================================
# Worker processing
# =============================================================================

def config_to_dict(cfg: WAAMConfig) -> Dict:
    return asdict(cfg)


def config_from_dict(data: Dict) -> WAAMConfig:
    return WAAMConfig(**data)


def baseline_from_dict(data: Optional[Dict]) -> RobustBaseline:
    b = RobustBaseline()
    if data:
        b.is_trained = bool(data.get("is_trained", False))
        b.width_center = float(data.get("width_center_mm", 0.0))
        b.width_scale = float(data.get("width_scale_mm", 1.0))
        b.area_center = float(data.get("area_center_mm2", 0.0))
        b.area_scale = float(data.get("area_scale_mm2", 1.0))
        b.training_count = int(data.get("training_count", 0))
    return b


def process_frame_group_worker(args_tuple) -> Tuple[str, List[Dict], VideoSummary, List[Tuple[int, np.ndarray]]]:
    video_id, path_strings, sample_every, cfg_dict, baseline_dict, save_overlay, overlay_limit = args_tuple
    cfg = config_from_dict(cfg_dict)
    baseline = baseline_from_dict(baseline_dict)
    inspector = WAAMInspector(cfg, baseline)
    paths = [Path(p) for p in path_strings]
    results: List[InspectionResult] = []
    overlays: List[Tuple[int, np.ndarray]] = []
    overlay_count = 0
    for frame_num, timestamp, frame, source in iter_frames_from_paths(paths, sample_every, cfg.fps):
        result, seg = inspector.inspect(frame, str(video_id), frame_num, timestamp, source)
        results.append(result)
        if save_overlay and overlay_count < overlay_limit:
            overlay = draw_overlay(frame, result, seg.mask)
            overlays.append((frame_num, overlay))
            overlay_count += 1
    summary = summarize_video(str(video_id), "frames", results)
    return str(video_id), [asdict(r) for r in results], summary, overlays


def process_video_file_worker(args_tuple) -> Tuple[str, List[Dict], VideoSummary, List[Tuple[int, np.ndarray]]]:
    video_path_str, sample_every, cfg_dict, baseline_dict, save_overlay, overlay_limit = args_tuple
    cfg = config_from_dict(cfg_dict)
    baseline = baseline_from_dict(baseline_dict)
    inspector = WAAMInspector(cfg, baseline)
    video_path = Path(video_path_str)
    video_id = video_id_from_video_file(video_path)
    results: List[InspectionResult] = []
    overlays: List[Tuple[int, np.ndarray]] = []
    overlay_count = 0
    for frame_num, timestamp, frame, source in iter_frames_from_video(video_path, sample_every):
        result, seg = inspector.inspect(frame, str(video_id), frame_num, timestamp, source)
        results.append(result)
        if save_overlay and overlay_count < overlay_limit:
            overlay = draw_overlay(frame, result, seg.mask)
            overlays.append((frame_num, overlay))
            overlay_count += 1
    summary = summarize_video(str(video_id), "video", results)
    return str(video_id), [asdict(r) for r in results], summary, overlays


# =============================================================================
# Summary, CSV, report
# =============================================================================

def summarize_video(video_id: str, source_type: str, results: Sequence[InspectionResult]) -> VideoSummary:
    total = len(results)
    if total == 0:
        return VideoSummary(video_id, source_type, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, {})
    pass_count = sum(1 for r in results if r.verdict == "PASS")
    warning_count = sum(1 for r in results if r.verdict == "WARNING")
    fail_count = sum(1 for r in results if r.verdict == "FAIL")
    active_frames = sum(1 for r in results if r.active)
    widths = [r.width_mm for r in results if r.active and r.width_mm > 0]
    areas = [r.area_mm2 for r in results if r.active and r.area_mm2 > 0]
    defects = Counter()
    for r in results:
        defects.update(r.layer1_defects)
        defects.update(r.layer2_anomalies)
        defects.update(r.layer3_defects)
    active_segments = 0
    was_active = False
    for r in results:
        if r.active and not was_active:
            active_segments += 1
        was_active = r.active
    return VideoSummary(
        video_id=video_id,
        source_type=source_type,
        frames_processed=total,
        active_frames=active_frames,
        pass_count=pass_count,
        warning_count=warning_count,
        fail_count=fail_count,
        pass_rate_percent=(pass_count / total * 100.0) if total else 0.0,
        mean_width_mm=float(np.mean(widths)) if widths else 0.0,
        std_width_mm=float(np.std(widths)) if widths else 0.0,
        mean_area_mm2=float(np.mean(areas)) if areas else 0.0,
        estimated_active_segments=active_segments,
        first_timestamp_sec=float(results[0].timestamp_sec),
        last_timestamp_sec=float(results[-1].timestamp_sec),
        top_defects=dict(defects.most_common(8)),
    )


def dict_results_to_objects(data: List[Dict]) -> List[InspectionResult]:
    return [InspectionResult(**d) for d in data]


def write_csv_outputs(output_dir: Path, all_results: Dict[str, List[Dict]], summaries: Dict[str, VideoSummary]) -> None:
    all_csv = output_dir / "all_frame_results.csv"
    rows = []
    for video_id in sorted(all_results.keys(), key=natural_sort_key):
        rows.extend(all_results[video_id])
    if rows:
        fieldnames = list(rows[0].keys())
        with all_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
    else:
        with all_csv.open("w", newline="", encoding="utf-8") as f:
            f.write("no_results\n")

    summary_csv = output_dir / "video_summary.csv"
    summary_rows = [asdict(summaries[k]) for k in sorted(summaries.keys(), key=natural_sort_key)]
    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in summary_rows:
                row = dict(row)
                row["top_defects"] = json.dumps(row["top_defects"])
                writer.writerow(row)


def create_summary_report(all_results: Dict[str, List[Dict]], summaries: Dict[str, VideoSummary], output_dir: Path, config: WAAMConfig) -> None:
    reports_dir = ensure_dir(output_dir / "reports")
    all_objects: List[InspectionResult] = []
    for video_id in sorted(all_results.keys(), key=natural_sort_key):
        all_objects.extend(dict_results_to_objects(all_results[video_id]))

    if not all_objects:
        report_path = reports_dir / "final_report.html"
        report_path.write_text("<html><body><h1>WAAM Inspection Report</h1><p>No frames were processed.</p></body></html>", encoding="utf-8")
        print(f"Empty report written: {report_path}")
        return

    verdict_counts = Counter(r.verdict for r in all_objects)
    widths = [r.width_mm for r in all_objects if r.active and r.width_mm > 0]
    areas = [r.area_mm2 for r in all_objects if r.active and r.area_mm2 > 0]
    contact_dists = [r.contact_to_pool_distance_px for r in all_objects if r.active and r.contact_to_pool_distance_px < 9999]
    defects = Counter()
    for r in all_objects:
        defects.update(r.layer1_defects)
        defects.update(r.layer2_anomalies)
        defects.update(r.layer3_defects)

    # Dashboard
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("WAAM Contact-Guided Inspection Summary", fontsize=16, fontweight="bold")

    labels = [k for k in ["PASS", "WARNING", "FAIL"] if verdict_counts.get(k, 0) > 0]
    values = [verdict_counts[k] for k in labels]
    if values:
        axes[0, 0].pie(values, labels=labels, autopct="%1.1f%%", startangle=90)
    axes[0, 0].set_title("Verdict distribution")

    if widths:
        axes[0, 1].hist(widths, bins=40, alpha=0.75, edgecolor="black")
        axes[0, 1].axvline(np.mean(widths), linestyle="--", label=f"Mean {np.mean(widths):.2f} mm")
        axes[0, 1].legend()
    axes[0, 1].set_xlabel("Contact-pool/bead width (mm)")
    axes[0, 1].set_ylabel("Frames")
    axes[0, 1].set_title("Width distribution")

    ordered_ids = sorted(summaries.keys(), key=natural_sort_key)
    shown_ids = ordered_ids[:30]
    pass_rates = [summaries[vid].pass_rate_percent for vid in shown_ids]
    if shown_ids:
        axes[1, 0].bar(range(len(shown_ids)), pass_rates, alpha=0.75)
        axes[1, 0].set_xticks(range(len(shown_ids)))
        axes[1, 0].set_xticklabels(shown_ids, rotation=45, ha="right")
    axes[1, 0].set_ylabel("Pass rate (%)")
    axes[1, 0].set_title("Per-video pass rate (first 30 videos)")

    if defects:
        top = defects.most_common(10)
        axes[1, 1].barh([x[0] for x in reversed(top)], [x[1] for x in reversed(top)], alpha=0.75)
    axes[1, 1].set_xlabel("Occurrences")
    axes[1, 1].set_title("Top defect/anomaly flags")

    plt.tight_layout()
    dashboard_path = reports_dir / "summary_dashboard.png"
    plt.savefig(dashboard_path, dpi=180, bbox_inches="tight")
    plt.close()

    # Width trend
    trend_path = reports_dir / "width_trend.png"
    xs = list(range(len(all_objects)))
    ys = [r.width_mm if r.active else np.nan for r in all_objects]
    plt.figure(figsize=(14, 5))
    plt.plot(xs, ys, linewidth=1)
    plt.xlabel("Processed frame index")
    plt.ylabel("Contact-pool/bead width (mm)")
    plt.title("WAAM contact-pool width trend")
    plt.tight_layout()
    plt.savefig(trend_path, dpi=180, bbox_inches="tight")
    plt.close()

    total = len(all_objects)
    active = sum(1 for r in all_objects if r.active)
    pass_pct = verdict_counts.get("PASS", 0) / total * 100.0
    warn_pct = verdict_counts.get("WARNING", 0) / total * 100.0
    fail_pct = verdict_counts.get("FAIL", 0) / total * 100.0
    mean_width = float(np.mean(widths)) if widths else 0.0
    std_width = float(np.std(widths)) if widths else 0.0
    mean_area = float(np.mean(areas)) if areas else 0.0
    mean_dist = float(np.mean(contact_dists)) if contact_dists else 0.0

    html_rows = []
    for video_id in sorted(summaries.keys(), key=natural_sort_key):
        s = summaries[video_id]
        html_rows.append(
            f"<tr><td>{video_id}</td><td>{s.frames_processed}</td><td>{s.active_frames}</td>"
            f"<td class='pass'>{s.pass_count}</td><td class='warning'>{s.warning_count}</td>"
            f"<td class='fail'>{s.fail_count}</td><td>{s.pass_rate_percent:.1f}%</td>"
            f"<td>{s.mean_width_mm:.2f}</td><td>{s.mean_area_mm2:.1f}</td>"
            f"<td>{json.dumps(s.top_defects)}</td></tr>"
        )

    report_path = reports_dir / "final_report.html"
    html = f"""
    <html>
    <head>
        <title>WAAM Contact-Guided Inspection Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 36px; color: #222; }}
            h1, h2 {{ color: #222; }}
            table {{ border-collapse: collapse; width: 100%; margin: 18px 0; font-size: 14px; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; vertical-align: top; }}
            th {{ background-color: #333; color: white; }}
            .pass {{ color: green; font-weight: bold; }}
            .warning {{ color: #b36b00; font-weight: bold; }}
            .fail {{ color: red; font-weight: bold; }}
            .note {{ background: #f5f5f5; padding: 12px; border-left: 4px solid #777; }}
        </style>
    </head>
    <body>
        <h1>WAAM Contact-Guided Inspection Report</h1>
        <p><strong>Total videos/groups:</strong> {len(summaries)}</p>
        <p><strong>Total frames processed:</strong> {total:,}</p>
        <p><strong>Active frames:</strong> {active:,}</p>
        <p><strong>Detection target:</strong> welding wire contact zone and deposited bead/pool below the saturated arc.</p>
        <div class="note">
            This v3 processor intentionally ignores the upper saturated arc as the primary inspection target.
            The overlay uses a magenta cross for the estimated weld contact point, a green rectangle for the contact ROI,
            and a red contour for the pool/bead mask used for measurements.
        </div>

        <h2>Executive Summary</h2>
        <table>
            <tr><th>Metric</th><th>Value</th></tr>
            <tr><td>PASS</td><td class="pass">{verdict_counts.get('PASS', 0):,} ({pass_pct:.1f}%)</td></tr>
            <tr><td>WARNING</td><td class="warning">{verdict_counts.get('WARNING', 0):,} ({warn_pct:.1f}%)</td></tr>
            <tr><td>FAIL</td><td class="fail">{verdict_counts.get('FAIL', 0):,} ({fail_pct:.1f}%)</td></tr>
            <tr><td>Mean contact-pool/bead width</td><td>{mean_width:.2f} +/- {std_width:.2f} mm</td></tr>
            <tr><td>Mean contact-pool/bead area</td><td>{mean_area:.1f} mm2</td></tr>
            <tr><td>Mean contact-to-pool distance</td><td>{mean_dist:.1f} px</td></tr>
            <tr><td>mm per pixel</td><td>{config.mm_per_pixel:.5f}</td></tr>
            <tr><td>Contact forward/down offsets</td><td>{config.contact_forward_px}px / {config.contact_down_px}px</td></tr>
        </table>

        <h2>Dashboard</h2>
        <img src="summary_dashboard.png" width="100%">
        <h2>Width Trend</h2>
        <img src="width_trend.png" width="100%">

        <h2>Per-video Statistics</h2>
        <table>
            <tr>
                <th>Video ID</th><th>Frames</th><th>Active</th><th>PASS</th><th>WARNING</th><th>FAIL</th>
                <th>Pass Rate</th><th>Mean Width mm</th><th>Mean Area mm2</th><th>Top Defects</th>
            </tr>
            {''.join(html_rows)}
        </table>
    </body>
    </html>
    """
    report_path.write_text(html, encoding="utf-8")
    print(f"Report written: {report_path}")
    print(f"Dashboard written: {dashboard_path}")


# =============================================================================
# Main pipeline
# =============================================================================

def save_overlays(output_dir: Path, video_id: str, overlays: List[Tuple[int, np.ndarray]], results: List[Dict]) -> None:
    if not overlays:
        return
    out_dir = ensure_dir(output_dir / "overlays" / f"video_{video_id}")
    verdict_by_frame = {int(r["frame_number"]): r["verdict"] for r in results}
    for frame_num, overlay in overlays:
        verdict = verdict_by_frame.get(int(frame_num), "NA")
        out_path = out_dir / f"frame_{int(frame_num):06d}_{verdict}.png"
        cv2.imwrite(str(out_path), overlay)


def run_parallel_jobs(jobs: List[Tuple], worker_fn, workers: int, description: str):
    outputs = []
    if workers <= 1:
        iterator = jobs
        if HAS_TQDM:
            iterator = tqdm(iterator, total=len(jobs), desc=description)
        for job in iterator:
            outputs.append(worker_fn(job))
        return outputs

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(worker_fn, job) for job in jobs]
        iterator = as_completed(futures)
        if HAS_TQDM:
            iterator = tqdm(iterator, total=len(futures), desc=description)
        for future in iterator:
            outputs.append(future.result())
    return outputs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="WAAM multi-geometry batch processor")
    parser.add_argument("--frames-dir", help="Directory containing extracted frames")
    parser.add_argument("--video-dir", help="Directory containing original videos")
    parser.add_argument("--output", default="results_v3", help="Output directory")
    parser.add_argument("--sample", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers")
    parser.add_argument("--fps", type=float, default=25.0, help="FPS used for extracted-frame timestamps")
    parser.add_argument("--mm-per-pixel", type=float, default=0.10, help="Camera calibration scale")
    parser.add_argument("--good-samples", help="Directory of known-good frames for baseline training")
    parser.add_argument("--baseline-json", help="Load an existing baseline JSON")
    parser.add_argument("--save-overlays", action="store_true", help="Save visual overlay images")
    parser.add_argument("--overlay-limit", type=int, default=3, help="Overlay images per video/group")
    parser.add_argument("--force-video-processing", action="store_true", help="Process videos even if frames were found")
    parser.add_argument("--debug-limit-videos", type=int, default=0, help="Only process first N videos/groups")

    parser.add_argument("--contact-forward-px", type=int, default=45, help="Pixels to move forward from detected wire endpoint")
    parser.add_argument("--contact-down-px", type=int, default=70, help="Pixels to move down from detected wire line")
    parser.add_argument("--fixed-contact", help="Override auto contact point as x,y")
    parser.add_argument("--fixed-roi", help="Override contact ROI as x,y,w,h")
    parser.add_argument("--roi-left-px", type=int, default=170)
    parser.add_argument("--roi-right-px", type=int, default=270)
    parser.add_argument("--roi-up-px", type=int, default=80)
    parser.add_argument("--roi-down-px", type=int, default=160)
    parser.add_argument("--pool-start-above-contact-px", type=int, default=15)
    parser.add_argument("--pool-threshold-percentile", type=float, default=50.0)
    parser.add_argument("--min-width-mm", type=float, default=4.0)
    parser.add_argument("--max-width-mm", type=float, default=60.0)
    parser.add_argument("--max-contact-to-pool-distance-px", type=float, default=80.0)
    parser.add_argument(
        "--no-hard-fail",
        action="store_true",
        help="Downgrade hard FAIL decisions to WARNING while keeping defect tokens in the CSV/report",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    cfg = WAAMConfig(
        mm_per_pixel=args.mm_per_pixel,
        fps=args.fps,
        contact_forward_px=args.contact_forward_px,
        contact_down_px=args.contact_down_px,
        roi_left_px=args.roi_left_px,
        roi_right_px=args.roi_right_px,
        roi_up_px=args.roi_up_px,
        roi_down_px=args.roi_down_px,
        pool_start_above_contact_px=args.pool_start_above_contact_px,
        pool_threshold_percentile=args.pool_threshold_percentile,
        min_width_mm=args.min_width_mm,
        max_width_mm=args.max_width_mm,
        max_contact_to_pool_distance_px=args.max_contact_to_pool_distance_px,
        no_hard_fail=bool(args.no_hard_fail),
    )
    fc_x, fc_y = parse_pair(args.fixed_contact)
    cfg.fixed_contact_x = fc_x
    cfg.fixed_contact_y = fc_y
    fr_x, fr_y, fr_w, fr_h = parse_rect(args.fixed_roi)
    cfg.fixed_roi_x = fr_x
    cfg.fixed_roi_y = fr_y
    cfg.fixed_roi_w = fr_w
    cfg.fixed_roi_h = fr_h

    output_dir = Path(args.output).expanduser().resolve()
    ensure_dir(output_dir)
    ensure_dir(output_dir / "inspections")
    ensure_dir(output_dir / "baseline")
    ensure_dir(output_dir / "reports")

    print("=" * 78)
    print("WAAM BATCH PROCESSOR v5 - FAIL-SAFE MULTI-GEOMETRY")
    print("Target: side-wire, centered, and global fallback WAAM geometries; detector uncertainty becomes WARNING instead of false FAIL")
    print("=" * 78)
    print(f"Output directory: {output_dir}")
    print(f"sample={args.sample}, workers={args.workers}, mm_per_pixel={cfg.mm_per_pixel}")
    print(f"contact offsets: forward={cfg.contact_forward_px}px, down={cfg.contact_down_px}px")

    baseline = RobustBaseline()
    if args.baseline_json:
        baseline.load(Path(args.baseline_json).expanduser().resolve())
        print(f"Loaded baseline: {args.baseline_json}")
    elif args.good_samples:
        baseline = learn_baseline_from_samples(args.good_samples, cfg)
        if baseline.is_trained:
            baseline_path = output_dir / "baseline" / "baseline.json"
            baseline.save(baseline_path)
            print(f"Saved baseline: {baseline_path}")
    else:
        print("No baseline supplied. Statistical Layer 2 z-scores will be disabled.")

    frame_groups = collect_frame_groups(args.frames_dir)
    video_files = collect_video_files(args.video_dir)

    all_results: Dict[str, List[Dict]] = {}
    summaries: Dict[str, VideoSummary] = {}
    start_time = time.time()

    cfg_dict = config_to_dict(cfg)
    baseline_dict = baseline.to_dict() if baseline.is_trained else None

    if frame_groups and not args.force_video_processing:
        items = sorted(frame_groups.items(), key=lambda item: natural_sort_key(item[0]))
        if args.debug_limit_videos > 0:
            items = items[:args.debug_limit_videos]
        total_frames = sum(len(paths) for _, paths in items)
        print(f"Processing {len(items)} frame groups with {total_frames:,} discovered frames")
        jobs = [
            (
                video_id,
                [str(p) for p in paths],
                args.sample,
                cfg_dict,
                baseline_dict,
                bool(args.save_overlays),
                int(args.overlay_limit),
            )
            for video_id, paths in items
        ]
        outputs = run_parallel_jobs(jobs, process_frame_group_worker, int(args.workers), "Frame groups")
        for video_id, result_dicts, summary, overlays in outputs:
            all_results[video_id] = result_dicts
            summaries[video_id] = summary
            write_json(output_dir / "inspections" / f"video_{video_id}_results.json", result_dicts)
            save_overlays(output_dir, video_id, overlays, result_dicts)
    elif video_files:
        videos = video_files
        if args.debug_limit_videos > 0:
            videos = videos[:args.debug_limit_videos]
        print(f"Processing {len(videos)} videos directly")
        jobs = [
            (
                str(video_path),
                args.sample,
                cfg_dict,
                baseline_dict,
                bool(args.save_overlays),
                int(args.overlay_limit),
            )
            for video_path in videos
        ]
        outputs = run_parallel_jobs(jobs, process_video_file_worker, int(args.workers), "Videos")
        for video_id, result_dicts, summary, overlays in outputs:
            all_results[video_id] = result_dicts
            summaries[video_id] = summary
            write_json(output_dir / "inspections" / f"video_{video_id}_results.json", result_dicts)
            save_overlays(output_dir, video_id, overlays, result_dicts)
    else:
        print("ERROR: no frames or videos found. Check --frames-dir and --video-dir.")
        return

    elapsed = time.time() - start_time
    total_processed = sum(len(v) for v in all_results.values())
    fps = total_processed / elapsed if elapsed > 0 else 0.0
    print(f"Processed {total_processed:,} frames in {elapsed:.1f}s ({fps:.1f} FPS)")

    write_csv_outputs(output_dir, all_results, summaries)
    create_summary_report(all_results, summaries, output_dir, cfg)

    print("=" * 78)
    print("COMPLETE")
    print(f"Per-video JSON: {output_dir / 'inspections'}")
    print(f"CSV results:     {output_dir / 'all_frame_results.csv'}")
    print(f"Video summary:   {output_dir / 'video_summary.csv'}")
    print(f"HTML report:     {output_dir / 'reports' / 'final_report.html'}")
    if args.save_overlays:
        print(f"Overlays:        {output_dir / 'overlays'}")
    print("=" * 78)


if __name__ == "__main__":
    main()
