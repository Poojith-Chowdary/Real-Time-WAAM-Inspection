#!/usr/bin/env python3
"""
Create a small, balanced WAAM validation/review set from batch-processing results.

This script does NOT require labeling all frames. It selects representative frames
from PASS/WARNING/FAIL/uncertain/off-track/spatter buckets, copies the raw frames
and optional overlay images, and creates a manifest CSV with an empty human_label
column for manual review.

Example:
    python make_waam_review_set.py \
      --results-csv results_v3/all_frame_results.csv \
      --frames-dir data/frames \
      --overlays-dir results_v3/overlays \
      --output review_set_v1 \
      --target 800 \
      --make-contact-sheets

Suggested human labels:
    good,bad,off_track,underfill,overheating,spatter,no_deposition,unclear
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import shutil
from pathlib import Path

import numpy as np
from typing import Dict, List, Optional, Tuple

try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False


def as_float(row: Dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        value = row.get(key, default)
        if value in (None, "", "nan", "None"):
            return default
        return float(value)
    except Exception:
        return default


def as_int(row: Dict[str, str], key: str, default: int = 0) -> int:
    try:
        value = row.get(key, default)
        if value in (None, "", "nan", "None"):
            return default
        return int(float(value))
    except Exception:
        return default


def safe_name(text: str) -> str:
    keep = []
    for ch in str(text):
        if ch.isalnum() or ch in ("-", "_", "."):
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep)


def read_results(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [dict(row) for row in reader if row]


def row_key(row: Dict[str, str]) -> Tuple[str, int]:
    return str(row.get("video_id", "unknown")), as_int(row, "frame_number", -1)


def combined_defects(row: Dict[str, str]) -> str:
    return " ".join([
        str(row.get("layer1_defects", "")),
        str(row.get("layer2_anomalies", "")),
        str(row.get("layer3_defects", "")),
    ]).upper()


def infer_bucket(row: Dict[str, str]) -> str:
    verdict = str(row.get("verdict", "")).upper()
    defects = combined_defects(row)
    confidence = as_float(row, "confidence", 0.0)
    contact_confidence = as_float(row, "contact_confidence", 0.0)
    contact_dist = as_float(row, "contact_to_pool_distance_px", 9999.0)
    spatter = as_int(row, "spatter_count", 0)
    width_z = abs(as_float(row, "width_z_score", 0.0))
    area_z = abs(as_float(row, "area_z_score", 0.0))
    rolling_delta = abs(as_float(row, "rolling_width_delta_mm", 0.0))
    width_mm = as_float(row, "width_mm", 0.0)

    if "NO_DEPOSITION" in defects or width_mm <= 0:
        return "no_deposition"
    if "OFF" in defects or "ALIGN" in defects or "CONTACT" in defects or contact_dist > 80:
        return "off_track"
    if "SPATTER" in defects or spatter >= 4:
        return "spatter"
    if "UNDER" in defects:
        return "underfill"
    if "OVER" in defects or "EXCESSIVE" in defects:
        return "overheating"
    if verdict == "FAIL":
        return "fail_general"
    if verdict == "WARNING":
        return "warning_general"
    if confidence < 0.75 or contact_confidence < 0.45 or width_z > 2.0 or area_z > 2.0 or rolling_delta > 6.0:
        return "uncertain"
    return "stable_pass"


def find_raw_frame(row: Dict[str, str], frames_dir: Path) -> Optional[Path]:
    source = row.get("source", "")
    if source:
        p = Path(source)
        if p.exists():
            return p
        p2 = frames_dir / source
        if p2.exists():
            return p2

    video_id = safe_name(row.get("video_id", ""))
    frame_number = as_int(row, "frame_number", -1)
    if frame_number < 0:
        return None

    patterns = [
        f"*video_{video_id}*frame_{frame_number:06d}*",
        f"*video-{video_id}*frame-{frame_number:06d}*",
        f"*{video_id}*{frame_number:06d}*",
        f"*frame_{frame_number:06d}*",
    ]
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    for pattern in patterns:
        matches = [p for p in frames_dir.rglob(pattern) if p.is_file() and p.suffix.lower() in exts]
        if matches:
            return sorted(matches)[0]
    return None


def find_overlay(row: Dict[str, str], overlays_dir: Optional[Path]) -> Optional[Path]:
    if overlays_dir is None or not overlays_dir.exists():
        return None
    video_id = safe_name(row.get("video_id", ""))
    frame_number = as_int(row, "frame_number", -1)
    if frame_number < 0:
        return None
    patterns = [
        f"**/{video_id}/frame_{frame_number:06d}_*.png",
        f"**/video_{video_id}/frame_{frame_number:06d}_*.png",
        f"**/*frame_{frame_number:06d}_*.png",
    ]
    for pattern in patterns:
        matches = [p for p in overlays_dir.glob(pattern) if p.is_file()]
        if matches:
            return sorted(matches)[0]
    return None


def stratified_sample(rows: List[Dict[str, str]], target: int, seed: int) -> List[Dict[str, str]]:
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        bucket = infer_bucket(row)
        row["suggested_bucket"] = bucket
        buckets.setdefault(bucket, []).append(row)

    # Prefer diversity by video: shuffle inside each bucket, then round-robin by video.
    for bucket_rows in buckets.values():
        rng.shuffle(bucket_rows)

    preferred_order = [
        "off_track", "no_deposition", "underfill", "overheating", "spatter",
        "fail_general", "warning_general", "uncertain", "stable_pass",
    ]
    nonempty = [b for b in preferred_order if b in buckets]
    for b in sorted(buckets):
        if b not in nonempty:
            nonempty.append(b)

    if not nonempty:
        return []

    per_bucket = max(1, math.ceil(target / len(nonempty)))
    selected: List[Dict[str, str]] = []
    selected_keys = set()

    def add_row(row: Dict[str, str]) -> bool:
        key = row_key(row)
        if key in selected_keys:
            return False
        selected.append(row)
        selected_keys.add(key)
        return True

    # First pass: balanced buckets.
    for bucket in nonempty:
        by_video: Dict[str, List[Dict[str, str]]] = {}
        for row in buckets[bucket]:
            by_video.setdefault(str(row.get("video_id", "unknown")), []).append(row)
        vids = list(by_video.keys())
        rng.shuffle(vids)
        count = 0
        while count < per_bucket and vids:
            progressed = False
            for vid in list(vids):
                if not by_video[vid]:
                    vids.remove(vid)
                    continue
                row = by_video[vid].pop()
                if add_row(row):
                    count += 1
                    progressed = True
                    if count >= per_bucket:
                        break
            if not progressed:
                break

    # Second pass: fill remaining with random rows.
    remaining = [r for r in rows if row_key(r) not in selected_keys]
    rng.shuffle(remaining)
    for row in remaining:
        if len(selected) >= target:
            break
        add_row(row)

    return selected[:target]


def copy_selected(selected: List[Dict[str, str]], frames_dir: Path, overlays_dir: Optional[Path], output_dir: Path) -> List[Dict[str, str]]:
    raw_root = output_dir / "to_label_raw"
    overlay_root = output_dir / "to_label_overlays"
    raw_root.mkdir(parents=True, exist_ok=True)
    overlay_root.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[Dict[str, str]] = []
    for row in selected:
        bucket = row.get("suggested_bucket", infer_bucket(row))
        video_id = safe_name(row.get("video_id", "unknown"))
        frame_number = as_int(row, "frame_number", -1)
        stem = f"video_{video_id}_frame_{frame_number:06d}"

        raw_src = find_raw_frame(row, frames_dir)
        overlay_src = find_overlay(row, overlays_dir)

        raw_dst = ""
        overlay_dst = ""
        if raw_src is not None and raw_src.exists():
            d = raw_root / bucket
            d.mkdir(parents=True, exist_ok=True)
            raw_path = d / f"{stem}{raw_src.suffix.lower()}"
            shutil.copy2(raw_src, raw_path)
            raw_dst = str(raw_path)

        if overlay_src is not None and overlay_src.exists():
            d = overlay_root / bucket
            d.mkdir(parents=True, exist_ok=True)
            overlay_path = d / f"{stem}{overlay_src.suffix.lower()}"
            shutil.copy2(overlay_src, overlay_path)
            overlay_dst = str(overlay_path)

        manifest_rows.append({
            "human_label": "",
            "suggested_bucket": bucket,
            "video_id": row.get("video_id", ""),
            "frame_number": str(frame_number),
            "timestamp_sec": row.get("timestamp_sec", ""),
            "verdict": row.get("verdict", ""),
            "confidence": row.get("confidence", ""),
            "contact_to_pool_distance_px": row.get("contact_to_pool_distance_px", ""),
            "width_mm": row.get("width_mm", ""),
            "area_mm2": row.get("area_mm2", ""),
            "spatter_count": row.get("spatter_count", ""),
            "dark_ratio": row.get("dark_ratio", ""),
            "layer1_defects": row.get("layer1_defects", ""),
            "layer2_anomalies": row.get("layer2_anomalies", ""),
            "layer3_defects": row.get("layer3_defects", ""),
            "raw_path": raw_dst,
            "overlay_path": overlay_dst,
        })
    return manifest_rows


def write_manifest(rows: List[Dict[str, str]], output_dir: Path) -> None:
    manifest = output_dir / "manifest_to_label.csv"
    if not rows:
        manifest.write_text("human_label,suggested_bucket\n", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    readme = output_dir / "README_LABELING.txt"
    readme.write_text(
        "WAAM review set\n"
        "===============\n\n"
        "Open manifest_to_label.csv and fill the human_label column.\n\n"
        "Suggested labels:\n"
        "  good\n"
        "  bad\n"
        "  off_track\n"
        "  underfill\n"
        "  overheating\n"
        "  spatter\n"
        "  no_deposition\n"
        "  unclear\n\n"
        "Recommended workflow:\n"
        "  1. Review overlay images first.\n"
        "  2. If an overlay looks suspicious, check the raw image.\n"
        "  3. Use unclear when the frame cannot be judged visually.\n"
        "  4. Do not force labels for ambiguous frames.\n",
        encoding="utf-8",
    )


def make_contact_sheet(image_paths: List[Path], out_path: Path, title: str, cols: int = 4, thumb_w: int = 320) -> None:
    if not HAS_CV2 or not image_paths:
        return
    thumbs = []
    for p in image_paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        scale = thumb_w / max(w, 1)
        thumb_h = max(1, int(h * scale))
        img = cv2.resize(img, (thumb_w, thumb_h))
        cv2.rectangle(img, (0, 0), (thumb_w, 28), (0, 0, 0), -1)
        cv2.putText(img, p.stem[-32:], (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        thumbs.append(img)
    if not thumbs:
        return
    rows = math.ceil(len(thumbs) / cols)
    thumb_h = max(t.shape[0] for t in thumbs)
    canvas = np.full((rows * thumb_h + 50, cols * thumb_w, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, title, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    for i, img in enumerate(thumbs):
        r = i // cols
        c = i % cols
        y = 50 + r * thumb_h
        x = c * thumb_w
        canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def make_sheets(output_dir: Path) -> None:
    overlay_root = output_dir / "to_label_overlays"
    raw_root = output_dir / "to_label_raw"
    sheet_root = output_dir / "contact_sheets"
    source_root = overlay_root if overlay_root.exists() and any(overlay_root.rglob("*.png")) else raw_root
    if not source_root.exists():
        return
    for bucket_dir in sorted([p for p in source_root.iterdir() if p.is_dir()]):
        images = sorted([p for p in bucket_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])[:40]
        make_contact_sheet(images, sheet_root / f"{bucket_dir.name}.png", bucket_dir.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a balanced WAAM manual-review/validation set.")
    parser.add_argument("--results-csv", required=True, help="Path to all_frame_results.csv from waam_batch_processor_v3_contact.py")
    parser.add_argument("--frames-dir", required=True, help="Original extracted frames directory")
    parser.add_argument("--overlays-dir", default=None, help="Optional overlays directory, e.g. results_v3/overlays")
    parser.add_argument("--output", required=True, help="Output directory for review set")
    parser.add_argument("--target", type=int, default=800, help="Total frames to sample")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--make-contact-sheets", action="store_true", help="Create PNG contact sheets for quick review")
    args = parser.parse_args()

    results_csv = Path(args.results_csv)
    frames_dir = Path(args.frames_dir)
    overlays_dir = Path(args.overlays_dir) if args.overlays_dir else None
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_results(results_csv)
    rows = [r for r in rows if r.get("video_id") and r.get("frame_number")]
    selected = stratified_sample(rows, args.target, args.seed)
    manifest_rows = copy_selected(selected, frames_dir, overlays_dir, output_dir)
    write_manifest(manifest_rows, output_dir)
    if args.make_contact_sheets:
        make_sheets(output_dir)

    bucket_counts: Dict[str, int] = {}
    copied_raw = sum(1 for r in manifest_rows if r.get("raw_path"))
    copied_overlay = sum(1 for r in manifest_rows if r.get("overlay_path"))
    for r in manifest_rows:
        bucket_counts[r["suggested_bucket"]] = bucket_counts.get(r["suggested_bucket"], 0) + 1

    print(f"Selected rows: {len(manifest_rows)}")
    print(f"Copied raw frames: {copied_raw}")
    print(f"Copied overlays: {copied_overlay}")
    print(f"Manifest: {output_dir / 'manifest_to_label.csv'}")
    print("Bucket counts:")
    for k in sorted(bucket_counts):
        print(f"  {k}: {bucket_counts[k]}")


if __name__ == "__main__":
    main()
