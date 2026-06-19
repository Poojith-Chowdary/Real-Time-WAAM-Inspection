#!/usr/bin/env python3
"""
Evaluate a YOLO classification model with detailed metrics.

Produces:
  - predictions.csv
  - errors.csv
  - metrics_summary.json
  - per_class_metrics.csv
  - confusion_matrix_counts.png
  - confusion_matrix_normalized.png
  - roc_curves.png
  - pr_curves.png
  - confidence_histogram.png
  - report.md

Example:
  python evaluate_yolo_classifier_metrics.py \
    --model runs/classify/waam_dl_runs/waam_cls_roi_v2/weights/best.pt \
    --data dl_dataset_waam_cls_roi \
    --split test \
    --imgsz 320 \
    --device 0 \
    --output metrics_yolo_3class_test

Binary example:
  python evaluate_yolo_classifier_metrics.py \
    --model runs/classify/waam_dl_runs/waam_cls_binary_good_vs_notgood/weights/best.pt \
    --data dl_dataset_waam_binary \
    --split test \
    --imgsz 512 \
    --device 0 \
    --output metrics_yolo_binary_test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from ultralytics import YOLO
except Exception as exc:
    raise SystemExit(
        "ERROR: ultralytics is not installed. Install with: python -m pip install ultralytics\n"
        f"Import error: {exc}"
    )

try:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
        precision_recall_fscore_support,
        roc_auc_score,
        average_precision_score,
        roc_curve,
        precision_recall_curve,
        auc,
        log_loss,
        matthews_corrcoef,
        cohen_kappa_score,
    )
    from sklearn.preprocessing import label_binarize
except Exception as exc:
    raise SystemExit(
        "ERROR: scikit-learn is not installed. Install with: python -m pip install scikit-learn pandas matplotlib\n"
        f"Import error: {exc}"
    )

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(data_root: Path, split: str) -> Tuple[List[Path], List[str]]:
    split_dir = data_root / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    class_dirs = sorted([p for p in split_dir.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    if not class_dirs:
        raise FileNotFoundError(f"No class directories found in: {split_dir}")

    image_paths: List[Path] = []
    labels: List[str] = []
    for class_dir in class_dirs:
        for p in sorted(class_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                image_paths.append(p)
                labels.append(class_dir.name)

    if not image_paths:
        raise FileNotFoundError(f"No images found under: {split_dir}")

    return image_paths, labels


def chunks(items: List[Path], batch_size: int):
    for i in range(0, len(items), batch_size):
        yield i, items[i:i + batch_size]


def get_model_names(model) -> List[str]:
    names = model.names
    if isinstance(names, dict):
        return [str(names[i]) for i in sorted(names.keys())]
    return [str(x) for x in names]


def predict_probabilities(model, image_paths: List[Path], imgsz: int, device: str, batch_size: int, half: bool) -> Tuple[np.ndarray, List[str]]:
    all_probs: List[np.ndarray] = []
    pred_names: List[str] = []

    for start, batch_paths in chunks(image_paths, batch_size):
        source = [str(p) for p in batch_paths]
        results = model.predict(
            source=source,
            imgsz=imgsz,
            device=device,
            batch=batch_size,
            half=half,
            verbose=False,
            stream=False,
        )
        for r in results:
            probs = r.probs.data.detach().cpu().numpy().astype(float)
            all_probs.append(probs)
            pred_idx = int(np.argmax(probs))
            pred_names.append(str(r.names[pred_idx]))
        print(f"Predicted {min(start + len(batch_paths), len(image_paths))}/{len(image_paths)} images", flush=True)

    return np.vstack(all_probs), pred_names


def save_confusion_matrix(cm: np.ndarray, labels: List[str], out_path: Path, normalized: bool = False):
    fig_w = max(6, 1.4 * len(labels))
    fig_h = max(5, 1.1 * len(labels))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
        title="Normalized Confusion Matrix" if normalized else "Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    fmt = ".2f" if normalized else "d"
    threshold = np.nanmax(cm) / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            text = format(value, fmt) if np.isfinite(value) else "nan"
            ax.text(j, i, text, ha="center", va="center", color="white" if value > threshold else "black")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_curves(y_true_idx: np.ndarray, y_score: np.ndarray, labels: List[str], out_dir: Path) -> Dict[str, Dict[str, float]]:
    n_classes = len(labels)
    curve_metrics: Dict[str, Dict[str, float]] = {}

    # Binarize labels for one-vs-rest curves. For binary, this still works with 2 columns.
    y_bin = label_binarize(y_true_idx, classes=np.arange(n_classes))
    if n_classes == 2 and y_bin.shape[1] == 1:
        # sklearn returns one column for binary; expand to two for consistent per-class curves.
        y_bin = np.hstack([1 - y_bin, y_bin])

    # ROC curves
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, label in enumerate(labels):
        if len(np.unique(y_bin[:, i])) < 2:
            curve_metrics.setdefault(label, {})["roc_auc"] = float("nan")
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        curve_metrics.setdefault(label, {})["roc_auc"] = float(roc_auc)
        ax.plot(fpr, tpr, label=f"{label} AUC={roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", label="chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves, One-vs-Rest")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Precision-recall curves
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, label in enumerate(labels):
        if len(np.unique(y_bin[:, i])) < 2:
            curve_metrics.setdefault(label, {})["pr_auc"] = float("nan")
            curve_metrics.setdefault(label, {})["average_precision"] = float("nan")
            continue
        precision, recall, _ = precision_recall_curve(y_bin[:, i], y_score[:, i])
        pr_auc = auc(recall, precision)
        avg_prec = average_precision_score(y_bin[:, i], y_score[:, i])
        curve_metrics.setdefault(label, {})["pr_auc"] = float(pr_auc)
        curve_metrics.setdefault(label, {})["average_precision"] = float(avg_prec)
        ax.plot(recall, precision, label=f"{label} AP={avg_prec:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves, One-vs-Rest")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "pr_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return curve_metrics


def save_confidence_histogram(conf: np.ndarray, correct: np.ndarray, out_path: Path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(conf[correct], bins=20, alpha=0.75, label="correct")
    ax.hist(conf[~correct], bins=20, alpha=0.75, label="incorrect")
    ax.set_xlabel("Prediction confidence")
    ax.set_ylabel("Number of images")
    ax.set_title("Confidence Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def finite_or_none(x):
    try:
        if x is None or not np.isfinite(x):
            return None
        return float(x)
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Detailed metrics for YOLO classification models")
    parser.add_argument("--model", required=True, help="Path to YOLO classification best.pt")
    parser.add_argument("--data", required=True, help="Classification dataset root containing train/val/test folders")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Dataset split to evaluate")
    parser.add_argument("--output", default="yolo_cls_metrics", help="Output directory for metrics and plots")
    parser.add_argument("--imgsz", type=int, default=320, help="YOLO image size")
    parser.add_argument("--device", default="0", help="Device, e.g. 0 or cpu")
    parser.add_argument("--batch", type=int, default=64, help="Prediction batch size")
    parser.add_argument("--half", action="store_true", help="Use FP16 inference on CUDA")
    args = parser.parse_args()

    data_root = Path(args.data)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {args.model}")
    model = YOLO(args.model)
    model_names = get_model_names(model)
    print(f"Model classes: {model_names}")

    image_paths, true_labels = list_images(data_root, args.split)
    dataset_labels = sorted(set(true_labels), key=lambda x: x.lower())
    print(f"Evaluating split: {args.split}")
    print(f"Images: {len(image_paths)}")
    print(f"Dataset classes: {dataset_labels}")

    # Use model class order when possible; ensure every dataset class exists in model names.
    missing = sorted(set(dataset_labels) - set(model_names))
    if missing:
        raise SystemExit(
            f"ERROR: Dataset class names are not present in the model names: {missing}\n"
            f"Dataset labels: {dataset_labels}\nModel labels: {model_names}"
        )
    labels = [name for name in model_names if name in dataset_labels]
    label_to_idx = {label: i for i, label in enumerate(labels)}

    probs_all, pred_labels_all = predict_probabilities(model, image_paths, args.imgsz, args.device, args.batch, args.half)

    # Restrict/reorder probabilities to labels present in this dataset split/model order.
    model_label_to_col = {name: i for i, name in enumerate(model_names)}
    col_indices = [model_label_to_col[label] for label in labels]
    probs = probs_all[:, col_indices]
    # Renormalize in case model has extra classes not in this split.
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)

    y_true = np.array([label_to_idx[x] for x in true_labels], dtype=int)
    y_pred = np.argmax(probs, axis=1)
    pred_labels = [labels[i] for i in y_pred]
    confidence = np.max(probs, axis=1)
    correct = y_true == y_pred

    predictions = pd.DataFrame({
        "image_path": [str(p) for p in image_paths],
        "split": args.split,
        "true_label": true_labels,
        "pred_label": pred_labels,
        "confidence": confidence,
        "correct": correct,
    })
    for i, label in enumerate(labels):
        predictions[f"prob_{label}"] = probs[:, i]
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    predictions[~predictions["correct"]].to_csv(out_dir / "errors.csv", index=False)

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(labels)))
    cm_norm = confusion_matrix(y_true, y_pred, labels=np.arange(len(labels)), normalize="true")
    np.savetxt(out_dir / "confusion_matrix_counts.csv", cm, fmt="%d", delimiter=",")
    np.savetxt(out_dir / "confusion_matrix_normalized.csv", cm_norm, fmt="%.6f", delimiter=",")
    save_confusion_matrix(cm, labels, out_dir / "confusion_matrix_counts.png", normalized=False)
    save_confusion_matrix(cm_norm, labels, out_dir / "confusion_matrix_normalized.png", normalized=True)

    report_dict = classification_report(y_true, y_pred, labels=np.arange(len(labels)), target_names=labels, output_dict=True, zero_division=0)
    report_text = classification_report(y_true, y_pred, labels=np.arange(len(labels)), target_names=labels, zero_division=0)
    with open(out_dir / "classification_report.txt", "w") as f:
        f.write(report_text)
    pd.DataFrame(report_dict).transpose().to_csv(out_dir / "classification_report.csv")

    per_prec, per_rec, per_f1, per_support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(len(labels)), zero_division=0
    )
    per_class_df = pd.DataFrame({
        "class": labels,
        "support": per_support,
        "precision": per_prec,
        "recall": per_rec,
        "f1": per_f1,
    })

    curve_metrics = save_curves(y_true, probs, labels, out_dir)
    for metric_name in ["roc_auc", "pr_auc", "average_precision"]:
        per_class_df[metric_name] = [curve_metrics.get(label, {}).get(metric_name, np.nan) for label in labels]
    per_class_df.to_csv(out_dir / "per_class_metrics.csv", index=False)

    save_confidence_histogram(confidence, correct, out_dir / "confidence_histogram.png")

    # Aggregate AUC metrics. Some may fail if a class is missing in y_true.
    try:
        if len(labels) == 2:
            roc_auc_macro = roc_auc_score(y_true, probs[:, 1])
            pr_auc_macro = average_precision_score((y_true == 1).astype(int), probs[:, 1])
        else:
            y_bin = label_binarize(y_true, classes=np.arange(len(labels)))
            roc_auc_macro = roc_auc_score(y_bin, probs, average="macro", multi_class="ovr")
            pr_auc_macro = average_precision_score(y_bin, probs, average="macro")
    except Exception:
        roc_auc_macro = float("nan")
        pr_auc_macro = float("nan")

    try:
        ce_loss = log_loss(y_true, probs, labels=np.arange(len(labels)))
    except Exception:
        ce_loss = float("nan")

    metrics_summary = {
        "model": str(args.model),
        "data": str(args.data),
        "split": args.split,
        "num_images": int(len(image_paths)),
        "classes": labels,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(report_dict["macro avg"]["precision"]),
        "macro_recall": float(report_dict["macro avg"]["recall"]),
        "macro_f1": float(report_dict["macro avg"]["f1-score"]),
        "weighted_precision": float(report_dict["weighted avg"]["precision"]),
        "weighted_recall": float(report_dict["weighted avg"]["recall"]),
        "weighted_f1": float(report_dict["weighted avg"]["f1-score"]),
        "matthews_corrcoef": float(matthews_corrcoef(y_true, y_pred)) if len(set(y_true)) > 1 else None,
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)) if len(set(y_true)) > 1 else None,
        "macro_roc_auc_ovr": finite_or_none(roc_auc_macro),
        "macro_average_precision_pr_auc": finite_or_none(pr_auc_macro),
        "log_loss": finite_or_none(ce_loss),
        "mean_confidence": float(np.mean(confidence)),
        "mean_confidence_correct": float(np.mean(confidence[correct])) if np.any(correct) else None,
        "mean_confidence_incorrect": float(np.mean(confidence[~correct])) if np.any(~correct) else None,
        "confusion_matrix_counts": cm.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
    }
    with open(out_dir / "metrics_summary.json", "w") as f:
        json.dump(metrics_summary, f, indent=2)

    md = []
    md.append("# YOLO Classification Evaluation Report\n")
    md.append(f"Model: `{args.model}`\n")
    md.append(f"Dataset: `{args.data}`\n")
    md.append(f"Split: `{args.split}`\n")
    md.append(f"Images: **{len(image_paths)}**\n")
    md.append(f"Classes: **{', '.join(labels)}**\n")
    md.append("## Summary Metrics\n")
    md.append(f"- Accuracy: **{metrics_summary['accuracy']:.4f}**\n")
    md.append(f"- Balanced accuracy: **{metrics_summary['balanced_accuracy']:.4f}**\n")
    md.append(f"- Macro F1: **{metrics_summary['macro_f1']:.4f}**\n")
    md.append(f"- Weighted F1: **{metrics_summary['weighted_f1']:.4f}**\n")
    if metrics_summary["macro_roc_auc_ovr"] is not None:
        md.append(f"- Macro ROC-AUC OVR: **{metrics_summary['macro_roc_auc_ovr']:.4f}**\n")
    if metrics_summary["macro_average_precision_pr_auc"] is not None:
        md.append(f"- Macro Average Precision / PR-AUC: **{metrics_summary['macro_average_precision_pr_auc']:.4f}**\n")
    md.append("\n## Files Generated\n")
    for name in [
        "predictions.csv",
        "errors.csv",
        "metrics_summary.json",
        "classification_report.csv",
        "per_class_metrics.csv",
        "confusion_matrix_counts.png",
        "confusion_matrix_normalized.png",
        "roc_curves.png",
        "pr_curves.png",
        "confidence_histogram.png",
    ]:
        md.append(f"- `{name}`\n")
    md.append("\n## Classification Report\n\n```text\n")
    md.append(report_text)
    md.append("\n```\n")
    with open(out_dir / "report.md", "w") as f:
        f.write("".join(md))

    print("\nEvaluation complete.")
    print(f"Output directory: {out_dir}")
    print(f"Accuracy: {metrics_summary['accuracy']:.4f}")
    print(f"Balanced accuracy: {metrics_summary['balanced_accuracy']:.4f}")
    print(f"Macro F1: {metrics_summary['macro_f1']:.4f}")
    if metrics_summary["macro_roc_auc_ovr"] is not None:
        print(f"Macro ROC-AUC OVR: {metrics_summary['macro_roc_auc_ovr']:.4f}")
    if metrics_summary["macro_average_precision_pr_auc"] is not None:
        print(f"Macro Average Precision / PR-AUC: {metrics_summary['macro_average_precision_pr_auc']:.4f}")


if __name__ == "__main__":
    main()
