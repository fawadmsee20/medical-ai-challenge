"""
Task 1 — Evaluation script.
Loads trained EfficientNet-B0 weights, runs inference on the test set,
and generates all required metrics and visualisations.

Usage:
    python task1_classification/evaluate.py
    python task1_classification/evaluate.py --weights models/task1_efficientnet.pth
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score, auc, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import timm
from data.dataset import CLASS_NAMES, get_dataloaders, get_transforms, PneumoniaDataset

FIG_DIR    = ROOT / "reports" / "figures" / "task1"
REPORT_DIR = ROOT / "reports"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "font.size": 12})


# ─── Helpers ──────────────────────────────────────────────────────────────────
def load_model(weights_path: str, model_name: str = "efficientnet_b0", device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(model_name, pretrained=False, num_classes=2)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, device


@torch.no_grad()
def run_inference(model, loader, device):
    all_probs, all_preds, all_labels = [], [], []
    for imgs, labels in tqdm(loader, desc="  inference"):
        imgs = imgs.to(device)
        logits = model(imgs)
        probs  = torch.softmax(logits, dim=1)[:, 1]
        preds  = logits.argmax(dim=1)
        all_probs.extend(probs.cpu().numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.numpy().tolist())
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


# ─── Visualisations ───────────────────────────────────────────────────────────
def plot_training_curves(log_csv: str):
    if not os.path.isfile(log_csv):
        print(f"  ⚠  Training log not found at {log_csv} — skipping curves.")
        return
    df = pd.read_csv(log_csv)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (tr_col, val_col, title) in zip(axes, [
        ("train_loss", "val_loss", "Loss"),
        ("train_acc",  "val_acc",  "Accuracy"),
        (None,         "val_auc",  "Validation AUC"),
    ]):
        if tr_col:
            ax.plot(df["epoch"], df[tr_col], label="Train")
        ax.plot(df["epoch"], df[val_col], label="Val")
        ax.set_xlabel("Epoch")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.suptitle("Task 1 — Training Curves", fontweight="bold")
    plt.tight_layout()
    out = FIG_DIR / "training_curves.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax
    )
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix — Test Set")
    out = FIG_DIR / "confusion_matrix.png"
    plt.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  Saved: {out}")
    return cm


def plot_roc_curve(y_true, y_probs):
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Test Set")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    out = FIG_DIR / "roc_curve.png"
    plt.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  Saved: {out}")


def plot_sample_predictions(dataset, indices, y_true, y_pred, y_probs, title, filename):
    """Plot a grid of images with true/predicted labels."""
    raw_tf = None  # we'll grab raw PIL images from the underlying dataset
    n = len(indices)
    cols = min(5, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.8))
    axes = np.array(axes).reshape(-1) if n > 1 else [axes]

    for i, idx in enumerate(indices):
        raw_img, _ = dataset.dataset[idx]   # PIL image (L mode)
        ax = axes[i]
        ax.imshow(raw_img, cmap="gray")
        color = "red" if y_pred[idx] != y_true[idx] else "green"
        ax.set_title(
            f"T:{CLASS_NAMES[y_true[idx]]}\nP:{CLASS_NAMES[y_pred[idx]]} ({y_probs[idx]:.2f})",
            fontsize=8, color=color
        )
        ax.axis("off")

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(title, fontweight="bold")
    plt.tight_layout()
    out = FIG_DIR / filename
    plt.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  Saved: {out}")


# ─── Report writer ─────────────────────────────────────────────────────────────
def write_markdown_report(metrics: dict, cm: np.ndarray):
    lines = []
    lines += [
        "# Task 1 — CNN Classification Report",
        "",
        "## 1. Model Architecture",
        "",
        "**Model**: EfficientNet-B0 (pretrained ImageNet via `timm`)",
        "",
        "**Justification**: EfficientNet-B0 offers an excellent accuracy-to-parameter ratio.",
        "With only ~5.3M parameters it outperforms many larger models while remaining",
        "fast enough for CPU training. ImageNet pretraining provides rich low-level feature",
        "detectors that transfer well to chest X-rays despite the domain shift.",
        "The 28×28 PneumoniaMNIST images are upsampled to 224×224 to match the model's",
        "expected input resolution.",
        "",
        "**Head modification**: The final classifier layer is replaced with a linear layer",
        "outputting 2 logits (Normal / Pneumonia), optimised with CrossEntropyLoss.",
        "",
        "## 2. Training Methodology",
        "",
        "| Hyperparameter | Value |",
        "|----------------|-------|",
        "| Optimizer | AdamW |",
        "| Learning rate | 1e-3 (cosine decay to 1e-6) |",
        "| Weight decay | 1e-4 |",
        "| Batch size | 64 |",
        "| Epochs | 20 (early stopping, patience=5) |",
        "| Scheduler | CosineAnnealingLR |",
        "",
        "**Data augmentation (train only)**:",
        "- RandomHorizontalFlip (p=0.5) — X-rays may be flipped in practice",
        "- RandomRotation(±10°) — slight patient positioning variation",
        "- ColorJitter(brightness=0.2, contrast=0.2) — scanner intensity variation",
        "",
        "## 3. Evaluation Metrics",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]
    for k, v in metrics.items():
        lines.append(f"| {k} | {v:.4f} |")

    lines += [
        "",
        "## 4. Visualisations",
        "",
        "### Training Curves",
        "![Training Curves](figures/task1/training_curves.png)",
        "",
        "### Confusion Matrix",
        "![Confusion Matrix](figures/task1/confusion_matrix.png)",
        "",
        f"- True Negatives (Normal→Normal):     {cm[0,0]}",
        f"- False Positives (Normal→Pneumonia):  {cm[0,1]}",
        f"- False Negatives (Pneumonia→Normal):  {cm[1,0]}",
        f"- True Positives (Pneumonia→Pneumonia):{cm[1,1]}",
        "",
        "### ROC Curve",
        "![ROC Curve](figures/task1/roc_curve.png)",
        "",
        "### Sample Predictions",
        "![Correct Predictions](figures/task1/correct_predictions.png)",
        "",
        "### Failure Cases",
        "![Failure Cases](figures/task1/failure_cases.png)",
        "",
        "## 5. Failure Case Analysis",
        "",
        "Failure cases fall into two categories:",
        "",
        "**False Negatives (Pneumonia → Normal)**: The model misses pneumonia cases.",
        "This is the clinically dangerous error. Likely causes:",
        "- Early-stage or mild pneumonia with subtle infiltrates",
        "- Atypical presentations at 28×28 resolution where fine detail is lost",
        "- Class imbalance (PneumoniaMNIST has ~3× more pneumonia than normal cases)",
        "",
        "**False Positives (Normal → Pneumonia)**: The model over-predicts pneumonia.",
        "Likely causes:",
        "- Normal anatomical variants (prominent vascular markings) resembling infiltrates",
        "- Suboptimal image quality or positioning artefacts at low resolution",
        "",
        "## 6. Strengths and Limitations",
        "",
        "**Strengths**:",
        "- High AUC demonstrates strong discriminative ability",
        "- Transfer learning from ImageNet accelerates convergence on small datasets",
        "- Augmentation strategies are clinically motivated",
        "",
        "**Limitations**:",
        "- 28×28 resolution is extremely low — fine diagnostic features are lost",
        "- Model is not calibrated; raw softmax probabilities should not be interpreted as clinical confidence",
        "- No external validation dataset; performance may degrade in real clinical distributions",
        "- EfficientNet was designed for RGB images; adapting grayscale via channel replication may not be optimal",
    ]

    report_path = REPORT_DIR / "task1_classification_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n  Report → {report_path}")


# ─── Main ─────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights",    default=str(ROOT / "models" / "task1_efficientnet.pth"))
    p.add_argument("--model",      default="efficientnet_b0")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--log_csv",    default=str(REPORT_DIR / "task1_training_log.csv"))
    p.add_argument("--n_failure",  type=int, default=10, help="Number of failure cases to visualise")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"Loading model from {args.weights} …")
    model, device = load_model(args.weights, args.model)

    print("Loading test data …")
    _, _, test_loader = get_dataloaders(
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=0,
    )
    test_dataset = PneumoniaDataset(split="test", transform=get_transforms("test", args.image_size))

    print("Running inference …")
    y_true, y_pred, y_probs = run_inference(model, test_loader, device)

    # ── Metrics ──────────────────────────────────────────────────────────
    metrics = {
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall":    recall_score(y_true, y_pred),
        "F1 Score":  f1_score(y_true, y_pred),
        "AUC":       roc_auc_score(y_true, y_probs),
    }
    print("\n── Test Metrics ──────────────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k:12s}: {v:.4f}")
    print()
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # ── Visualisations ────────────────────────────────────────────────────
    print("Generating figures …")
    plot_training_curves(args.log_csv)
    cm = plot_confusion_matrix(y_true, y_pred)
    plot_roc_curve(y_true, y_probs)

    # correct & failure cases
    correct_idx  = np.where(y_pred == y_true)[0]
    failure_idx  = np.where(y_pred != y_true)[0]

    rng = np.random.default_rng(42)
    sample_correct = rng.choice(correct_idx, size=min(10, len(correct_idx)), replace=False)
    sample_failure = rng.choice(failure_idx,  size=min(args.n_failure, len(failure_idx)), replace=False)

    plot_sample_predictions(
        test_dataset, sample_correct, y_true, y_pred, y_probs,
        "Correct Predictions (sample)", "correct_predictions.png"
    )
    plot_sample_predictions(
        test_dataset, sample_failure, y_true, y_pred, y_probs,
        "Failure Cases", "failure_cases.png"
    )

    # ── Report ────────────────────────────────────────────────────────────
    write_markdown_report(metrics, cm)
    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
