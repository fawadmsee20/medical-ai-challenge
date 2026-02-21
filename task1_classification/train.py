"""
Task 1 — Training script for pneumonia CNN classification.
Model: EfficientNet-B0 (timm, pretrained on ImageNet), fine-tuned for binary classification.

Usage:
    python task1_classification/train.py
    python task1_classification/train.py --epochs 30 --batch_size 32 --lr 3e-4
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

# Make root importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import timm
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from data.dataset import get_dataloaders

# ─── Paths ────────────────────────────────────────────────────────────────────
MODEL_DIR  = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(exist_ok=True)


# ─── Model ────────────────────────────────────────────────────────────────────
def build_model(model_name: str = "efficientnet_b0", pretrained: bool = True) -> nn.Module:
    """Create a timm model with binary output head."""
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=2)
    return model


# ─── Training loop ─────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in tqdm(loader, desc="  train", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_probs, all_labels = [], []

    for imgs, labels in tqdm(loader, desc="  eval ", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss = criterion(logits, labels)

        probs = torch.softmax(logits, dim=1)[:, 1]
        total_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
        all_probs.extend(probs.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    auc = roc_auc_score(all_labels, all_probs)
    return total_loss / total, correct / total, auc


# ─── Main ─────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Train EfficientNet-B0 on PneumoniaMNIST")
    p.add_argument("--model",      default="efficientnet_b0", help="timm model name")
    p.add_argument("--epochs",     type=int,   default=20)
    p.add_argument("--batch_size", type=int,   default=64)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--image_size", type=int,   default=224)
    p.add_argument("--num_workers",type=int,   default=2)
    p.add_argument("--patience",   type=int,   default=5, help="Early stopping patience")
    p.add_argument("--out_weights",default=str(MODEL_DIR / "task1_efficientnet.pth"))
    p.add_argument("--log_csv",    default=str(REPORT_DIR / "task1_training_log.csv"))
    return p.parse_args()


def main():
    args = parse_args()

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Data
    print("\nLoading data …")
    train_loader, val_loader, _ = get_dataloaders(
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # Model
    model = build_model(args.model, pretrained=True).to(device)
    print(f"Model: {args.model}  params={sum(p.numel() for p in model.parameters()):,}")

    # Loss, optimiser, scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # AMP scaler (only useful on CUDA)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    # Logging
    best_auc     = 0.0
    no_improve   = 0
    log_rows     = []

    print(f"\nTraining for {args.epochs} epochs …\n")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_acc, val_auc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train loss={tr_loss:.4f} acc={tr_acc:.4f} | "
            f"Val loss={val_loss:.4f} acc={val_acc:.4f} auc={val_auc:.4f} | "
            f"{elapsed:.1f}s"
        )

        log_rows.append({
            "epoch": epoch,
            "train_loss": tr_loss, "train_acc": tr_acc,
            "val_loss":   val_loss, "val_acc":   val_acc, "val_auc": val_auc,
        })

        # Save best
        if val_auc > best_auc:
            best_auc = val_auc
            no_improve = 0
            torch.save(model.state_dict(), args.out_weights)
            print(f"  ✓ Saved best model  (val_auc={best_auc:.4f})")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"  Early stopping triggered (no improvement for {args.patience} epochs).")
                break

    # Write CSV log
    os.makedirs(os.path.dirname(args.log_csv), exist_ok=True)
    with open(args.log_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"\nTraining complete. Best val AUC = {best_auc:.4f}")
    print(f"Weights → {args.out_weights}")
    print(f"Log     → {args.log_csv}")


if __name__ == "__main__":
    main()
