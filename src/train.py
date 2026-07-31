"""Treino da U-Net no dataset ISBI 2012 EM Segmentation.

Apenas 30 imagens rotuladas (24 treino / 6 validação) — augmentation
pesado (rotação, flip, deformação elástica) é essencial. Cada época é
barata computacionalmente, então rodamos um número maior de épocas
mesmo em CPU.

Uso:
    python src/train.py --epochs 80 --batch-size 2
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import EMSegmentationDataset, extract_slices
from losses import BCEDiceLoss, compute_metrics
from model import UNet

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate_epoch(model: UNet, loader: DataLoader, criterion: torch.nn.Module, device: torch.device) -> dict:
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    n_batches = 0

    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        metrics = compute_metrics(logits, masks)

        total_loss += loss.item()
        total_dice += metrics["dice"]
        total_iou += metrics["iou"]
        n_batches += 1

    return {
        "loss": total_loss / n_batches,
        "dice": total_dice / n_batches,
        "iou": total_iou / n_batches,
    }


def train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    model.train()
    total_loss = 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    device = get_device()
    print(f"Usando device: {device}")

    extract_slices()

    train_ds = EMSegmentationDataset("train", augment=True)
    val_ds = EMSegmentationDataset("val", augment=False)
    print(f"Treino: {len(train_ds)} imagens | Validação: {len(val_ds)} imagens")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = UNet().to(device)
    criterion = BCEDiceLoss(bce_weight=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    history_path = REPORTS_DIR / "training_history.csv"
    best_dice = 0.0

    with open(history_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["epoch", "train_loss", "val_loss", "val_dice", "val_iou"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            start = time.time()
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_metrics = evaluate_epoch(model, val_loader, criterion, device)
            elapsed = time.time() - start

            print(
                f"epoch {epoch}/{args.epochs} train_loss={train_loss:.4f} "
                f"val_loss={val_metrics['loss']:.4f} val_dice={val_metrics['dice']:.4f} "
                f"val_iou={val_metrics['iou']:.4f} ({elapsed:.1f}s)"
            )

            writer.writerow({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_dice": val_metrics["dice"],
                "val_iou": val_metrics["iou"],
            })
            f.flush()

            if val_metrics["dice"] >= best_dice:
                best_dice = val_metrics["dice"]
                torch.save(model.state_dict(), MODELS_DIR / "best_model.pt")
                print(f"  -> novo melhor modelo salvo (val_dice={best_dice:.4f})")

    print(f"\nMelhor val_dice: {best_dice:.4f}")
    print(f"Modelo salvo em: {MODELS_DIR / 'best_model.pt'}")


if __name__ == "__main__":
    main()
