"""Avalia a U-Net treinada no conjunto de validação (6 imagens, holdout
do split treino/validação — o dataset original não publica rótulos de
teste, ver docs/DOCUMENTACAO_TECNICA.md).

Gera:
    reports/metrics.json
    reports/figures/predictions_grid.png   - imagem | máscara real | predição
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import EMSegmentationDataset
from losses import compute_metrics
from model import UNet
from train import get_device

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def main() -> None:
    device = get_device()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    val_ds = EMSegmentationDataset("val", augment=False)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    print(f"Validação: {len(val_ds)} imagens")

    model = UNet().to(device)
    model.load_state_dict(torch.load(MODELS_DIR / "best_model.pt", map_location=device))
    model.eval()

    dice_scores, iou_scores = [], []
    visual_samples = []

    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            metrics = compute_metrics(logits, masks)
            dice_scores.append(metrics["dice"])
            iou_scores.append(metrics["iou"])

            if len(visual_samples) < 4:
                pred = (torch.sigmoid(logits) >= 0.5).float()
                visual_samples.append((
                    images[0, 0].cpu().numpy(),
                    masks[0, 0].cpu().numpy(),
                    pred[0, 0].cpu().numpy(),
                ))

    metrics_out = {
        "dice_coefficient": float(np.mean(dice_scores)),
        "iou": float(np.mean(iou_scores)),
        "n_val_samples": len(val_ds),
    }
    print("\n=== Métricas no conjunto de validação ===")
    for k, v in metrics_out.items():
        print(f"{k}: {v}")

    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2, ensure_ascii=False)

    n = len(visual_samples)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = axes.reshape(1, 3)
    col_titles = ["Imagem original", "Máscara real", "Predição do modelo"]
    for row, (img, mask, pred) in enumerate(visual_samples):
        for col, (data, cmap) in enumerate([(img, "gray"), (mask, "gray"), (pred, "gray")]):
            axes[row, col].imshow(data, cmap=cmap)
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(col_titles[col])
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "predictions_grid.png", dpi=150)
    plt.close(fig)

    print(f"\nRelatórios salvos em: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
