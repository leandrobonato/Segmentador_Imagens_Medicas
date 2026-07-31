"""Preparação do dataset ISBI 2012 EM Segmentation.

O dataset original vem como 3 stacks TIFF multi-frame:
    train-volume.tif  (30, 512, 512) - imagens de microscopia eletrônica
    train-labels.tif  (30, 512, 512) - máscaras binárias (membrana celular)
    test-volume.tif   (30, 512, 512) - imagens de teste SEM máscara
                                        (labels do desafio original nunca
                                        foram publicadas publicamente)

Extraímos cada slice como PNG individual em data/processed/, e como só
há 30 imagens rotuladas, criamos um split treino/validação (24/6,
random_state fixo) a partir delas. `test-volume.tif` é mantido apenas
para demonstração qualitativa (sem métrica quantitativa possível).
"""
from __future__ import annotations

import gc
import random
import time
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
from PIL import Image
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "isbi2012"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

IMG_SIZE = 512
VAL_FRACTION = 0.2
RANDOM_STATE = 42


def _read_tiff_with_retries(path: Path, attempts: int = 8) -> np.ndarray:
    """O ambiente de desenvolvimento tem RAM livre instável; tifffile
    ocasionalmente lança MemoryError mesmo para alocações pequenas.
    Retry simples resolve na prática (pressão de memória é transitória)."""
    last_err: Exception | None = None
    for attempt in range(attempts):
        try:
            return tifffile.imread(path)
        except MemoryError as exc:
            last_err = exc
            gc.collect()
            time.sleep(1)
    raise RuntimeError(f"Falha ao ler {path} após {attempts} tentativas") from last_err


def extract_slices() -> None:
    """Extrai os stacks TIFF em PNGs individuais e cria o split train/val."""
    images_dir = PROCESSED_DIR / "images"
    masks_dir = PROCESSED_DIR / "masks"
    test_dir = PROCESSED_DIR / "test_unlabeled"
    for split in ("train", "val"):
        (images_dir / split).mkdir(parents=True, exist_ok=True)
        (masks_dir / split).mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    volume = _read_tiff_with_retries(RAW_DIR / "train-volume.tif")
    labels = _read_tiff_with_retries(RAW_DIR / "train-labels.tif")
    test_volume = _read_tiff_with_retries(RAW_DIR / "test-volume.tif")

    n = volume.shape[0]
    indices = list(range(n))
    rng = random.Random(RANDOM_STATE)
    rng.shuffle(indices)
    n_val = max(1, int(round(n * VAL_FRACTION)))
    val_idx = set(indices[:n_val])

    for i in range(n):
        split = "val" if i in val_idx else "train"
        Image.fromarray(volume[i]).save(images_dir / split / f"{i:03d}.png")
        mask = (labels[i] > 127).astype(np.uint8) * 255
        Image.fromarray(mask).save(masks_dir / split / f"{i:03d}.png")

    for i in range(test_volume.shape[0]):
        Image.fromarray(test_volume[i]).save(test_dir / f"{i:03d}.png")

    print(f"Extraído: {n - n_val} treino, {n_val} validação, {test_volume.shape[0]} teste (sem rótulo).")


def elastic_deformation(image: np.ndarray, mask: np.ndarray, alpha: float = 34, sigma: float = 4,
                          rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Deformação elástica sincronizada entre imagem e máscara (Simard et al., 2003),
    técnica clássica de augmentation usada no paper original da U-Net.

    Implementado com OpenCV (GaussianBlur + remap) em vez de scipy.ndimage:
    equivalente numericamente, mas evita puxar scipy.linalg/LAPACK, cujo
    carregamento de DLL é pesado demais para o arquivo de paginação deste
    ambiente de desenvolvimento (Windows com pouca RAM livre)."""
    rng = rng or np.random.default_rng()
    shape = image.shape
    ksize = int(sigma * 6) | 1  # ímpar, cobrindo a maior parte da gaussiana

    dx = cv2.GaussianBlur((rng.random(shape).astype(np.float32) * 2 - 1), (ksize, ksize), sigma) * alpha
    dy = cv2.GaussianBlur((rng.random(shape).astype(np.float32) * 2 - 1), (ksize, ksize), sigma) * alpha

    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    map_x = (x + dx).astype(np.float32)
    map_y = (y + dy).astype(np.float32)

    deformed_image = cv2.remap(image.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    deformed_mask = cv2.remap(mask.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    deformed_mask = (deformed_mask > 127).astype(np.uint8) * 255
    return deformed_image, deformed_mask


class EMSegmentationDataset(Dataset):
    """Dataset de segmentação binária. `augment=True` aplica rotação,
    flip e deformação elástica sincronizadas entre imagem e máscara."""

    def __init__(self, split: str, augment: bool = False):
        self.split = split
        self.augment = augment
        self.images_dir = PROCESSED_DIR / "images" / split
        self.masks_dir = PROCESSED_DIR / "masks" / split
        if not self.images_dir.exists():
            extract_slices()
        self.filenames = sorted(p.name for p in self.images_dir.glob("*.png"))

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        name = self.filenames[idx]
        image = np.array(Image.open(self.images_dir / name).convert("L"), dtype=np.float32)
        mask = np.array(Image.open(self.masks_dir / name).convert("L"), dtype=np.float32)

        if self.augment:
            rng = np.random.default_rng()

            k = rng.integers(0, 4)
            image = np.rot90(image, k).copy()
            mask = np.rot90(mask, k).copy()

            if rng.random() < 0.5:
                image = np.fliplr(image).copy()
                mask = np.fliplr(mask).copy()
            if rng.random() < 0.5:
                image = np.flipud(image).copy()
                mask = np.flipud(mask).copy()

            if rng.random() < 0.5:
                image, mask = elastic_deformation(image, mask, rng=rng)

        image = image / 255.0
        mask = (mask > 127).astype(np.float32)

        image_t = torch.from_numpy(image).unsqueeze(0).float()
        mask_t = torch.from_numpy(mask).unsqueeze(0).float()
        return image_t, mask_t


if __name__ == "__main__":
    extract_slices()
