"""Baixa o dataset ISBI 2012 EM Segmentation Challenge para data/raw/.

O dataset original (30 imagens de microscopia eletrônica 512x512 +
máscaras binárias, formato .tif empilhado) é hospedado oficialmente em
http://brainiac2.mit.edu/isbi_challenge/ (requer cadastro). Usamos um
mirror público equivalente no Kaggle via kagglehub.

Uso:
    python src/download_data.py
"""
from __future__ import annotations

import gc
import os
import shutil
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# C: tem pouco espaço livre neste ambiente; cache do kagglehub redirecionado
# para dentro do próprio projeto em D:.
CACHE_DIR = PROJECT_ROOT / ".kagglehub_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("KAGGLEHUB_CACHE", str(CACHE_DIR))

import kagglehub  # noqa: E402

MAX_ATTEMPTS = 40

# Mirrors conhecidos do ISBI 2012 EM Segmentation no Kaggle, em ordem de preferência.
CANDIDATE_HANDLES = [
    "soumikrakshit/isbi-challenge-dataset",
    "kylewkim/isbi-2012-em-segmentation",
    "yeayates21/isbi2012",
]


def _download_with_retries(handle: str) -> Path:
    last_err: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            path = kagglehub.dataset_download(handle)
            return Path(path)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            gc.collect()
            print(f"[{handle}] tentativa {attempt}/{MAX_ATTEMPTS} falhou: {exc!r}. Retomando em 5s...")
            time.sleep(5)
    raise RuntimeError(f"Falha ao baixar '{handle}' após {MAX_ATTEMPTS} tentativas") from last_err


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    marker = RAW_DIR / "isbi2012"
    if marker.exists() and any(marker.iterdir()):
        print(f"Dataset já presente em {marker}, pulando download.")
        return

    last_error: Exception | None = None
    for handle in CANDIDATE_HANDLES:
        try:
            print(f"Tentando baixar '{handle}' via kagglehub...")
            cache_path = _download_with_retries(handle)
            print(f"Download concluído em cache: {cache_path}")
            marker.mkdir(parents=True, exist_ok=True)
            for item in cache_path.iterdir():
                dest = marker / item.name
                if item.is_dir():
                    shutil.copytree(item, dest, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, dest)
            print(f"Dataset disponível em: {marker}")
            return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"Falha com handle '{handle}': {exc!r}. Tentando próximo mirror...")

    raise RuntimeError(
        "Não foi possível baixar o dataset ISBI 2012 EM Segmentation de nenhum mirror conhecido."
    ) from last_error


if __name__ == "__main__":
    main()
