"""Interface Gradio para segmentação de imagens de microscopia eletrônica (U-Net).

Uso:
    python app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from model import UNet  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pt"
IMG_SIZE = 512

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_model: UNet | None = None


def load_model() -> UNet:
    global _model
    if _model is None:
        _model = UNet()
        if MODEL_PATH.exists():
            _model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        else:
            print(f"[AVISO] Checkpoint não encontrado em {MODEL_PATH}. Usando pesos aleatórios.")
        _model.to(DEVICE)
        _model.eval()
    return _model


def overlay_mask(original_gray: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Sobrepõe a máscara predita (0/1) em vermelho sobre a imagem original em tons de cinza."""
    base_rgb = cv2.cvtColor(original_gray, cv2.COLOR_GRAY2RGB)
    red_layer = np.zeros_like(base_rgb)
    red_layer[..., 0] = 255
    mask_3c = np.repeat(mask[..., None], 3, axis=2)
    overlay = np.where(mask_3c > 0, (alpha * red_layer + (1 - alpha) * base_rgb).astype(np.uint8), base_rgb)
    return overlay


def segment(image: Image.Image):
    if image is None:
        return None, None, "Envie uma imagem de microscopia eletrônica para segmentar."

    model = load_model()

    gray = np.array(image.convert("L").resize((IMG_SIZE, IMG_SIZE)), dtype=np.uint8)
    tensor = torch.from_numpy(gray.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs = torch.sigmoid(model(tensor))
        pred_mask = (probs >= 0.5).float()[0, 0].cpu().numpy().astype(np.uint8)

    coverage = float(pred_mask.mean() * 100)
    mask_display = (pred_mask * 255).astype(np.uint8)
    overlay = overlay_mask(gray, pred_mask)

    info = f"""
### Segmentação concluída

- Resolução processada: {IMG_SIZE}×{IMG_SIZE}
- Cobertura da máscara predita: **{coverage:.1f}%** dos pixels

> Modelo treinado no dataset ISBI 2012 EM Segmentation (membranas celulares
> em microscopia eletrônica). Para outros domínios (células, tecidos,
> órgãos), retreine com dados do domínio-alvo.
"""
    return mask_display, overlay, info


CUSTOM_CSS = """
#title { text-align: center; }
.gradio-container { max-width: 1150px !important; margin: auto; }
"""

with gr.Blocks(title="Segmentador de Imagens Médicas (U-Net)", css=CUSTOM_CSS, theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🔬 Segmentador de Imagens Médicas — U-Net
        Segmentação pixel a pixel de estruturas em imagens de microscopia
        eletrônica, usando U-Net com skip connections. Envie uma imagem para
        gerar a máscara binária predita e a sobreposição visual.
        """,
        elem_id="title",
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Imagem de microscopia eletrônica", height=350)
            submit_btn = gr.Button("Segmentar imagem", variant="primary")
            gr.Markdown(
                "**Métricas do modelo (conjunto de validação):** "
                "ver `reports/metrics.json` no repositório do projeto."
            )
        with gr.Column(scale=1):
            info_output = gr.Markdown(label="Resultado")
            with gr.Row():
                mask_output = gr.Image(type="numpy", label="Máscara predita", height=300)
                overlay_output = gr.Image(type="numpy", label="Sobreposição", height=300)

    submit_btn.click(fn=segment, inputs=image_input, outputs=[mask_output, overlay_output, info_output])
    image_input.change(fn=segment, inputs=image_input, outputs=[mask_output, overlay_output, info_output])

    gr.Markdown(
        """
        ---
        Projeto de portfólio · Deep Learning aplicado a imagens médicas ·
        Não aprovado para uso clínico real.
        """
    )

if __name__ == "__main__":
    load_model()
    demo.launch()
