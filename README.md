# 🔬 Segmentador de Imagens Médicas — U-Net

Sistema de **segmentação semântica pixel a pixel** para imagens
biomédicas, usando a arquitetura U-Net (Ronneberger et al., 2015) com
skip connections, treinada do zero sobre o dataset ISBI 2012 EM
Segmentation Challenge. Projeto construído de ponta a ponta: download
real do dataset, treino, avaliação e app funcional.

> Ferramenta de apoio à pesquisa — não substitui validação de
> especialista para uso clínico ou publicação científica.

## 💼 Problema de negócio

Laboratórios de pesquisa biomédica precisam **segmentar estruturas em
imagens microscópicas** (células, membranas, tecidos, órgãos) para
quantificação e análise. Feito manualmente, esse processo é lento
(minutos por imagem), subjetivo e não escala para os volumes de dados
gerados por microscopia moderna de alto rendimento.

Este projeto propõe a automação dessa etapa: uma rede neural U-Net
recebe a imagem e devolve uma **máscara binária pixel a pixel** da
região de interesse, pronta para quantificação downstream.

## 💼 Impacto no Negócio

- **Velocidade**: segmentação em menos de 1 segundo por imagem, contra
  ~30 minutos de anotação manual especializada.
- **Consistência**: resultado 100% reprodutível — sem variabilidade
  inter-observador entre diferentes analistas ou diferentes dias.
- **Escalabilidade**: capacidade de processar milhares de imagens por
  dia, viabilizando estudos com volumes de dados antes inviáveis
  manualmente.

## 🎯 Objetivo do modelo

Segmentação binária pixel a pixel: para cada pixel da imagem,
prever se pertence (`1`) ou não (`0`) à região de interesse
(neste dataset: membrana celular em microscopia eletrônica).

## 📊 Dados

- **Fonte**: [ISBI 2012 EM Segmentation Challenge](http://brainiac2.mit.edu/isbi_challenge/)
  — 30 imagens de microscopia eletrônica de tecido neuronal (Drosophila),
  512×512, com máscaras binárias de membrana celular.
- Baixado de forma real e reprodutível (`src/download_data.py`, mirror
  Kaggle) para dentro da própria pasta do projeto (`data/raw/isbi2012/`).
- Apenas 30 imagens rotuladas no total — o dataset original não
  disponibiliza rótulos de teste publicamente (reservados para o
  leaderboard oficial do desafio). Split usado: **24 treino / 6
  validação**, estratégia documentada em
  [`docs/DOCUMENTACAO_TECNICA.md`](docs/DOCUMENTACAO_TECNICA.md#21-split-treinovalidação).

## 🏗️ Arquitetura

```
Input (512×512×1)
ENCODER:
    Conv2D(64)  → Conv2D(64)  → MaxPool
    Conv2D(128) → Conv2D(128) → MaxPool
    Conv2D(256) → Conv2D(256) → MaxPool
    Conv2D(512) → Conv2D(512) → MaxPool
    Conv2D(1024) → Conv2D(1024)
DECODER (com skip connections):
    UpConv(512) + Skip → Conv2D(512)
    UpConv(256) + Skip → Conv2D(256)
    UpConv(128) + Skip → Conv2D(128)
    UpConv(64)  + Skip → Conv2D(64)
    Conv2D(1, Sigmoid)
Output: Máscara 512×512×1 (probabilidade)
```

**Técnicas aplicadas:**
- U-Net com skip connections, treinada do zero (~31M parâmetros)
- Data Augmentation: rotação, flip, **deformação elástica** sincronizada
  entre imagem e máscara
- Loss combinada: Binary Cross-Entropy + Dice Loss
- Métricas: Dice Coefficient, IoU

## 📈 Resultados

Métricas medidas no conjunto de validação (holdout real), geradas por
`src/evaluate.py` → [`reports/metrics.json`](reports/metrics.json):

| Métrica | Meta | Resultado real |
|---|---|---|
| Dice Coefficient | > 0.85 | **0.953** |
| IoU | > 0.75 | **0.910** |

Treino: 61 épocas (Adam, lr=1e-4, batch=2), melhor checkpoint na época 43.
24 imagens de treino / 6 de validação, split fixo (`random_state=42`).

Visualizações (imagem original / máscara real / predição) em
[`reports/figures/predictions_grid.png`](reports/figures/predictions_grid.png).

## 🖥️ Demo (Gradio)

```bash
python app.py
```

Upload de imagem de microscopia → máscara binária predita e sobreposição
visual em tempo real.

## 🚀 Como rodar o projeto

```bash
pip install -r requirements.txt

# 1. Baixar o dataset (salvo em data/raw/ dentro do projeto)
python src/download_data.py

# 2. Extrair os stacks TIFF em PNGs e gerar o split treino/validação
python src/dataset.py

# 3. Treinar
python src/train.py --epochs 80 --batch-size 2

# 4. Avaliar
python src/evaluate.py

# 5. Rodar a demo
python app.py
```

## 🗂️ Estrutura do projeto

```
Segmentador_Imagens_Medicas/
├── app.py                    # Interface Gradio
├── src/
│   ├── download_data.py      # Download do dataset (Kaggle mirror)
│   ├── dataset.py            # Extração TIFF, split, augmentation
│   ├── model.py               # U-Net
│   ├── losses.py              # BCE+Dice, Dice/IoU
│   ├── train.py               # Treino
│   └── evaluate.py            # Avaliação + visualizações
├── data/                      # Dataset (baixado localmente)
├── models/                    # Checkpoint do melhor modelo
├── reports/                   # Métricas e visualizações
└── docs/DOCUMENTACAO_TECNICA.md
```

## 🛠️ Stack técnica

Python · PyTorch · OpenCV · Gradio · Kaggle API (kagglehub) · tifffile

## 📄 Documentação técnica

Detalhes de arquitetura, estratégia de augmentation, decisões técnicas
e limitações conhecidas em
[`docs/DOCUMENTACAO_TECNICA.md`](docs/DOCUMENTACAO_TECNICA.md).

---

Projeto de portfólio pessoal — Leandro Miozzo Bonato.
