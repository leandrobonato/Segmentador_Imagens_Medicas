# Documentação Técnica — Segmentador de Imagens Médicas (U-Net)

## 1. Visão geral

Sistema de segmentação semântica binária (pixel a pixel) para imagens de
microscopia eletrônica, construído com uma U-Net (Ronneberger et al.,
2015) treinada do zero (sem transfer learning — diferente do classificador
de pneumonia deste mesmo portfólio) sobre o dataset **ISBI 2012 EM
Segmentation Challenge**. O objetivo é demonstrar a arquitetura de
referência para segmentação biomédica e como ela se aplica a cenários de
dado extremamente escasso (30 imagens rotuladas).

## 2. Dados

- **Fonte**: ISBI 2012 EM Segmentation Challenge. Hospedado oficialmente
  em `brainiac2.mit.edu/isbi_challenge` (requer cadastro); baixado neste
  projeto via mirror público no Kaggle
  (`soumikrakshit/isbi-challenge-dataset`) através de `kagglehub`,
  salvo em `data/raw/isbi2012/` dentro da própria pasta do projeto.
- **Formato original**: 3 stacks TIFF multi-frame, 512×512, escala de cinza:
  - `train-volume.tif` — 30 imagens de microscopia eletrônica de tecido
    neuronal (Drosophila), rotuladas.
  - `train-labels.tif` — 30 máscaras binárias correspondentes (membrana
    celular vs. fundo).
  - `test-volume.tif` — 30 imagens de teste **sem máscara** — os rótulos
    do conjunto de teste do desafio original nunca foram publicados
    (são usados apenas para submissão ao leaderboard oficial). Usadas
    neste projeto só para demonstração qualitativa via app Gradio.

### 2.1 Split treino/validação

Como não há rótulos de teste disponíveis publicamente, o split
quantitativo usado é **treino/validação** a partir das 30 imagens
rotuladas: 24 treino / 6 validação (80/20), embaralhado com
`random_state=42` (`src/dataset.py::extract_slices`). Isso é uma
limitação estrutural do dataset, não uma escolha de conveniência —
documentada aqui para deixar claro por que não existe um "conjunto de
teste" separado como no classificador de pneumonia.

### 2.2 Pré-processamento

Cada slice do stack TIFF é extraído para PNG individual
(`data/processed/images/{train,val}/NNN.png` e
`data/processed/masks/{train,val}/NNN.png`). Máscaras binarizadas com
limiar 127 (valores do TIFF original já eram essencialmente 0/255).

## 3. Data Augmentation

Com apenas 24 imagens de treino, augmentation agressivo é essencial.
Implementado em `src/dataset.py::EMSegmentationDataset`, aplicado de
forma **sincronizada** entre imagem e máscara (mesmos parâmetros
aleatórios para ambas, para não descolar a máscara da imagem):

- Rotação em múltiplos de 90° (`np.rot90`).
- Flip horizontal e vertical (p=0.5 cada).
- **Deformação elástica** (Simard et al., 2003), técnica clássica do
  paper original da U-Net: campo de deslocamento aleatório suavizado
  por blur gaussiano (`alpha=34`, `sigma=4`), aplicado via
  `cv2.remap` com interpolação bilinear.

**Decisão técnica — OpenCV em vez de SciPy**: a implementação de
referência da deformação elástica usa `scipy.ndimage` (`gaussian_filter`
+ `map_coordinates`). Neste ambiente de desenvolvimento (Windows, RAM
livre baixa e arquivo de paginação pequeno), o import de `scipy.linalg`
(puxado transitivamente por `scipy.ndimage`) falhava ao carregar a DLL
do LAPACK. A função foi reimplementada com `cv2.GaussianBlur` +
`cv2.remap`, numericamente equivalente (mesmo algoritmo: campo de
deslocamento suavizado por gaussiana + interpolação), sem a dependência
pesada.

## 4. Arquitetura (`src/model.py`)

U-Net original com encoder/decoder simétricos e skip connections:

```
Input (512×512×1)
ENCODER:
    Conv2D(64)  → Conv2D(64)  → MaxPool
    Conv2D(128) → Conv2D(128) → MaxPool
    Conv2D(256) → Conv2D(256) → MaxPool
    Conv2D(512) → Conv2D(512) → MaxPool
    Conv2D(1024) → Conv2D(1024)                 (bottleneck)
DECODER (com skip connections):
    UpConv(512) + Skip → Conv2D(512) → Conv2D(512)
    UpConv(256) + Skip → Conv2D(256) → Conv2D(256)
    UpConv(128) + Skip → Conv2D(128) → Conv2D(128)
    UpConv(64)  + Skip → Conv2D(64)  → Conv2D(64)
    Conv2D(1, Sigmoid)
Output: máscara 512×512×1 (probabilidade)
```

Cada bloco `Conv2D(n) → Conv2D(n)` é implementado como `DoubleConv`
(Conv3x3 → BatchNorm → ReLU, duas vezes). `UpConv` é um
`ConvTranspose2d` (kernel 2, stride 2), seguido de concatenação com o
mapa de features do encoder na mesma resolução (skip connection) antes
do `DoubleConv` do decoder.

**Decisão técnica — padding='same'**: o paper original usa convoluções
"valid" (sem padding), o que encolhe o mapa de features a cada conv e
exige recortar (`center-crop`) o tensor do skip connection antes de
concatenar. Aqui usamos `padding=1` ("same"), mantendo a resolução
espacial constante em cada estágio — a saída final tem exatamente
512×512 sem necessidade de crop-and-concat manual. É a variante adotada
pela maioria das reimplementações modernas da U-Net, com desempenho
equivalente na prática.

`BatchNorm2d` foi adicionado em cada conv (ausente no paper de 2015,
publicado antes do BatchNorm existir) — acelera e estabiliza a
convergência, especialmente relevante com um dataset de treino tão
pequeno.

~31 milhões de parâmetros treináveis (`base_channels=64`, conforme
especificação).

## 5. Loss e métricas (`src/losses.py`)

- **Loss de treino**: `BCEDiceLoss` = 0.5 × `BCEWithLogitsLoss` + 0.5 ×
  `DiceLoss`. BCE otimiza cada pixel independentemente; Dice otimiza a
  sobreposição global entre máscara predita e real, compensando o
  desbalanceamento espacial entre pixels de membrana (minoria) e fundo
  (maioria). A combinação converge mais establemente que qualquer uma
  isolada.
- **Métricas de avaliação**: `dice_coefficient` e `iou_score`
  (Intersection over Union), calculadas sobre a predição binarizada
  (threshold 0.5), não sobre a probabilidade contínua — refletindo a
  métrica que importa na prática (máscara final gerada pelo sistema).

## 6. Treino (`src/train.py`)

- Otimizador Adam, `lr=1e-4`, sem fases de congelamento (treino do zero,
  não há backbone pré-treinado nesta arquitetura).
- `batch_size` pequeno (2) — imposto pelo tamanho do dataset (24 imagens
  de treino) e pelo custo de memória de processar 512×512 em CPU.
- Checkpoint (`models/best_model.pt`) salvo sempre que o **Dice de
  validação** atinge um novo máximo.
- Histórico por época em `reports/training_history.csv`.

**Execução real**: treino de 80 épocas configurado, interrompido
manualmente na época 61 (métricas já estáveis e muito acima da meta —
sem sinal de que mais épocas trariam ganho relevante). Melhor checkpoint
salvo na época 43 (`val_dice=0.9529`). Resultado final em
`reports/metrics.json`.

## 7. Avaliação (`src/evaluate.py`)

Métricas finais no conjunto de validação (6 imagens holdout):

| Métrica | Meta | Resultado |
|---|---|---|
| Dice Coefficient | > 0.85 | 0.953 |
| IoU | > 0.75 | 0.910 |

Salvas em `reports/metrics.json`. Visualização qualitativa
(`reports/figures/predictions_grid.png`) compara imagem original,
máscara real e predição do modelo lado a lado para 4 amostras.

## 8. Deploy (`app.py`)

Interface Gradio: upload de imagem de microscopia → máscara binária
predita + sobreposição em vermelho sobre a imagem original, com
percentual de cobertura da máscara.

## 9. Estrutura do projeto

```
Segmentador_Imagens_Medicas/
├── app.py                          # Interface Gradio
├── requirements.txt
├── src/
│   ├── download_data.py            # Download do dataset (Kaggle mirror -> data/raw/)
│   ├── dataset.py                  # Extração dos TIFFs, split, augmentation
│   ├── model.py                    # U-Net
│   ├── losses.py                   # BCE+Dice loss, Dice/IoU
│   ├── train.py                    # Treino
│   └── evaluate.py                 # Avaliação + visualizações
├── data/
│   ├── raw/isbi2012/               # TIFFs originais
│   └── processed/                  # PNGs extraídos (images/masks, train/val/test_unlabeled)
├── models/best_model.pt            # Checkpoint com melhor Dice de validação
├── reports/
│   ├── training_history.csv
│   ├── metrics.json
│   └── figures/predictions_grid.png
├── docs/DOCUMENTACAO_TECNICA.md    # Este documento
└── .claude/launch.json
```

## 10. Reprodutibilidade

```bash
pip install -r requirements.txt
python src/download_data.py
python src/dataset.py           # extrai TIFFs -> PNGs, gera split
python src/train.py --epochs 80 --batch-size 2
python src/evaluate.py
python app.py
```

## 11. Limitações conhecidas

- **Dataset minúsculo** (24 imagens de treino): mesmo com augmentation
  pesado, o modelo tem risco de overfitting mais alto que em datasets
  maiores — Dice/IoU de validação devem ser lidos com essa ressalva.
- **Sem conjunto de teste rotulado**: as métricas reportadas são de
  validação, não de um holdout totalmente independente do processo de
  seleção de checkpoint.
- **Domínio específico**: o modelo foi treinado para segmentar membranas
  celulares em microscopia eletrônica de tecido neuronal. Para outros
  domínios (histopatologia, ressonância, tomografia), é necessário
  retreinar com dados do domínio-alvo — a arquitetura U-Net generaliza,
  os pesos não.
- Treino executado em CPU neste ambiente de desenvolvimento.
