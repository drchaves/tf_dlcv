# Funções de Perda Estruturais, Direcionais e Perceptuais sobre o MSLKAD (IEEE ICIP 2026)

Trabalho Final da disciplina de Aprendizado Profundo para Visão Computacional, alinhado ao tópico *Image and Video Filtering, Processing, Restoration, and Enhancement* do **IEEE ICIP 2026**.

- **Artigo e código de referência (ICIP 2026):** C. Zeng *et al.*, *"Multi-Scale Large Kernel Attention for Single-Image Deraining"* (**MSLKAD**), IEEE ICIP 2026 — [`Easesgr/MSLKAD`](https://github.com/Easesgr/MSLKAD).
- **Escopo:** avaliação controlada de variações na função de perda (`baseline`, `loss_edge`, `loss_ssim`, `loss_lpips` e `loss_hybrid`) com ablação de $\lambda \in \{0.05, 0.10\}$ nos benchmarks `Rain100H` e `Rain100L`, mantendo a arquitetura de inferência do MSLKAD inalterada.

---

## Estrutura do Repositório

```text
.
├── MSLKAD/                 # Submódulo oficial Easesgr/MSLKAD (intacto)
├── src/
│   ├── mslkad_adapter.py   # Integração de modelo, otimizador, checkpoints e datasets
│   ├── losses.py           # Perda base MSLKAD + Sobel, MS-SSIM, LPIPS e híbrida
│   ├── metrics.py          # PSNR(Y), SSIM(Y) (ITU-R BT.601), LPIPS, latência CUDA e VRAM
│   └── train_eval.py       # Loop de treino (acumulação de gradiente + AMP) e avaliação
├── scripts/
│   ├── run_rain100h.sh     # Script de reprodução da bateria Rain100H (9 modelos)
│   └── run_rain100l.sh     # Script de reprodução da bateria Rain100L (9 modelos)
├── results/
│   ├── experiments.csv     # Registro consolidado dos 18 experimentos concluídos
│   ├── figures/            # Gráficos comparativos e prancha qualitativa (PDF/PNG)
│   └── tables/             # Tabela LaTeX gerada automaticamente (ablation_results.tex)
├── run_experiments.py      # Orquestrador CLI com retomada automática via CSV
├── plot_results.py         # Geração de gráficos e tabelas LaTeX a partir do CSV
├── paper_draft_ieee.tex    # Código-fonte do relatório em formato IEEE (duas colunas)
├── paper_draft_ieee.pdf    # Relatório compilado (4 páginas)
└── requirements.txt        # Dependências Python
```

---

## Instalação e Preparação

### 1. Clonar com submódulo e instalar dependências
```bash
git clone --recurse-submodules <URL_DO_REPOSITORIO>
cd tf_dlcv
# Caso já tenha clonado sem --recurse-submodules:
git submodule update --init --recursive

pip install -r requirements.txt
```

### 2. Estrutura esperada dos dados (`datasets/`)
Coloque os pares chuvoso/limpo em `datasets/<NomeDataset>/{train,test}/{LR,HR}` (o carregador em `src/mslkad_adapter.py` também reconhece automaticamente subpastas `input/target` ou `rain/norain`):

```text
datasets/
├── Rain100H/
│   ├── train/{LR,HR}
│   └── test/{LR,HR}
└── Rain100L/
    ├── train/{LR,HR}
    └── test/{LR,HR}
```

Os pesos da `VGG19` (`vgg19-dcbb9e9d.pth`) e do `LPIPS` (`AlexNet`) são carregados localmente caso presentes em `MSLKAD/pretrained/` ou baixados automaticamente via `torchvision` / `lpips` na primeira execução.

---

## Execução e Reprodução

```bash
# Validação rápida ponta a ponta (1 época sintética em ~35s):
python run_experiments.py --dry-run

# Reproduzir as baterias completas em GPU de 24 GB (eff_bs = 2 x 4 = 8):
bash scripts/run_rain100h.sh
bash scripts/run_rain100l.sh

# Regenerar figuras e tabela LaTeX a partir de results/experiments.csv:
python plot_results.py --skip-qualitative

# Recompilar o relatório em PDF:
pdflatex paper_draft_ieee.tex && pdflatex paper_draft_ieee.tex
```

`run_experiments.py` verifica `results/experiments.csv` antes de cada rodada e pula automaticamente experimentos já registrados com `status == "completed"` (use `--force` para reexecutar).

---

## Síntese dos Resultados (NVIDIA RTX 3090)

| Variante | $\lambda$ | Rain100H PSNR(Y) | Rain100H SSIM(Y) | Rain100H LPIPS | Rain100L PSNR(Y) | Rain100L SSIM(Y) | Rain100L LPIPS | Latência [ms] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `icip2026_baseline` | -- | 18.70 | 0.6075 | 0.4666 | 27.10 | 0.8501 | 0.2402 | 291.8 |
| `loss_edge_l0p05` | 0.05 | 18.70 | **0.6084** | **0.4660** | 27.15 | 0.8511 | 0.2406 | 291.7 |
| `loss_edge_l0p1` | 0.10 | 18.53 | 0.5994 | 0.4741 | 27.16 | 0.8511 | 0.2403 | 291.6 |
| `loss_ssim_l0p05` | 0.05 | 18.53 | 0.6040 | 0.4703 | 27.28 | 0.8528 | 0.2381 | 292.2 |
| `loss_ssim_l0p1` | 0.10 | 18.37 | 0.5929 | 0.4826 | 27.24 | 0.8541 | 0.2369 | 291.3 |
| `loss_lpips_l0p05` | 0.05 | 18.76 | 0.6049 | 0.4696 | 26.99 | 0.8542 | 0.2341 | 292.1 |
| `loss_lpips_l0p1` | 0.10 | **19.04** | 0.6044 | 0.4709 | 27.16 | 0.8572 | 0.2331 | 293.1 |
| `loss_hybrid_l0p05` | 0.05 | 18.40 | 0.6005 | 0.4726 | 27.05 | 0.8537 | 0.2354 | 292.1 |
| `loss_hybrid_l0p1` | 0.10 | 18.27 | 0.5830 | 0.4927 | **27.32** | **0.8586** | **0.2284** | 292.5 |
