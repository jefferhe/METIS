<div align="center">

# METIS

**A Routed Multi-Granularity Transformer for Stock Ranking from High-Frequency Market Data**

Xiangyi He, Yixi Zhou, Ziping Zhao, and Qiao Yang

ShanghaiTech University · Hong Kong Baptist University

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-6d439f.svg)](https://jefferhe.github.io/METIS/)
[![PDF](https://img.shields.io/badge/PDF-Camera--ready-b31b1b.svg)](https://github.com/jefferhe/METIS/blob/gh_pages/static/papers/METIS.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-0f766e.svg)](https://jefferhe.github.io/METIS/)
[![Supplement](https://img.shields.io/badge/PDF-Supplement-6d439f.svg)](supplementary/METIS_Supplement.pdf)

METIS adapts temporal resolution to the market state, turning minute-level prices,
trades, and order-book observations into daily stock rankings.

</div>

<p align="center">
  <img src="assets/metis-overview.png" alt="METIS architecture: market-state routing selects temporal patch experts, fuses their joint embeddings on a native grid, and passes variable-length tokens to a Transformer for daily stock ranking. Masked reconstruction pretraining transfers to ranking fine-tuning." width="96%">
</p>

## Overview

Intraday market information unfolds at uneven time scales. Short liquidity
imbalances call for fine temporal resolution, while quieter intervals can use
coarser patches. Prices, trades, and order-book depth jointly describe the market
state that determines which scales to use.

**METIS** learns input-dependent tokenizations before Transformer encoding:

- **Market-state routing** selects two experts from 5-, 15-, 30-, and 60-minute
  patch scales for each 60-minute region, respecting trading-session boundaries.
- **Joint multivariate embeddings** encode all 27 market variables together
  within each selected patch.
- **Native alignment and clean fusion** combine expert outputs on the finest
  selected grid. A detached controller balances expert selection, while clean
  routing affinities determine fusion weights.
- **Reconstruction pretraining and ranking fine-tuning** train the router,
  experts, and backbone on intraday structure, then adapt the representation to
  daily cross-sectional stock ordering.

Each stock-date input contains five trading days of one-minute observations
(`1,200 × 27`). A RoPE Transformer and learned-query pooling produce one score
per stock.

## Results

On CSI 1000 from **January 2024 to June 2026**, METIS achieves the best RankIC,
RankICIR, and annual portfolio information ratio in the paper's 14-model main
comparison. Selected baselines are shown below.

| Model | RankIC ↑ | RankICIR ↑ | Excess Return ↑ | Annual IR ↑ |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.0899 | 1.7085 | 20.75% | 0.7036 |
| Transformer | 0.1034 | 1.9306 | -8.37% | -0.3176 |
| Pathformer | 0.0982 | 1.8900 | -5.76% | -0.2466 |
| PatchTST | 0.1115 | 2.0871 | 13.12% | 0.2700 |
| **METIS** | **0.1145** | **2.2163** | **70.89%** | **1.6837** |

RankICIR is unannualized. Excess Return is cumulative relative return against
CSI 1000; Annual IR is annualized. All models use the common buffered Top-50
protocol with 1.5 bps commission per side. See the
[paper](https://github.com/jefferhe/METIS/blob/gh_pages/static/papers/METIS.pdf)
for the full comparison, ablations, routing controls, and cost sensitivity.

<p align="center">
  <img src="assets/metis-results.png" alt="Cumulative net and relative portfolio returns from January 2024 to June 2026, comparing METIS with the paper's baselines and CSI 1000." width="96%">
</p>

## Repository Contents

```text
.
|-- README.md
|-- assets/                         # README overview and result figures
|-- src/metis/                 # Model, data, training, and evaluation
|-- configs/
|   |-- metis/                      # Pretraining, fine-tuning, and smoke configs
|   `-- portfolio.yaml              # Paper portfolio protocol
|-- scripts/                        # Cache, training, prediction, and evaluation
|-- tests/                          # Synthetic model and data-contract checks
|-- docs/                           # Data interface, protocol, and validation
`-- supplementary/
    `-- METIS_Supplement.pdf
```

The project website, paper PDF, and website assets live on the
[`gh_pages` branch](https://github.com/jefferhe/METIS/tree/gh_pages).

## Quick Start

Use Python 3.10+ and a PyTorch installation suitable for your CUDA runtime.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
```

### Prepare Data

Supply licensed market records and BARRA-style exposures following the
[data interface](docs/data.md). Set `data_root` and `cache.dir` in
[`pretrain.yaml`](configs/metis/pretrain.yaml) and
[`finetune.yaml`](configs/metis/finetune.yaml) to your local paths. Training-set
statistics are reused for validation and testing.

### Train and Predict

Build the cache, run masked reconstruction pretraining and ranking fine-tuning,
then generate test scores:

```bash
python scripts/build_metis_cache.py --config configs/metis/pretrain.yaml
CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 bash scripts/run_metis_two_stage.sh
python scripts/predict_metis.py --checkpoint outputs/metis/finetune/METIS_best_checkpoint.pt --split test --output outputs/metis/scores.csv
```

Use the validation-selected checkpoint from your run. The released YAMLs define
the paper recipe; [protocol and provenance](docs/protocol.md) documents its
relationship to the archived checkpoint groups used for the reported results.

### Evaluate

Compute daily predictive metrics:

```bash
python scripts/evaluate_predictions.py --scores outputs/metis/scores.csv --output-dir outputs/predictive_metrics
```

Run the portfolio evaluation with scores, prices, and benchmark inputs:

```bash
python scripts/evaluate_portfolio.py --scores /path/to/scores.csv --prices /path/to/prices.parquet --benchmark /path/to/csi1000.csv --output-dir outputs/portfolio
```

The default portfolio uses buffered Top-50 entry, rank-100 exit, 100-share board
lots, directional price limits, score-weighted purchases, and 1.5 bps commission
per side. Input columns and accounting conventions are documented in
[`docs/`](docs/).

## Tests

```bash
python -m pytest -q
PYTHONPATH=src python -m unittest discover -s tests
```

Release validation is recorded in [`docs/validation.json`](docs/validation.json).

## Project Website

Visit **[jefferhe.github.io/METIS](https://jefferhe.github.io/METIS/)** for the
paper, supplement, interactive routing example, and result analyses.

The static website is served from the root of the `gh_pages` branch. To preview
it locally:

```bash
git switch gh_pages
python3 -m http.server 8765 --bind 127.0.0.1
```

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/).

## Citation

If you use METIS, please cite:

```bibtex
@inproceedings{he2027metis,
  title     = {METIS: A Routed Multi-Granularity Transformer for Stock Ranking from High-Frequency Market Data},
  author    = {He, Xiangyi and Zhou, Yixi and Zhao, Ziping and Yang, Qiao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://github.com/jefferhe/METIS}
}
```

## Model API and archived checkpoints

```python
from metis.models import METIS
from metis.utils.config import load_config

config = load_config("configs/metis/finetune.yaml")
model = METIS(config, n_features=27)
```

The state-dict tensor names and architecture identifier are preserved. Prediction
accepts archived routing-config metadata without importing an older package. To
write a separate checkpoint with the current schema:

```bash
python scripts/convert_checkpoint.py --input /path/to/archived.pt --output outputs/metis/converted.pt
```

See [architecture and source map](docs/architecture.md) and
[training/evaluation commands](docs/training.md) before editing the implementation.
