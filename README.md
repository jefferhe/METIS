# METIS

Implementation accompanying **METIS: A Routed Multi-Granularity Transformer for Stock Ranking from High-Frequency Market Data** (AAAI 2027).

METIS ranks eligible stocks daily using five trading days of one-minute market observations. A market-state router selects two temporal patch experts per 60-minute region. Selected experts jointly embed market variables and fuse on the finest selected grid. A RoPE Transformer and learned-query pooling produce one score per stock.

## Repository layout

```text
src/bigalpha_fm/      model, data processing and training implementation
configs/metis/       masked pretraining, ranking fine-tuning and smoke configurations
configs/portfolio.yaml  current paper portfolio protocol
scripts/             cache construction, training, prediction and portfolio entry points
evaluation/          portable portfolio simulator and metrics
tests/               synthetic model and data-contract checks
docs/                data interface and paper-protocol alignment
supplementary/       supplementary PDF
```

Internal compatibility modules retain their historical names to support the existing model state layout. The public training entry points use METIS.

## Installation

Use Python 3.10+ and a PyTorch installation suitable for the available CUDA runtime.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Training and prediction

Set data_root and cache.dir in configs/metis/pretrain.yaml and finetune.yaml. Supply licensed market data following [the data interface](docs/data.md).

```bash
python scripts/build_metis_cache.py --config configs/metis/pretrain.yaml
CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 bash scripts/run_metis_two_stage.sh
python scripts/predict_metis.py --checkpoint outputs/metis/finetune/METIS_best_checkpoint.pt --split test --output outputs/metis/scores.csv
```

Checkpoint paths should refer to the validation-selected outputs of the corresponding run. See [protocol and provenance](docs/protocol.md) for the distinction between the paper recipe and archived multi-year result groups.

## Portfolio evaluation

```bash
python scripts/evaluate_portfolio.py --scores /path/to/scores.csv --prices /path/to/prices.parquet --benchmark /path/to/csi1000.csv --output-dir outputs/portfolio
```

The default uses buffered Top-50 entry, rank-100 exit, board lots, directional price limits, score-weighted purchases and 1.5-bps commission per side. Input columns and accounting conventions are documented in docs/.

Daily predictive metrics can be evaluated separately with:

```bash
python scripts/evaluate_predictions.py --scores outputs/metis/scores.csv --output-dir outputs/predictive_metrics
```

The independent evaluators implement the current paper's reported metric definitions. The prediction entry point also retains historical diagnostic summaries for compatibility.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

## Supplement

[Download supplementary material](supplementary/METIS_Supplement.pdf).

Raw market data requires a separate license. The repository contains implementation and the paper recipe. Release validation is recorded in docs/validation.json.

## Project website (gh_pages branch)

The paper project page is served from `index.html` at the repository root, adapted from the provided Academic Project Website Template. All styles, scripts, figures, and PDFs are local assets; the page needs no build step.

```bash
python3 -m http.server 8765 --bind 127.0.0.1
```

Open http://127.0.0.1:8765/. The page includes the camera-ready paper at `static/papers/METIS.pdf`, the released supplement, paper figures, an illustrative routing interaction, and a copyable BibTeX citation. The paper PDF was compiled from the local `cm_version/main.tex` sources; Figures 3 and 4 were exported from that compiled PDF.

For a future GitHub Pages release, publish the `gh_pages` branch from `/ (root)`. `.nojekyll` allows the static assets to be served directly. The intended public URL is https://jefferhe.github.io/METIS/. Local preparation does not enable Pages or push the branch.
