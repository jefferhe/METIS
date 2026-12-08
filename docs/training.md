# Training and evaluation

Install with `python -m pip install -e ".[test]"`. Set `data_root`, `cache.dir`
and external table identifiers in the YAML files. Use a new cache directory for
this release: its manifest identifier is `metis-daily-features-v2`.

```bash
python scripts/build_metis_cache.py --config configs/metis/pretrain.yaml --splits train valid test
torchrun --standalone --nproc_per_node=2 scripts/pretrain_metis.py --config configs/metis/pretrain.yaml
torchrun --standalone --nproc_per_node=2 scripts/finetune_metis.py --config configs/metis/finetune.yaml
python scripts/predict_metis.py --checkpoint outputs/metis/finetune/METIS_best_checkpoint.pt --split test --output outputs/metis/scores.csv
python scripts/evaluate_predictions.py --scores outputs/metis/scores.csv --output-dir outputs/metis/predictive
python scripts/evaluate_portfolio.py --scores outputs/metis/scores.csv --prices /path/to/prices.parquet --benchmark /path/to/csi1000.csv --output-dir outputs/metis/portfolio
```

Pretraining selects minimum validation reconstruction loss. Fine-tuning selects
maximum validation RankIC. `configs/metis/pretrain.yaml` and `finetune.yaml`
contain the paper recipe; `smoke.yaml` is explicitly a small development setup.
The model class, actual training loops and inference implementation all live in
`src/metis`, and can be edited directly.

Inference reads the checkpoint's frozen feature transforms and normalizers.
`--split custom --start YYYY-MM-DD --end YYYY-MM-DD` overrides only its inference
date range. It does not fit normalizers or update model weights.

Archived checkpoint metadata can be converted with `scripts/convert_checkpoint.py`.
Conversion writes a new file and leaves every model-state tensor unchanged.
Result provenance and exact portfolio conventions are described in `protocol.md`.
