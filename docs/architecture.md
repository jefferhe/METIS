# METIS architecture and implementation map

This repository implements the daily-ranking model described in the AAAI 2027
camera-ready paper. It does not include the competition TCN branch or the
competition's 30-minute VWAP target.

| Stage | Implementation | Contract |
| --- | --- | --- |
| Input transforms | `src/metis/data/features.py` | 14 price fields relative to previous close; log1p of 13 activity fields |
| Normalization | `src/metis/data/normalization.py` | Training-set statistics reused outside training |
| Daily windows and targets | `src/metis/data/daily_patch_dataset.py` | Five days, 1,200 minute slots, 27 fields; next-trading-day residualized return |
| Feature cache | `src/metis/data/cache.py` | Normalized daily arrays; routing remains in the model |
| Model | `src/metis/models/metis.py::METIS` | Top-2 routing, native-grid alignment/fusion, RoPE encoder, query pooling and score head |
| Reconstruction | `src/metis/training/pretrain_metis.py` | Masking before routing/patch construction; length-specific reconstruction |
| Ranking | `src/metis/training/finetune_metis.py` | Date-wise cross-sectional loss and optimizer/balance updates |
| Ranking losses | `src/metis/training/losses.py` | Standardized regression, rank-correlation alignment and sampled pairwise order |
| Prediction | `src/metis/training/predict_metis.py` | Frozen checkpoint to per-stock daily scores |
| Account simulation | `src/metis/evaluation/portfolio.py` | Camera-ready buffered Top-50 trading protocol |

Each 60-minute session-local region selects two experts from 5, 15, 30 and 60
minutes. Selection uses the balance-adjusted logits; fusion normalizes clean
affinities over the selected experts. The finest selected expert determines the
native grid. Ancestor lookup aligns each coarser embedding to that grid.

The four-layer encoder uses width 192, six attention heads, feed-forward width
512, dropout 0.1 and source-minute midpoint RoPE. Learned-query pooling and the
ranking head produce one scalar per stock. State-dict keys are unchanged by the
package refactor, so the same weights compute the same function.

The `tables:` entries name external data tables. These are data-source
identifiers, not Python package names or model implementations.
