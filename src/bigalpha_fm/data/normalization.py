from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bigalpha_fm.data.features import FeatureTransform
from bigalpha_fm.data.io import dataset_for_table


@dataclass
class Normalizer:
    mean: np.ndarray
    std: np.ndarray

    def apply(self, array: np.ndarray) -> np.ndarray:
        return ((array - self.mean) / self.std).astype(np.float32)

    def to_json(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_json(cls, payload: dict) -> "Normalizer":
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float32),
            std=np.asarray(payload["std"], dtype=np.float32),
        )


def fit_normalizer_for_frequency(
    data_root: str | Path,
    table_name: str,
    transform: FeatureTransform,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    max_rows: int,
    batch_size: int,
) -> Normalizer:
    dataset = dataset_for_table(data_root, table_name)
    import pyarrow.dataset as ds

    flt = (ds.field("date") >= train_start) & (ds.field("date") < train_end + pd.Timedelta(days=1))
    cols = [c for c in transform.required_cols if c not in {"instrument", "instrument_id"}]
    scanner = dataset.scanner(columns=cols, filter=flt, batch_size=batch_size)

    total = 0
    sum_x = np.zeros(transform.n_features, dtype=np.float64)
    sum_x2 = np.zeros(transform.n_features, dtype=np.float64)

    for batch in scanner.to_batches():
        if total >= max_rows:
            break
        frame = batch.to_pandas()
        take = min(len(frame), max_rows - total)
        if take <= 0:
            break
        x = transform.frame_to_features(frame.iloc[:take].copy()).astype(np.float64)
        sum_x += x.sum(axis=0)
        sum_x2 += np.square(x).sum(axis=0)
        total += len(x)

    if total == 0:
        raise RuntimeError(f"No rows available to fit normalizer for {table_name}")

    mean = sum_x / total
    var = np.maximum(sum_x2 / total - np.square(mean), 1e-12)
    return Normalizer(mean.astype(np.float32), np.sqrt(var).astype(np.float32))
