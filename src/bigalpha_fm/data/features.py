from __future__ import annotations

import numpy as np
import pandas as pd


class FeatureTransform:
    """Deterministic transforms for BigAlpha stock 1-minute bars."""

    def __init__(self, config: dict):
        feature_cfg = config["features"]
        self.price_cols = list(feature_cfg["price_cols"])
        self.volume_cols = list(feature_cfg["volume_cols"])
        self.num_order_cols = list(feature_cfg.get("num_order_cols", []))
        if not feature_cfg.get("use_num_orders", False):
            self.num_order_cols = []
        self.required_cols = (
            ["date", "instrument", "pre_close"]
            + self.price_cols
            + self.volume_cols
            + self.num_order_cols
        )
        self.feature_names = (
            [f"{col}_rel_pre_close" for col in self.price_cols]
            + [f"log1p_{col}" for col in self.volume_cols]
            + [f"log1p_{col}" for col in self.num_order_cols]
        )

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def frame_to_features(self, frame: pd.DataFrame) -> np.ndarray:
        pre_close = frame["pre_close"].astype("float32").replace(0, np.nan).to_numpy()[:, None]
        price = frame[self.price_cols].astype("float32").to_numpy()
        price_rel = price / pre_close - 1.0

        volume = frame[self.volume_cols].clip(lower=0).astype("float32").to_numpy()
        volume_log = np.log1p(volume)
        pieces = [price_rel, volume_log]
        if self.num_order_cols:
            order_count = frame[self.num_order_cols].clip(lower=0).astype("float32").to_numpy()
            pieces.append(np.log1p(order_count))
        out = np.concatenate(pieces, axis=1)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return out.astype(np.float32)
