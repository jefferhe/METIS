from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from bigalpha_fm.data.features import FeatureTransform
from bigalpha_fm.data.io import dataset_for_table, date_ts, load_daily_frame, read_table_filtered
from bigalpha_fm.data.normalization import Normalizer
from bigalpha_fm.training.score_processing import (
    platform_alignment_enabled,
    style_exposure_cols,
)


class DailyPatchBuilder:
    """Build one cross-sectional daily batch at a time.

    Leakage contract:
    - Features use bars with timestamp <= signal_date close only.
    - Labels come from target_day = signal_date + horizon trading days.
    - Normalizers are supplied externally and should be fit on train dates only.
    """

    def __init__(self, config: dict, transform: FeatureTransform, normalizers: dict[str, Normalizer]):
        self.config = config
        self.data_root = Path(config["data_root"])
        self.transform = transform
        self.normalizers = normalizers
        self.freq_cfg = config["frequency"]
        self.freq_keys = list(self.freq_cfg.keys())
        self.tables = config["tables"]
        self.max_instruments = config["universe"].get("max_instruments_per_day")
        self.candidate_buffer_multiplier = int(config["universe"].get("candidate_buffer_multiplier", 4))
        self.label_col = config["label"]["column"]
        self.horizon = int(config["label"]["horizon_trading_days"])
        self.padding_enabled = bool(config.get("data", {}).get("padding", True))
        self.min_real_bars = int(config.get("data", {}).get("min_real_bars", 1))
        self.platform_alignment = platform_alignment_enabled(config)
        self.score_exposure_cols = (
            style_exposure_cols(config) if self.platform_alignment else ()
        )

        start = date_ts(config["dates"]["train_start"])
        date_values = [date_ts(value) for key, value in config["dates"].items() if key.endswith("_end")]
        end = max(date_values)
        self.labels = self._load_labels(start, end + pd.Timedelta(days=10))
        self.universe = self._load_universe(start, end)
        self.score_exposure = self._load_score_exposure(start, end)
        self.trading_days = sorted(self.labels["day"].drop_duplicates().tolist())

    def _load_labels(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        source = str(self.config.get("label", {}).get("source", "factorlib"))
        table = self.tables.get(source, source)
        frame = load_daily_frame(
            self.data_root,
            table,
            start,
            end + pd.Timedelta(days=1),
            ["date", "instrument", self.label_col],
        )
        labels = frame[["day", "instrument", self.label_col]].dropna().copy()
        mode = self.config.get("label", {}).get("mode", "raw_next_return")
        if mode == "raw_next_return":
            return labels
        if mode == "daily_demean_return":
            return self._daily_demean_labels(labels)
        if mode == "exposure_residual_return":
            return self._exposure_residual_labels(labels, start, end)
        raise ValueError(f"Unknown label mode {mode}")

    def _daily_demean_labels(self, labels: pd.DataFrame) -> pd.DataFrame:
        labels[self.label_col] = labels[self.label_col] - labels.groupby("day")[self.label_col].transform("mean")
        return labels.dropna()

    def _auto_exposure_cols(self) -> list[str]:
        dataset = dataset_for_table(self.data_root, self.tables["exposure"])
        skip = {"date", "instrument", "year", "month", "ret", "weights", "float_market_cap"}
        cols = []
        for field in dataset.schema:
            if field.name in skip:
                continue
            if pa.types.is_integer(field.type) or pa.types.is_floating(field.type):
                cols.append(field.name)
        return cols

    def _exposure_residual_labels(
        self,
        labels: pd.DataFrame,
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> pd.DataFrame:
        residual_cfg = self.config.get("residualization", {})
        cols = residual_cfg.get("exposure_cols", "auto")
        if cols == "auto":
            cols = self._auto_exposure_cols()
        cols = list(cols)
        if not cols:
            return self._daily_demean_labels(labels)

        exposure = load_daily_frame(
            self.data_root,
            self.tables["exposure"],
            start,
            end + pd.Timedelta(days=1),
            ["date", "instrument"] + cols,
        )
        merged = labels.merge(exposure[["day", "instrument"] + cols], on=["day", "instrument"], how="left")
        min_obs = int(residual_cfg.get("min_obs", 50))
        ridge = float(residual_cfg.get("ridge", 1e-6))
        pieces = []
        for day, sub in merged.groupby("day", sort=True):
            y = sub[self.label_col].astype("float64").to_numpy()
            x = sub[cols].astype("float64").replace([np.inf, -np.inf], np.nan)
            valid = np.isfinite(y) & x.notna().all(axis=1).to_numpy()
            if valid.sum() < max(min_obs, len(cols) + 2):
                out = sub.loc[np.isfinite(y), ["day", "instrument", self.label_col]].copy()
                out[self.label_col] = out[self.label_col] - out[self.label_col].mean()
                pieces.append(out)
                continue

            x_values = x.loc[valid].to_numpy()
            x_mean = x_values.mean(axis=0, keepdims=True)
            x_std = x_values.std(axis=0, keepdims=True) + 1e-12
            x_values = (x_values - x_mean) / x_std
            x_design = np.concatenate([np.ones((x_values.shape[0], 1)), x_values], axis=1)
            y_values = y[valid]
            lhs = x_design.T @ x_design + ridge * np.eye(x_design.shape[1])
            lhs[0, 0] -= ridge
            beta = np.linalg.solve(lhs, x_design.T @ y_values)
            resid = y_values - x_design @ beta

            out = sub.loc[valid, ["day", "instrument"]].copy()
            out[self.label_col] = resid.astype(np.float32)
            pieces.append(out)
        return pd.concat(pieces, ignore_index=True).dropna()

    def _load_score_exposure(
        self,
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> pd.DataFrame | None:
        if not self.platform_alignment:
            return None
        frame = load_daily_frame(
            self.data_root,
            self.tables["exposure"],
            start,
            end + pd.Timedelta(days=1),
            ["date", "instrument", *self.score_exposure_cols],
        )
        frame["instrument"] = frame["instrument"].astype(str)
        frame = frame[
            ["day", "instrument", *self.score_exposure_cols]
        ].drop_duplicates(["day", "instrument"], keep="last")
        return frame.set_index(["day", "instrument"]).sort_index()

    def score_exposure_for_day(
        self,
        signal_day: pd.Timestamp,
    ) -> pd.DataFrame | None:
        if self.score_exposure is None:
            return None
        day = pd.Timestamp(signal_day).normalize()
        try:
            frame = self.score_exposure.xs(day, level="day")
        except KeyError:
            return pd.DataFrame(columns=self.score_exposure_cols)
        values = frame.loc[:, list(self.score_exposure_cols)].astype("float64")
        valid = np.isfinite(values.to_numpy()).all(axis=1)
        return values.loc[valid]

    def _load_universe(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        frame = load_daily_frame(
            self.data_root,
            self.tables["instruments"],
            start,
            end + pd.Timedelta(days=1),
            ["date", "instrument"],
        )
        return frame[["day", "instrument"]].drop_duplicates()

    def signal_days(self, start: str, end: str) -> list[pd.Timestamp]:
        lo, hi = date_ts(start), date_ts(end)
        days = [d for d in self.trading_days if lo <= d <= hi]
        max_idx = len(self.trading_days) - self.horizon - 1
        min_idx = max(int(cfg["lookback_days"]) for cfg in self.freq_cfg.values()) - 1
        return [d for d in days if min_idx <= self.trading_days.index(d) <= max_idx]

    def _target_day(self, signal_day: pd.Timestamp) -> pd.Timestamp | None:
        try:
            idx = self.trading_days.index(signal_day)
        except ValueError:
            return None
        target_idx = idx + self.horizon
        if target_idx >= len(self.trading_days):
            return None
        return self.trading_days[target_idx]

    def _feature_start_day(self, signal_day: pd.Timestamp, lookback_days: int) -> pd.Timestamp:
        idx = self.trading_days.index(signal_day)
        start_idx = max(0, idx - lookback_days + 1)
        return self.trading_days[start_idx]

    def _candidate_instruments(self, signal_day: pd.Timestamp, target_day: pd.Timestamp) -> list[str]:
        universe = self.universe.loc[self.universe["day"] == signal_day, "instrument"].astype(str)
        labels = self.labels.loc[self.labels["day"] == target_day, "instrument"].astype(str)
        names = sorted(set(universe).intersection(set(labels)))
        if self.max_instruments:
            # Load a larger candidate pool, then truncate after history checks.
            # Truncating before the lookback check can make a day disappear just
            # because the first N codes have insufficient high-frequency history.
            names = names[: int(self.max_instruments) * max(1, self.candidate_buffer_multiplier)]
        return names

    def _lookback_trading_days(
        self,
        signal_day: pd.Timestamp,
        lookback_days: int,
    ) -> list[pd.Timestamp]:
        idx = self.trading_days.index(signal_day)
        days = self.trading_days[idx - lookback_days + 1 : idx + 1]
        if len(days) != lookback_days:
            raise ValueError(
                f"Expected {lookback_days} trading days ending at {signal_day}, got {len(days)}"
            )
        return days

    def _expected_bar_index(self, day: pd.Timestamp, cfg: dict) -> pd.DatetimeIndex | None:
        starts = cfg.get("session_starts")
        lengths = cfg.get("session_lengths")
        if starts is None or lengths is None:
            return None
        if len(starts) != len(lengths):
            raise ValueError("session_starts and session_lengths must have the same length")
        pieces = []
        for start, length in zip(starts, lengths):
            start_time = pd.Timestamp(str(start)).time()
            session_start = pd.Timestamp.combine(pd.Timestamp(day).date(), start_time)
            pieces.append(pd.date_range(session_start, periods=int(length), freq="min"))
        index = pieces[0]
        for piece in pieces[1:]:
            index = index.append(piece)
        if len(index) != int(cfg["bars_per_day"]):
            raise ValueError("Configured trading sessions must produce bars_per_day timestamps")
        return index

    def _align_instrument_sequence(
        self,
        sub: pd.DataFrame,
        freq_key: str,
        signal_day: pd.Timestamp,
    ) -> np.ndarray | None:
        cfg = self.freq_cfg[freq_key]
        lookback_days = int(cfg["lookback_days"])
        bars_per_day = int(cfg["bars_per_day"])
        expected_days = self._lookback_trading_days(signal_day, lookback_days)
        sub = sub.copy()
        sub["date"] = pd.to_datetime(sub["date"])
        sub["_day"] = sub["date"].dt.normalize()
        aligned_days = []
        for day in expected_days:
            rows = sub.loc[sub["_day"] == pd.Timestamp(day).normalize()].copy()
            rows = rows.sort_values("date").drop_duplicates("date", keep="last")
            expected_index = self._expected_bar_index(day, cfg)
            if expected_index is not None:
                rows = rows.drop(columns=["_day"]).set_index("date").reindex(expected_index)
                if not self.padding_enabled and rows.isna().all(axis=1).any():
                    return None
                rows = rows.reset_index().rename(columns={"index": "date"})
            elif len(rows) != bars_per_day:
                if not self.padding_enabled:
                    return None
                rows = rows.drop(columns=["_day"]).iloc[:bars_per_day]
                rows = rows.reindex(range(bars_per_day))
            else:
                rows = rows.drop(columns=["_day"])
            features = self.transform.frame_to_features(rows)
            aligned_days.append(self.normalizers[freq_key].apply(features))
        sequence = np.concatenate(aligned_days, axis=0).astype(np.float32, copy=False)
        if sequence.shape != (int(cfg["seq_len"]), self.transform.n_features):
            raise ValueError(f"Day-aligned sequence has unexpected shape {sequence.shape}")
        return sequence

    def _build_feature_day_from_frame(
        self,
        frame: pd.DataFrame,
        freq_key: str,
        day: pd.Timestamp,
    ) -> dict | None:
        cfg = self.freq_cfg[freq_key]
        expected_index = self._expected_bar_index(day, cfg)
        if expected_index is None:
            raise ValueError("Daily feature cache requires explicit trading sessions")
        if frame.empty:
            return None

        rows = frame.copy()
        rows["date"] = pd.to_datetime(rows["date"])
        rows["instrument"] = rows["instrument"].astype(str)
        rows = rows.loc[rows["date"].isin(expected_index)]
        rows = rows.sort_values(["instrument", "date"]).drop_duplicates(
            ["instrument", "date"],
            keep="last",
        )
        if rows.empty:
            return None

        counts = rows.groupby("instrument", sort=False).size()
        if self.padding_enabled:
            valid = counts[counts >= self.min_real_bars]
        else:
            valid = counts[counts == len(expected_index)]
        instruments = sorted(valid.index.astype(str).tolist())
        if not instruments:
            return None

        rows = rows.loc[rows["instrument"].isin(instruments)]
        full_index = pd.MultiIndex.from_product(
            [instruments, expected_index],
            names=["instrument", "date"],
        )
        aligned = (
            rows.set_index(["instrument", "date"])
            .reindex(full_index)
            .reset_index()
        )
        features = self.transform.frame_to_features(aligned)
        normalized = self.normalizers[freq_key].apply(features)
        x = normalized.reshape(
            len(instruments),
            int(cfg["bars_per_day"]),
            self.transform.n_features,
        )
        return {
            "instrument": np.asarray(instruments, dtype=str),
            "x": x.astype(np.float32, copy=False),
        }

    def build_feature_days(
        self,
        freq_key: str,
        days: list[pd.Timestamp],
    ) -> dict[pd.Timestamp, dict | None]:
        normalized_days = sorted({pd.Timestamp(day).normalize() for day in days})
        if not normalized_days:
            return {}
        frame = read_table_filtered(
            self.data_root,
            self.tables[freq_key],
            self.transform.required_cols,
            normalized_days[0],
            normalized_days[-1] + pd.Timedelta(days=1),
            instruments=None,
        )
        requested = set(normalized_days)
        out: dict[pd.Timestamp, dict | None] = {day: None for day in normalized_days}
        if frame.empty:
            return out
        frame["date"] = pd.to_datetime(frame["date"])
        frame["_day"] = frame["date"].dt.normalize()
        for day, rows in frame.groupby("_day", sort=False):
            normalized = pd.Timestamp(day).normalize()
            if normalized in requested:
                out[normalized] = self._build_feature_day_from_frame(
                    rows.drop(columns=["_day"]),
                    freq_key,
                    normalized,
                )
        return out


    def _load_freq_sequences(
        self,
        freq_key: str,
        signal_day: pd.Timestamp,
        instruments: list[str],
    ) -> dict[str, np.ndarray]:
        cfg = self.freq_cfg[freq_key]
        seq_len = int(cfg["seq_len"])
        start_day = self._feature_start_day(signal_day, int(cfg["lookback_days"]))
        if not instruments:
            return {}
        frame = read_table_filtered(
            self.data_root,
            self.tables[freq_key],
            self.transform.required_cols,
            start_day,
            signal_day + pd.Timedelta(days=1),
            instruments,
        )
        if frame.empty and not self.padding_enabled:
            return {}

        if not frame.empty:
            frame = frame.sort_values(["instrument", "date"])
        out: dict[str, np.ndarray] = {}
        instrument_set = set(instruments)
        for instrument, sub in frame.groupby("instrument", sort=False):
            instrument = str(instrument)
            if instrument not in instrument_set:
                continue
            if len(sub) < self.min_real_bars:
                continue
            x = self._align_instrument_sequence(sub, freq_key, signal_day)
            if x is None:
                continue
            out[instrument] = x

        if self.padding_enabled and self.min_real_bars <= 0:
            zeros = np.zeros((seq_len, self.transform.n_features), dtype=np.float32)
            for instrument in instruments:
                out.setdefault(instrument, zeros)
        return out

    def build_day(self, signal_day: pd.Timestamp):
        target_day = self._target_day(signal_day)
        if target_day is None:
            return None

        instruments = self._candidate_instruments(signal_day, target_day)
        if not instruments:
            return None

        freq_seqs = {}
        for freq_key in self.freq_keys:
            freq_seqs[freq_key] = self._load_freq_sequences(freq_key, signal_day, instruments)
        labels = self.labels[self.labels["day"] == target_day].set_index("instrument")[self.label_col]
        score_exposure = self.score_exposure_for_day(signal_day)
        if self.platform_alignment and (score_exposure is None or score_exposure.empty):
            return None

        names, freq_arrays, y = [], {freq_key: [] for freq_key in self.freq_keys}, []
        for instrument in instruments:
            if not all(instrument in freq_seqs[freq_key] for freq_key in self.freq_keys):
                continue
            if instrument not in labels.index:
                continue
            value = labels.loc[instrument]
            if not np.isfinite(value):
                continue
            if score_exposure is not None and instrument not in score_exposure.index:
                continue
            names.append(instrument)
            for freq_key in self.freq_keys:
                freq_arrays[freq_key].append(freq_seqs[freq_key][instrument])
            y.append(float(value))
            if self.max_instruments and len(names) >= int(self.max_instruments):
                break

        if not names:
            return None

        result = {
            "date": signal_day,
            "target_date": target_day,
            "instrument": names,
            "y": np.asarray(y, dtype=np.float32),
        }
        if score_exposure is not None:
            result["score_exposure"] = score_exposure.loc[
                names,
                list(self.score_exposure_cols),
            ].to_numpy(dtype=np.float32)
        for freq_key in self.freq_keys:
            result[f"x_{freq_key}"] = np.stack(freq_arrays[freq_key]).astype(np.float32)
        return result
