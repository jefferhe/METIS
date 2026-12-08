from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from bigalpha_fm.data.cache import CachedDailyFeatureBuilder
from bigalpha_fm.data.normalization import Normalizer


class _Transform:
    feature_names = ["f0", "f1"]


class _RawBuilder:
    def __init__(self):
        self.freq_keys = ["bar1m"]
        self.freq_cfg = {
            "bar1m": {
                "lookback_days": 2,
                "bars_per_day": 2,
                "session_starts": ["09:31"],
                "session_lengths": [2],
            }
        }
        self.tables = {"bar1m": "bars"}
        self.data_root = Path("/fake/data")
        self.transform = _Transform()
        self.normalizers = {
            "bar1m": Normalizer(
                mean=np.zeros(2, dtype=np.float32),
                std=np.ones(2, dtype=np.float32),
            )
        }
        self.trading_days = list(pd.date_range("2020-01-02", periods=4, freq="D"))
        self.labels = pd.DataFrame(
            {
                "day": [self.trading_days[2], self.trading_days[2]],
                "instrument": ["A", "B"],
                "label": [0.1, -0.2],
            }
        )
        self.label_col = "label"
        self.max_instruments = 2
        self.calls = []

    def signal_days(self, _start, _end):
        return [self.trading_days[1]]

    def _target_day(self, _signal_day):
        return self.trading_days[2]

    def _candidate_instruments(self, _signal_day, _target_day):
        return ["A", "B"]

    def _lookback_trading_days(self, signal_day, lookback):
        idx = self.trading_days.index(pd.Timestamp(signal_day))
        return self.trading_days[idx - lookback + 1 : idx + 1]

    def build_feature_days(self, freq_key, days):
        self.calls.append((freq_key, tuple(days)))
        out = {}
        for day in days:
            ordinal = float(self.trading_days.index(pd.Timestamp(day)) + 1)
            out[pd.Timestamp(day).normalize()] = {
                "instrument": np.asarray(["A", "B"]),
                "x": np.full((2, 2, 2), ordinal, dtype=np.float32),
            }
        return out


def test_daily_feature_cache_builds_once_and_assembles_lookback_window():
    raw = _RawBuilder()
    with tempfile.TemporaryDirectory(prefix="chronoalpha-daily-cache-") as directory:
        cache = CachedDailyFeatureBuilder(raw, directory, write=True, month_workers=1)
        signal_day = raw.trading_days[1]
        cache.prebuild({"train": [signal_day]})
        assert len(raw.calls) == 1

        batch = cache.build_day(signal_day)
        assert batch["instrument"] == ["A", "B"]
        assert batch["x_bar1m"].shape == (2, 4, 2)
        np.testing.assert_allclose(batch["x_bar1m"][:, :2], 1.0)
        np.testing.assert_allclose(batch["x_bar1m"][:, 2:], 2.0)

        x_files = sorted(Path(directory).glob("**/*.x.npy"))
        assert len(x_files) == 2
        assert np.load(x_files[0], mmap_mode="r").shape == (2, 2, 2)

        reopened = CachedDailyFeatureBuilder(raw, directory, write=False)
        reopened.build_day(signal_day)
        assert len(raw.calls) == 1


def test_daily_feature_cache_rejects_manifest_mismatch():
    raw = _RawBuilder()
    with tempfile.TemporaryDirectory(prefix="chronoalpha-manifest-") as directory:
        CachedDailyFeatureBuilder(raw, directory, write=True)
        raw.normalizers["bar1m"] = Normalizer(
            mean=np.ones(2, dtype=np.float32),
            std=np.ones(2, dtype=np.float32),
        )
        try:
            CachedDailyFeatureBuilder(raw, directory, write=False)
        except RuntimeError as exc:
            assert "manifest mismatch" in str(exc).lower()
        else:
            raise AssertionError("Expected a cache manifest mismatch")


def test_daily_feature_cache_builds_months_in_parallel():
    raw = _RawBuilder()
    raw.trading_days = [
        pd.Timestamp("2020-01-30"),
        pd.Timestamp("2020-01-31"),
        pd.Timestamp("2020-02-03"),
        pd.Timestamp("2020-02-04"),
    ]
    raw.labels["day"] = raw.trading_days[2]
    with tempfile.TemporaryDirectory(prefix="chronoalpha-parallel-cache-") as directory:
        cache = CachedDailyFeatureBuilder(raw, directory, write=True, month_workers=2)
        cache.prebuild({"train": [raw.trading_days[2]]})

        assert len(raw.calls) == 2
        assert {pd.Timestamp(days[0]).month for _, days in raw.calls} == {1, 2}
        batch = cache.build_day(raw.trading_days[2])
        assert batch["x_bar1m"].shape == (2, 4, 2)
