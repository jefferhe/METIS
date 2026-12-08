from __future__ import annotations

import json
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd


CACHE_VERSION = "chronoalpha-daily-features-v2"


class CachedDailyFeatureBuilder:
    """Persist one normalized 1-minute tensor per trading day and assemble windows lazily."""

    def __init__(
        self,
        raw_builder,
        cache_dir: str | Path,
        write: bool = True,
        month_workers: int = 1,
        open_day_limit: int = 16,
    ):
        self.raw_builder = raw_builder
        self.cache_dir = Path(cache_dir)
        self.write = bool(write)
        self.month_workers = max(1, int(month_workers))
        self.open_day_limit = max(1, int(open_day_limit))
        self._freq_keys = list(raw_builder.freq_keys)
        self._open_days: OrderedDict[tuple[str, str], tuple[np.ndarray, np.ndarray, dict[str, int]]] = OrderedDict()
        if self.write:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._validate_manifest()

    @property
    def freq_keys(self):
        return self._freq_keys

    def signal_days(self, start: str, end: str) -> list[pd.Timestamp]:
        return self.raw_builder.signal_days(start, end)

    def _manifest_payload(self) -> dict:
        frequencies = {}
        for freq_key in self._freq_keys:
            cfg = self.raw_builder.freq_cfg[freq_key]
            normalizer = self.raw_builder.normalizers[freq_key]
            frequencies[freq_key] = {
                "table": self.raw_builder.tables[freq_key],
                "bars_per_day": int(cfg["bars_per_day"]),
                "session_starts": list(cfg.get("session_starts", [])),
                "session_lengths": [int(value) for value in cfg.get("session_lengths", [])],
                "normalizer_mean": normalizer.mean.tolist(),
                "normalizer_std": normalizer.std.tolist(),
            }
        return {
            "version": CACHE_VERSION,
            "dtype": "float32",
            "data_root": str(self.raw_builder.data_root),
            "feature_names": list(self.raw_builder.transform.feature_names),
            "frequencies": frequencies,
        }

    def _validate_manifest(self) -> None:
        path = self.cache_dir / "manifest.json"
        expected = self._manifest_payload()
        if path.exists():
            actual = json.loads(path.read_text(encoding="utf-8"))
            if actual != expected:
                raise RuntimeError(
                    f"Cache manifest mismatch at {path}; use a new cache directory"
                )
            return
        if not self.write:
            return
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(expected, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)

    def _day_paths(self, freq_key: str, day: pd.Timestamp) -> tuple[Path, Path]:
        day = pd.Timestamp(day).normalize()
        directory = self.cache_dir / freq_key / f"year={day.year:04d}" / f"month={day.month:02d}"
        stem = str(day.date())
        return directory / f"{stem}.x.npy", directory / f"{stem}.instrument.npy"

    def _has_day(self, freq_key: str, day: pd.Timestamp) -> bool:
        x_path, instrument_path = self._day_paths(freq_key, day)
        return x_path.exists() and instrument_path.exists()

    def _write_day(self, freq_key: str, day: pd.Timestamp, payload: dict) -> None:
        x_path, instrument_path = self._day_paths(freq_key, day)
        x_path.parent.mkdir(parents=True, exist_ok=True)
        x = np.asarray(payload["x"], dtype=np.float32)
        instruments = np.asarray(payload["instrument"], dtype=str)
        if x.ndim != 3 or x.shape[0] != instruments.shape[0]:
            raise ValueError(f"Invalid daily cache payload for {freq_key} {day}")

        x_tmp = x_path.with_suffix(".x.npy.tmp")
        instrument_tmp = instrument_path.with_suffix(".instrument.npy.tmp")
        with x_tmp.open("wb") as handle:
            np.save(handle, x, allow_pickle=False)
        with instrument_tmp.open("wb") as handle:
            np.save(handle, instruments, allow_pickle=False)
        instrument_tmp.replace(instrument_path)
        x_tmp.replace(x_path)

    def _load_day(self, freq_key: str, day: pd.Timestamp):
        day_key = str(pd.Timestamp(day).date())
        key = (freq_key, day_key)
        cached = self._open_days.pop(key, None)
        if cached is not None:
            self._open_days[key] = cached
            return cached

        x_path, instrument_path = self._day_paths(freq_key, day)
        x = np.load(x_path, mmap_mode="r", allow_pickle=False)
        instruments = np.load(instrument_path, allow_pickle=False).astype(str)
        if x.ndim != 3 or x.shape[0] != instruments.shape[0]:
            raise RuntimeError(f"Corrupt daily cache entry: {x_path}")
        index = {instrument: idx for idx, instrument in enumerate(instruments.tolist())}
        value = (x, instruments, index)
        self._open_days[key] = value
        while len(self._open_days) > self.open_day_limit:
            self._open_days.popitem(last=False)
        return value

    @staticmethod
    def _month_groups(days: list[pd.Timestamp]) -> list[list[pd.Timestamp]]:
        groups: dict[tuple[int, int], list[pd.Timestamp]] = {}
        for day in sorted({pd.Timestamp(value).normalize() for value in days}):
            groups.setdefault((day.year, day.month), []).append(day)
        return list(groups.values())

    def _build_month(self, freq_key: str, days: list[pd.Timestamp]) -> tuple[int, int]:
        missing = [day for day in days if not self._has_day(freq_key, day)]
        if not missing:
            return 0, len(days)
        payloads = self.raw_builder.build_feature_days(freq_key, missing)
        built = 0
        for day in missing:
            payload = payloads.get(pd.Timestamp(day).normalize())
            if payload is None:
                continue
            if self.write:
                self._write_day(freq_key, day, payload)
            built += 1
        return built, len(days) - len(missing)

    def prebuild(self, split_days: dict[str, list[pd.Timestamp]]) -> None:
        if not self.write:
            raise RuntimeError("Cannot prebuild a read-only daily feature cache")
        signal_days = sorted(
            {pd.Timestamp(day).normalize() for days in split_days.values() for day in days}
        )
        for freq_key in self._freq_keys:
            lookback = int(self.raw_builder.freq_cfg[freq_key]["lookback_days"])
            feature_days = sorted(
                {
                    feature_day
                    for signal_day in signal_days
                    for feature_day in self.raw_builder._lookback_trading_days(signal_day, lookback)
                }
            )
            groups = self._month_groups(feature_days)
            existing = sum(self._has_day(freq_key, day) for day in feature_days)
            print(
                f"daily_cache freq={freq_key} required={len(feature_days)} "
                f"existing={existing} missing={len(feature_days) - existing} "
                f"month_workers={self.month_workers}",
                flush=True,
            )
            if self.month_workers == 1:
                results = [(days, self._build_month(freq_key, days)) for days in groups]
            else:
                results = []
                with ThreadPoolExecutor(max_workers=self.month_workers) as pool:
                    future_to_days = {
                        pool.submit(self._build_month, freq_key, days): days for days in groups
                    }
                    for future in as_completed(future_to_days):
                        results.append((future_to_days[future], future.result()))
            built_total = 0
            for days, (built, reused) in results:
                built_total += built
                first = days[0]
                print(
                    f"daily_cache freq={freq_key} month={first.year:04d}-{first.month:02d} "
                    f"built={built} reused={reused}",
                    flush=True,
                )
            print(
                f"daily_cache_complete freq={freq_key} built={built_total} "
                f"total={len(feature_days)}",
                flush=True,
            )

    def _entries_for_days(self, freq_key: str, days: list[pd.Timestamp]):
        entries = {}
        missing = [day for day in days if not self._has_day(freq_key, day)]
        if missing:
            for month_days in self._month_groups(missing):
                payloads = self.raw_builder.build_feature_days(freq_key, month_days)
                for day, payload in payloads.items():
                    if self.write and payload is not None:
                        self._write_day(freq_key, day, payload)
                    entries[pd.Timestamp(day).normalize()] = payload
        for day in days:
            normalized = pd.Timestamp(day).normalize()
            if self._has_day(freq_key, normalized):
                entries[normalized] = self._load_day(freq_key, normalized)
            elif normalized in entries and entries[normalized] is not None:
                payload = entries[normalized]
                instruments = np.asarray(payload["instrument"], dtype=str)
                index = {instrument: idx for idx, instrument in enumerate(instruments.tolist())}
                entries[normalized] = (np.asarray(payload["x"], dtype=np.float32), instruments, index)
            else:
                return None
        return entries

    def build_day(self, signal_day: pd.Timestamp):
        signal_day = pd.Timestamp(signal_day).normalize()
        target_day = self.raw_builder._target_day(signal_day)
        if target_day is None:
            return None
        candidates = self.raw_builder._candidate_instruments(signal_day, target_day)
        if not candidates:
            return None

        entries_by_freq = {}
        days_by_freq = {}
        for freq_key in self._freq_keys:
            lookback = int(self.raw_builder.freq_cfg[freq_key]["lookback_days"])
            days = self.raw_builder._lookback_trading_days(signal_day, lookback)
            entries = self._entries_for_days(freq_key, days)
            if entries is None:
                return None
            entries_by_freq[freq_key] = entries
            days_by_freq[freq_key] = days

        labels = self.raw_builder.labels[
            self.raw_builder.labels["day"] == target_day
        ].set_index("instrument")[self.raw_builder.label_col]
        platform_alignment = bool(
            getattr(self.raw_builder, "platform_alignment", False)
        )
        score_exposure = (
            self.raw_builder.score_exposure_for_day(signal_day)
            if platform_alignment
            else None
        )
        if platform_alignment and (
            score_exposure is None or score_exposure.empty
        ):
            return None
        names = []
        for instrument in candidates:
            if instrument not in labels.index:
                continue
            value = labels.loc[instrument]
            if not np.isfinite(value):
                continue
            if score_exposure is not None and instrument not in score_exposure.index:
                continue
            available = all(
                instrument in entries_by_freq[freq_key][day][2]
                for freq_key in self._freq_keys
                for day in days_by_freq[freq_key]
            )
            if not available:
                continue
            names.append(instrument)
            if self.raw_builder.max_instruments and len(names) >= int(self.raw_builder.max_instruments):
                break
        if not names:
            return None

        result = {
            "date": signal_day,
            "target_date": target_day,
            "instrument": names,
            "y": labels.loc[names].to_numpy(dtype=np.float32),
        }
        if score_exposure is not None:
            result["score_exposure"] = score_exposure.loc[
                names,
                list(self.raw_builder.score_exposure_cols),
            ].to_numpy(dtype=np.float32)
        for freq_key in self._freq_keys:
            cfg = self.raw_builder.freq_cfg[freq_key]
            bars_per_day = int(cfg["bars_per_day"])
            sequence = np.empty(
                (
                    len(names),
                    len(days_by_freq[freq_key]) * bars_per_day,
                    len(self.raw_builder.transform.feature_names),
                ),
                dtype=np.float32,
            )
            for day_idx, day in enumerate(days_by_freq[freq_key]):
                x, _instruments, index = entries_by_freq[freq_key][day]
                rows = np.fromiter(
                    (index[instrument] for instrument in names),
                    dtype=np.int64,
                    count=len(names),
                )
                start = day_idx * bars_per_day
                sequence[:, start : start + bars_per_day] = x[rows]
            result[f"x_{freq_key}"] = sequence
        return result


__all__ = ["CACHE_VERSION", "CachedDailyFeatureBuilder"]
