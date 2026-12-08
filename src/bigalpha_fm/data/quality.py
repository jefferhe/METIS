from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from bigalpha_fm.data.daily_patch_dataset import DailyPatchBuilder
from bigalpha_fm.data.io import read_table_filtered


@dataclass
class DayCoverage:
    signal_day: str
    target_day: str | None
    universe: int
    labels: int
    candidates: int
    has_all: int
    selected: int
    missing_all: int
    buildable: bool
    freq_counts: dict[str, int]
    freq_missing: dict[str, int]

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class TrainingCoverageProfiler:
    """Profile whether daily training samples can be built before training.

    This checks coverage at the tensor-construction level, not just raw table
    row counts. A day is buildable only if enough instruments have every
    configured lookback window plus a target label.
    """

    def __init__(self, builder: DailyPatchBuilder):
        self.builder = builder
        self.config = builder.config
        self.data_root = Path(self.config["data_root"])

    def profile_days(self, days: list[pd.Timestamp], progress_every: int = 5) -> pd.DataFrame:
        records = []
        total = len(days)
        for step, day in enumerate(days, 1):
            records.append(self.profile_day(day).to_dict())
            if progress_every > 0 and (step % progress_every == 0 or step == total):
                print(f"coverage step={step}/{total} day={day.date()}", flush=True)
        return pd.DataFrame.from_records(records)

    def profile_day(self, signal_day: pd.Timestamp) -> DayCoverage:
        target_day = self.builder._target_day(signal_day)
        if target_day is None:
            return DayCoverage(
                signal_day=str(signal_day.date()),
                target_day=None,
                universe=0,
                labels=0,
                candidates=0,
                has_all=0,
                selected=0,
                missing_all=0,
                buildable=False,
                freq_counts={},
                freq_missing={},
            )

        universe = self.builder.universe.loc[
            self.builder.universe["day"] == signal_day, "instrument"
        ].astype(str)
        labels = self.builder.labels.loc[
            self.builder.labels["day"] == target_day, "instrument"
        ].astype(str)
        candidates = self.builder._candidate_instruments(signal_day, target_day)
        if not candidates:
            return DayCoverage(
                signal_day=str(signal_day.date()),
                target_day=str(target_day.date()),
                universe=int(universe.nunique()),
                labels=int(labels.nunique()),
                candidates=0,
                has_all=0,
                selected=0,
                missing_all=0,
                buildable=False,
                freq_counts={},
                freq_missing={},
            )

        ok_sets = {
            freq_key: self._instruments_with_full_window(freq_key, signal_day, candidates)
            for freq_key in self.builder.freq_keys
        }
        has_all = set(candidates).intersection(set(labels))
        for ok in ok_sets.values():
            has_all = has_all.intersection(ok)
        max_instruments = self.builder.max_instruments
        selected = len(has_all) if not max_instruments else min(len(has_all), int(max_instruments))
        candidate_set = set(candidates)
        union_ok = set()
        for ok in ok_sets.values():
            union_ok = union_ok.union(ok)
        freq_counts = {freq_key: len(ok) for freq_key, ok in ok_sets.items()}
        freq_missing = {freq_key: len(candidate_set.difference(ok)) for freq_key, ok in ok_sets.items()}
        return DayCoverage(
            signal_day=str(signal_day.date()),
            target_day=str(target_day.date()),
            universe=int(universe.nunique()),
            labels=int(labels.nunique()),
            candidates=len(candidates),
            has_all=len(has_all),
            selected=selected,
            missing_all=len(candidate_set.difference(union_ok)),
            buildable=selected > 0,
            freq_counts=freq_counts,
            freq_missing=freq_missing,
        )

    def _instruments_with_full_window(
        self,
        freq_key: str,
        signal_day: pd.Timestamp,
        instruments: list[str],
    ) -> set[str]:
        freq_cfg = self.builder.freq_cfg[freq_key]
        seq_len = int(freq_cfg["seq_len"])
        start_day = self.builder._feature_start_day(signal_day, int(freq_cfg["lookback_days"]))
        instruments_for_filter: list[int] | list[str] = instruments
        columns = ["date", "instrument"]
        if self.builder.tables[freq_key] == self.builder.tables.get("bar1m") and self.builder.instrument_to_id:
            instruments_for_filter = [
                self.builder.instrument_to_id[name]
                for name in instruments
                if name in self.builder.instrument_to_id
            ]
            columns = ["date", "instrument_id"]
        if not instruments_for_filter:
            return set()
        frame = read_table_filtered(
            self.data_root,
            self.builder.tables[freq_key],
            columns,
            start_day,
            signal_day + pd.Timedelta(days=1),
            instruments_for_filter,
        )
        if frame.empty:
            return set()
        if "instrument_id" in frame.columns:
            counts = frame.groupby("instrument_id", sort=False)["date"].size()
            ids = counts[counts >= seq_len].index.astype(int)
            return {
                self.builder.id_to_instrument[int(instrument_id)]
                for instrument_id in ids
                if int(instrument_id) in self.builder.id_to_instrument
            }
        counts = frame.groupby("instrument", sort=False)["date"].size()
        return set(counts[counts >= seq_len].index.astype(str))


def summarize_coverage(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {"days": 0, "buildable_days": 0, "build_rate": 0.0}
    by_year = []
    for year, sub in frame.groupby(frame["signal_day"].str.slice(0, 4), sort=True):
        by_year.append(
            {
                "year": year,
                "days": int(len(sub)),
                "buildable_days": int(sub["buildable"].sum()),
                "build_rate": float(sub["buildable"].mean()),
                "mean_selected": float(sub["selected"].mean()),
                "mean_has_all": float(sub["has_all"].mean()),
            }
        )
    by_month = []
    for month, sub in frame.groupby(frame["signal_day"].str.slice(0, 7), sort=True):
        by_month.append(
            {
                "month": month,
                "days": int(len(sub)),
                "buildable_days": int(sub["buildable"].sum()),
                "build_rate": float(sub["buildable"].mean()),
                "mean_selected": float(sub["selected"].mean()),
                "mean_has_all": float(sub["has_all"].mean()),
            }
        )
    return {
        "days": int(len(frame)),
        "buildable_days": int(frame["buildable"].sum()),
        "build_rate": float(frame["buildable"].mean()),
        "mean_selected": float(frame["selected"].mean()),
        "mean_candidates": float(frame["candidates"].mean()),
        "mean_has_all": float(frame["has_all"].mean()),
        "by_year": by_year,
        "by_month": by_month,
    }
