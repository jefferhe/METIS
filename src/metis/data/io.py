from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds


def date_ts(value: str | pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(value).normalize()


def dataset_for_table(data_root: str | Path, table_name: str):
    return ds.dataset(Path(data_root) / table_name, format="parquet", partitioning="hive")


def read_table_filtered(
    data_root: str | Path,
    table_name: str,
    columns: list[str],
    start: pd.Timestamp,
    end_exclusive: pd.Timestamp,
    instruments: list[int] | list[str] | None = None,
) -> pd.DataFrame:
    dataset = dataset_for_table(data_root, table_name)
    flt = (ds.field("date") >= start) & (ds.field("date") < end_exclusive)
    if instruments is not None:
        names = set(dataset.schema.names)
        if "instrument" in names and any(isinstance(value, str) for value in instruments):
            values = [str(value) for value in instruments]
            flt = flt & ds.field("instrument").isin(values)
        elif "instrument_id" in names:
            values = [int(value) for value in instruments]
            flt = flt & ds.field("instrument_id").isin(values)
        else:
            values = [str(value) for value in instruments]
            flt = flt & ds.field("instrument").isin(values)
    table = dataset.to_table(columns=columns, filter=flt)
    frame = table.to_pandas()
    if not frame.empty:
        frame["date"] = pd.to_datetime(frame["date"])
        if "instrument" in frame.columns:
            frame["instrument"] = frame["instrument"].astype(str)
        if "instrument_id" in frame.columns:
            frame["instrument_id"] = frame["instrument_id"].astype(int)
    return frame


def load_daily_frame(
    data_root: str | Path,
    table_name: str,
    start: pd.Timestamp,
    end_exclusive: pd.Timestamp,
    columns: list[str],
) -> pd.DataFrame:
    frame = read_table_filtered(data_root, table_name, columns, start, end_exclusive)
    if frame.empty:
        return frame
    frame["day"] = frame["date"].dt.normalize()
    return frame
