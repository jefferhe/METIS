from __future__ import annotations

import numpy as np
import pandas as pd

from bigalpha_fm.data.daily_patch_dataset import DailyPatchBuilder


class FakeTransform:
    n_features = 1

    def frame_to_features(self, frame: pd.DataFrame) -> np.ndarray:
        values = frame[["value"]].astype("float32").to_numpy()
        return np.nan_to_num(values, nan=0.0)


class IdentityNormalizer:
    def apply(self, value: np.ndarray) -> np.ndarray:
        return value


def test_missing_minute_is_padded_inside_its_day_without_shifting_next_day():
    day0 = pd.Timestamp("2023-07-03")
    day1 = pd.Timestamp("2023-07-04")
    builder = DailyPatchBuilder.__new__(DailyPatchBuilder)
    builder.freq_cfg = {
        "bar1m": {
            "lookback_days": 2,
            "bars_per_day": 6,
            "seq_len": 12,
            "session_starts": ["09:31", "13:01"],
            "session_lengths": [3, 3],
        }
    }
    builder.trading_days = [day0, day1]
    builder.padding_enabled = True
    builder.transform = FakeTransform()
    builder.normalizers = {"bar1m": IdentityNormalizer()}

    timestamps = [
        "2023-07-03 09:31",
        "2023-07-03 09:33",
        "2023-07-03 13:01",
        "2023-07-03 13:02",
        "2023-07-03 13:03",
        "2023-07-04 09:31",
        "2023-07-04 09:32",
        "2023-07-04 09:33",
        "2023-07-04 13:01",
        "2023-07-04 13:02",
        "2023-07-04 13:03",
    ]
    values = [1, 3, 4, 5, 6, 101, 102, 103, 104, 105, 106]
    frame = pd.DataFrame({"date": pd.to_datetime(timestamps), "value": values})
    aligned = builder._align_instrument_sequence(frame, "bar1m", day1)

    assert aligned is not None
    assert aligned.shape == (12, 1)
    assert aligned[:, 0].tolist() == [1, 0, 3, 4, 5, 6, 101, 102, 103, 104, 105, 106]
