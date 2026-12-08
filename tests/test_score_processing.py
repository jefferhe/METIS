from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from bigalpha_fm.data.daily_patch_dataset import DailyPatchBuilder
from bigalpha_fm.training.predict_dynamic_ci import compute_daily_metrics
from bigalpha_fm.training.score_processing import (
    platform_score_numpy,
    platform_score_torch,
)


def test_platform_score_is_style_neutral_and_differentiable():
    generator = torch.Generator().manual_seed(19)
    exposure = torch.randn(256, 10, generator=generator)
    latent = torch.randn(256, generator=generator)
    score = (2.5 * exposure[:, 0] - 1.7 * exposure[:, 4] + latent).requires_grad_()

    residual = platform_score_torch(
        score,
        exposure,
        ridge=1e-8,
        min_obs=50,
    )
    correlations = torch.corrcoef(
        torch.cat((residual[:, None], exposure), dim=1).transpose(0, 1)
    )[0, 1:]
    assert float(correlations.abs().max()) < 1e-5

    loss = residual.square().mean()
    loss.backward()
    assert score.grad is not None
    assert torch.isfinite(score.grad).all()
    assert float(score.grad.abs().sum()) > 0.0


def test_numpy_and_torch_platform_scores_match():
    rng = np.random.default_rng(23)
    score = rng.normal(size=128).astype(np.float32)
    exposure = rng.normal(size=(128, 10)).astype(np.float32)

    expected = platform_score_torch(
        torch.from_numpy(score),
        torch.from_numpy(exposure),
    ).numpy()
    actual = platform_score_numpy(score, exposure)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_metrics_can_use_platform_score_against_raw_next_return():
    rows = []
    for date in ("2024-01-02", "2024-01-03"):
        for index in range(20):
            rows.append(
                {
                    "date": date,
                    "instrument": f"S{index:02d}",
                    "score": float(index),
                    "platform_score": float(index),
                    "y": float(index),
                    "raw_return": float(19 - index) * 0.001,
                    "benchmark_weight": 1.0,
                }
            )
    frame = pd.DataFrame(rows)

    _daily, summary = compute_daily_metrics(
        frame,
        n_groups=2,
        score_column="platform_score",
        target_column="raw_return",
    )

    assert summary["score_column"] == "platform_score"
    assert summary["target_column"] == "raw_return"
    assert summary["rankic"] == -1.0


def test_label_source_selects_exposure_raw_return_table():
    builder = DailyPatchBuilder.__new__(DailyPatchBuilder)
    builder.config = {
        "label": {
            "source": "exposure",
            "mode": "raw_next_return",
        }
    }
    builder.data_root = "/unused"
    builder.tables = {
        "factorlib": "factorlib_table",
        "exposure": "exposure_table",
    }
    builder.label_col = "ret"
    frame = pd.DataFrame(
        {
            "day": pd.to_datetime(["2024-01-03"]),
            "instrument": ["A"],
            "ret": [0.02],
        }
    )

    with patch(
        "bigalpha_fm.data.daily_patch_dataset.load_daily_frame",
        return_value=frame,
    ) as mocked:
        labels = builder._load_labels(
            pd.Timestamp("2024-01-03"),
            pd.Timestamp("2024-01-04"),
        )

    assert mocked.call_args.args[1] == "exposure_table"
    np.testing.assert_allclose(labels["ret"], [0.02])
