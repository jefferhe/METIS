from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd

from bigalpha_fm.training.predict_dynamic_ci import (
    attach_realized_returns,
    compute_daily_metrics,
)


def test_attach_realized_returns_uses_target_return_and_signal_date_weight():
    predictions = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-02"],
            "target_date": ["2024-01-03", "2024-01-03"],
            "instrument": ["A", "B"],
            "score": [1.0, 0.0],
        }
    )
    realized = pd.DataFrame(
        {
            "day": pd.to_datetime(
                ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]
            ),
            "instrument": ["A", "B", "A", "B"],
            "ret": [0.0, 0.0, 0.10, -0.10],
            "weights": [0.8, 0.2, 0.1, 0.9],
        }
    )
    config = {
        "data_root": "/unused",
        "tables": {"exposure": "exposure"},
        "portfolio_evaluation": {"weight_column": "weights"},
    }

    with patch(
        "bigalpha_fm.training.predict_dynamic_ci.load_daily_frame",
        return_value=realized,
    ):
        attached = attach_realized_returns(predictions, config)

    np.testing.assert_allclose(attached["raw_return"], [0.10, -0.10])
    np.testing.assert_allclose(attached["benchmark_weight"], [0.8, 0.2])


def test_portfolio_metrics_use_raw_returns_and_report_information_ratio():
    rows = []
    for day_index, date in enumerate(["2024-01-02", "2024-01-03"]):
        for index in range(20):
            is_top_half = index >= 10
            if day_index == 0:
                raw_return = 0.02 if is_top_half else 0.00
            else:
                raw_return = 0.03 if is_top_half else -0.01
            rows.append(
                {
                    "date": date,
                    "target_date": date,
                    "instrument": f"S{index:02d}",
                    "score": float(index),
                    "y": float(index),
                    "raw_return": raw_return,
                    "benchmark_weight": 1.0,
                }
            )
    frame = pd.DataFrame(rows)

    daily, summary = compute_daily_metrics(frame, n_groups=2)

    np.testing.assert_allclose(daily["top_return"], [0.02, 0.03])
    np.testing.assert_allclose(daily["benchmark_return"], [0.01, 0.01])
    np.testing.assert_allclose(daily["active_return"], [0.01, 0.02])
    np.testing.assert_allclose(summary["portfolio_total_return"], 1.02 * 1.03 - 1.0)
    np.testing.assert_allclose(summary["benchmark_total_return"], 1.01**2 - 1.0)
    np.testing.assert_allclose(
        summary["excess_total_return"],
        (1.02 * 1.03 - 1.0) - (1.01**2 - 1.0),
    )
    np.testing.assert_allclose(
        summary["relative_wealth_return"],
        (1.02 * 1.03) / (1.01**2) - 1.0,
    )
    assert summary["rankic"] == 1.0
    assert summary["ic"] == 1.0
    assert "icir" in summary
    assert summary["information_ratio_ann"] > 0.0
    assert "long_short_sharpe_ann" not in summary
    assert summary["mean_daily_turnover"] == 0.0
    expected_net_10bps = (1.0 - 0.001) * 1.02 * 1.03 * (1.0 - 0.001) - 1.0
    np.testing.assert_allclose(
        summary["transaction_cost_scenarios"]["10bps"][
            "net_portfolio_total_return"
        ],
        expected_net_10bps,
    )
    expected_net_ann = (1.0 + expected_net_10bps) ** (252.0 / 2.0) - 1.0
    expected_benchmark_ann = (1.01**2) ** (252.0 / 2.0) - 1.0
    np.testing.assert_allclose(
        summary["transaction_cost_scenarios"]["10bps"][
            "net_excess_return_ann"
        ],
        expected_net_ann - expected_benchmark_ann,
    )


def test_transaction_cost_tracks_complete_portfolio_replacement():
    rows = []
    for day_index, date in enumerate(["2024-01-02", "2024-01-03"]):
        for index in range(20):
            score = float(index) if day_index == 0 else float(19 - index)
            rows.append(
                {
                    "date": date,
                    "target_date": date,
                    "instrument": f"S{index:02d}",
                    "score": score,
                    "y": score,
                    "raw_return": 0.0,
                    "benchmark_weight": 1.0,
                }
            )

    _daily, summary = compute_daily_metrics(pd.DataFrame(rows), n_groups=2)

    np.testing.assert_allclose(summary["mean_daily_turnover"], 1.0)
    np.testing.assert_allclose(summary["total_traded_notional"], 4.0)
    expected_net_10bps = (1.0 - 0.001) * (1.0 - 0.002) * (1.0 - 0.001) - 1.0
    np.testing.assert_allclose(
        summary["transaction_cost_scenarios"]["10bps"][
            "net_portfolio_total_return"
        ],
        expected_net_10bps,
    )
