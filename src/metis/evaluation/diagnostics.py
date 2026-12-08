"""Optional daily decile diagnostics; not the paper portfolio simulator."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from metis.data.io import load_daily_frame
from metis.training.metrics import icir, pearson_corr, rank_corr

def attach_realized_returns(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Attach next-day raw returns and signal-day benchmark weights."""
    if frame.empty:
        return frame.copy()
    required = {"date", "target_date", "instrument"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Prediction frame is missing columns: {missing}")

    portfolio_cfg = config.get("portfolio_evaluation", {})
    table_key = str(portfolio_cfg.get("table", "exposure"))
    return_col = str(portfolio_cfg.get("return_column", "ret"))
    weight_col = str(portfolio_cfg.get("weight_column", "float_market_cap"))
    if table_key not in config["tables"]:
        raise KeyError(f"Unknown portfolio evaluation table key {table_key!r}")

    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["target_date"] = pd.to_datetime(out["target_date"]).dt.normalize()
    start = min(out["date"].min(), out["target_date"].min())
    end = max(out["date"].max(), out["target_date"].max())
    realized = load_daily_frame(
        Path(config["data_root"]),
        config["tables"][table_key],
        start,
        end + pd.Timedelta(days=1),
        ["date", "instrument", return_col, weight_col],
    )
    realized["instrument"] = realized["instrument"].astype(str)
    realized = realized.drop_duplicates(["day", "instrument"], keep="last")

    returns = realized[["day", "instrument", return_col]].rename(
        columns={"day": "target_date", return_col: "raw_return"}
    )
    weights = realized[["day", "instrument", weight_col]].rename(
        columns={"day": "date", weight_col: "benchmark_weight"}
    )
    out = out.merge(returns, on=["target_date", "instrument"], how="left")
    out = out.merge(weights, on=["date", "instrument"], how="left")
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out["target_date"] = out["target_date"].dt.strftime("%Y-%m-%d")
    return out


def _compound_return(values: pd.Series) -> float:
    finite = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if finite.empty:
        return float("nan")
    if bool((finite <= -1.0).any()):
        raise ValueError("Daily raw returns must be greater than -1 for compounding")
    return float(np.prod(1.0 + finite.to_numpy(dtype=np.float64)) - 1.0)


def _annualized_ratio(values: pd.Series) -> float:
    finite = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(finite) < 2:
        return float("nan")
    return float(finite.mean() / (finite.std(ddof=1) + 1e-12) * np.sqrt(252.0))


def _annualize_total_return(total_return: float, periods: int) -> float:
    if periods <= 0 or not np.isfinite(total_return) or total_return <= -1.0:
        return float("nan")
    return float((1.0 + total_return) ** (252.0 / float(periods)) - 1.0)


def _cost_label(cost_bps: float) -> str:
    value = float(cost_bps)
    return f"{value:g}".replace(".", "p") + "bps"


def compute_daily_metrics(
    frame: pd.DataFrame,
    n_groups: int,
    transaction_cost_bps: tuple[float, ...] = (5.0, 10.0, 20.0),
    score_column: str = "score",
    target_column: str = "y",
) -> tuple[pd.DataFrame, dict]:
    if frame.empty:
        return pd.DataFrame(), {}
    if score_column not in frame.columns:
        raise KeyError(f"Prediction frame is missing score column {score_column!r}")

    daily_rows = []
    daily_holdings: dict[object, pd.DataFrame] = {}
    for date, sub in frame.groupby("date", sort=True):
        sub = (
            sub.replace([np.inf, -np.inf], np.nan)
            .dropna(subset=[score_column])
            .copy()
        )
        if len(sub) < max(20, n_groups * 2):
            continue
        sub["group"] = pd.qcut(
            sub[score_column].rank(method="first"),
            q=n_groups,
            labels=False,
            duplicates="drop",
        )
        row = {"date": date, "n": int(len(sub))}

        label_sub = (
            sub.dropna(subset=[target_column])
            if target_column in sub.columns
            else pd.DataFrame()
        )
        if not label_sub.empty:
            row["ic"] = pearson_corr(
                label_sub[score_column].to_numpy(),
                label_sub[target_column].to_numpy(),
            )
            row["rankic"] = rank_corr(
                label_sub[score_column].to_numpy(),
                label_sub[target_column].to_numpy(),
            )

        if {"raw_return", "benchmark_weight"}.issubset(sub.columns):
            portfolio = sub.dropna(subset=["raw_return", "benchmark_weight"]).copy()
            portfolio = portfolio.loc[portfolio["benchmark_weight"] >= 0.0]
            if not portfolio.empty and float(portfolio["benchmark_weight"].sum()) > 0.0:
                low = int(portfolio["group"].min())
                high = int(portfolio["group"].max())
                top_return = float(
                    portfolio.loc[portfolio["group"] == high, "raw_return"].mean()
                )
                bottom_return = float(
                    portfolio.loc[portfolio["group"] == low, "raw_return"].mean()
                )
                benchmark_return = float(
                    np.average(
                        portfolio["raw_return"],
                        weights=portfolio["benchmark_weight"],
                    )
                )
                row.update(
                    {
                        "portfolio_n": int(len(portfolio)),
                        "top_return": top_return,
                        "bottom_return": bottom_return,
                        "long_short_return": top_return - bottom_return,
                        "benchmark_return": benchmark_return,
                        "active_return": top_return - benchmark_return,
                    }
                )
                top = portfolio.loc[
                    portfolio["group"] == high,
                    ["instrument", "raw_return"],
                ].copy()
                if not top.empty:
                    top["target_weight"] = 1.0 / float(len(top))
                    daily_holdings[date] = top
        daily_rows.append(row)

    daily = pd.DataFrame(daily_rows)
    if daily.empty:
        return daily, {}
    summary: dict[str, object] = {
        "days": int(len(daily)),
        "rows": int(frame.shape[0]),
        "metric_rows": int(daily["n"].sum()),
        "return_unit": "decimal",
        "benchmark": "signal-date float-cap-weighted prediction universe",
        "score_column": score_column,
        "target_column": target_column,
    }
    if "rankic" in daily.columns:
        summary.update(
            {
                "ic": float(np.nanmean(daily["ic"])),
                "icir": icir(daily["ic"].to_numpy()),
                "rankic": float(np.nanmean(daily["rankic"])),
                "rankicir": icir(daily["rankic"].to_numpy()),
                "rankicir_ann": icir(
                    daily["rankic"].to_numpy(), annualization=252.0
                ),
            }
        )
    if "active_return" in daily.columns:
        valid = daily.dropna(
            subset=["top_return", "benchmark_return", "active_return"]
        ).copy()
        previous: pd.DataFrame | None = None
        for row_index, row in valid.iterrows():
            current = daily_holdings[row["date"]]
            if previous is None:
                traded_notional = 1.0
                turnover = float("nan")
            else:
                prior_gross = float(
                    np.dot(previous["target_weight"], 1.0 + previous["raw_return"])
                )
                drifted = previous.assign(
                    drifted_weight=(
                        previous["target_weight"] * (1.0 + previous["raw_return"])
                        / prior_gross
                    )
                )[["instrument", "drifted_weight"]]
                target = current[["instrument", "target_weight"]]
                transition = drifted.merge(target, on="instrument", how="outer").fillna(0.0)
                traded_notional = float(
                    np.abs(
                        transition["target_weight"] - transition["drifted_weight"]
                    ).sum()
                )
                turnover = 0.5 * traded_notional
            valid.loc[row_index, "traded_notional"] = traded_notional
            valid.loc[row_index, "turnover"] = turnover
            previous = current

        valid["exit_notional"] = 0.0
        valid.loc[valid.index[-1], "exit_notional"] = 1.0
        daily.loc[
            valid.index,
            ["traded_notional", "turnover", "exit_notional"],
        ] = valid[["traded_notional", "turnover", "exit_notional"]]
        top_total = _compound_return(valid["top_return"])
        benchmark_total = _compound_return(valid["benchmark_return"])
        top_ann = _annualize_total_return(top_total, len(valid))
        benchmark_ann = _annualize_total_return(benchmark_total, len(valid))
        relative_wealth_return = float(
            np.prod(
                (1.0 + valid["top_return"].to_numpy(dtype=np.float64))
                / (1.0 + valid["benchmark_return"].to_numpy(dtype=np.float64))
            )
            - 1.0
        )
        summary.update(
            {
                "portfolio_days": int(len(valid)),
                "portfolio_total_return": top_total,
                "benchmark_total_return": benchmark_total,
                "excess_total_return": top_total - benchmark_total,
                "portfolio_return_ann": top_ann,
                "benchmark_return_ann": benchmark_ann,
                "excess_return_ann": top_ann - benchmark_ann,
                "relative_wealth_return": relative_wealth_return,
                "active_return_mean_daily": float(valid["active_return"].mean()),
                "active_return_std_daily": float(valid["active_return"].std(ddof=1)),
                "information_ratio_ann": _annualized_ratio(valid["active_return"]),
                "top_zero_rate_sharpe_ann": _annualized_ratio(valid["top_return"]),
                "long_short_total_return": _compound_return(valid["long_short_return"]),
                "mean_daily_turnover": float(valid["turnover"].dropna().mean()),
                "annualized_turnover": float(valid["turnover"].dropna().mean() * 252.0),
                "total_traded_notional": float(
                    valid["traded_notional"].sum() + valid["exit_notional"].sum()
                ),
            }
        )
        cost_results: dict[str, dict[str, float]] = {}
        for cost_bps in transaction_cost_bps:
            if cost_bps < 0.0:
                raise ValueError("transaction_cost_bps must be non-negative")
            label = _cost_label(cost_bps)
            rate = float(cost_bps) * 1e-4
            rebalance_cost = rate * valid["traded_notional"]
            net_return = (1.0 - rebalance_cost) * (1.0 + valid["top_return"]) - 1.0
            last_index = net_return.index[-1]
            net_return.loc[last_index] = (
                (1.0 + net_return.loc[last_index])
                * (1.0 - rate * valid.loc[last_index, "exit_notional"])
                - 1.0
            )
            net_active = net_return - valid["benchmark_return"]
            daily.loc[valid.index, f"net_return_{label}"] = net_return
            daily.loc[valid.index, f"net_active_return_{label}"] = net_active
            net_total = _compound_return(net_return)
            net_ann = _annualize_total_return(net_total, len(valid))
            cost_results[label] = {
                "one_way_cost_bps": float(cost_bps),
                "net_portfolio_total_return": net_total,
                "net_excess_total_return": net_total - benchmark_total,
                "net_portfolio_return_ann": net_ann,
                "net_excess_return_ann": net_ann - benchmark_ann,
                "net_information_ratio_ann": _annualized_ratio(net_active),
            }
        summary["transaction_cost_scenarios"] = cost_results
    return daily, summary

