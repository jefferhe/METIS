"""Buffered close-price simulator adapted from the executed RQ1 evaluation.

The simulator preserves historical purchase-slice capping and holdings semantics.
Public metrics include the opening-day commission through normalized NAV.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

def prepare_market(prices: pd.DataFrame, benchmark: pd.DataFrame) -> dict:
    benchmark = benchmark.copy()
    benchmark['date'] = pd.to_datetime(benchmark['date']).dt.normalize()
    bench = benchmark.set_index('date')['benchmark_return'].sort_index()
    if not bench.index.is_unique:
        raise ValueError('Benchmark dates must be unique')
    prices = prices.copy()
    prices['date'] = pd.to_datetime(prices['date']).dt.normalize()
    prices['instrument'] = prices['instrument'].astype(str)
    if prices.duplicated(['date', 'instrument']).any():
        raise ValueError('Price rows must be unique by date and instrument')
    market = {'dates': list(bench.index), 'benchmark': bench}
    for column in ['adjusted_close', 'close', 'factor', 'blocked_buy', 'blocked_sell']:
        market[column] = {
            date: dict(zip(group['instrument'], group[column]))
            for date, group in prices.groupby('date')
        }
    return market

def softmax_weights_capped(scores: np.ndarray, temp: float, max_w: float) -> np.ndarray:
    x = (scores - np.max(scores)) / temp
    w = np.exp(np.clip(x, -30.0, 0.0))
    w = w / w.sum()
    cap = max(max_w, 1.0 / len(w) + 1e-9)
    for _ in range(15):
        over = w > cap
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        under = ~over
        if under.any() and w[under].sum() > 0:
            w[under] += excess * (w[under] / w[under].sum())
        else:
            break
    return w / w.sum()


def simulate_compliant(
    raw_by_day: dict[pd.Timestamp, pd.Series],
    rule: str,  # "buf" or "ndrop"
    topk: int,
    param: int,  # k_out if rule=="buf", n_drop if rule=="ndrop"
    temp: float,
    max_w: float,
    buy_fee: float,
    sell_fee: float,
    initial_cash: float = 10_000_000.0,
    *, market: dict,
):
    all_dates = market['dates']
    close_adj_by_day = market['adjusted_close']
    close_raw_by_day = market['close']
    factor_by_day = market['factor']
    bb_by_day = market['blocked_buy']
    bs_by_day = market['blocked_sell']
    cash = initial_cash
    holdings: dict[str, float] = {}  # instrument -> adjusted shares
    nav_list, ret_list, turn_list, cash_w_list = [], [], [], []
    prev_nav = cash

    for idx, d in enumerate(all_dates):
        c_adj = close_adj_by_day.get(d, {})
        c_raw = close_raw_by_day.get(d, {})
        f_map = factor_by_day.get(d, {})
        bb = bb_by_day.get(d, {})
        bs = bs_by_day.get(d, {})
        can_buy = lambda s: (s in c_adj) and np.isfinite(c_adj[s]) and (c_adj[s] > 0) and (c_raw.get(s, 0) > 0) and (not bb.get(s, True))
        can_sell = lambda s: (s in c_adj) and np.isfinite(c_adj[s]) and (c_adj[s] > 0) and (not bs.get(s, True))

        s_raw = raw_by_day.get(d)
        traded_notional = 0.0
        if s_raw is not None and len(s_raw) > 0:
            vals = s_raw.to_numpy(float)
            std = float(np.nanstd(vals))
            z = (vals - float(np.nanmean(vals))) / (std if std > 1e-12 else 1.0)
            z_map = dict(zip(s_raw.index, z))
            ranked = [k for k, _ in sorted(z_map.items(), key=lambda kv: (-kv[1], kv[0]))]
            rank_pos = {s: r + 1 for r, s in enumerate(ranked)}

            if rule == "buf":
                k_out = param
                to_sell = [s for s in list(holdings.keys()) if (rank_pos.get(s, 10**9) > k_out) and can_sell(s)]
            else:
                n_drop = param
                held_worst = sorted(holdings.keys(), key=lambda s: -rank_pos.get(s, 10**9))
                to_sell = []
                for s in held_worst:
                    if rank_pos.get(s, 10**9) <= topk and len(holdings) <= topk:
                        break
                    if can_sell(s):
                        to_sell.append(s)
                        if len(to_sell) >= n_drop:
                            break

            for s in to_sell:
                sh_adj = holdings.pop(s)
                notional = sh_adj * c_adj[s]
                cash += notional * (1.0 - sell_fee)
                traded_notional += notional

            slots = max(0, topk - len(holdings))
            if slots > 0 and cash > 100.0:
                to_buy = []
                for s in ranked:
                    if s in holdings:
                        continue
                    if can_buy(s):
                        to_buy.append(s)
                        if len(to_buy) == slots:
                            break
                if to_buy:
                    sc = np.array([z_map[s] for s in to_buy], dtype=float)
                    nav_est = cash + sum(sh * c_adj.get(s, 0.0) for s, sh in holdings.items())
                    slice_cap = min(1.0, max_w * nav_est / max(cash, 1.0)) if nav_est > 0 else max_w
                    w_buy = softmax_weights_capped(sc, temp=temp, max_w=slice_cap)
                    avail = cash
                    for s, wi in zip(to_buy, w_buy):
                        budget = min(cash, avail * wi)
                        p_raw = c_raw[s]
                        fac = f_map.get(s, 1.0)
                        n_lots = int(budget // (100.0 * p_raw * (1.0 + buy_fee)))
                        if n_lots <= 0:
                            continue
                        raw_sh = n_lots * 100.0
                        notional = raw_sh * p_raw
                        adj_sh = raw_sh / fac if fac > 0 else raw_sh
                        holdings[s] = adj_sh
                        cash -= notional * (1.0 + buy_fee)
                        traded_notional += notional

        eq_val = sum(sh * c_adj.get(s, 0.0) for s, sh in holdings.items())
        nav = cash + eq_val
        ret_list.append((nav / prev_nav - 1.0) if idx > 0 else 0.0)
        turn_list.append(traded_notional / prev_nav if prev_nav > 0 else 0.0)
        cash_w_list.append(cash / nav if nav > 0 else 0.0)
        nav_list.append(nav / initial_cash)
        prev_nav = nav

    return (
        pd.Series(nav_list, index=all_dates),
        pd.Series(ret_list, index=all_dates),
        pd.Series(turn_list, index=all_dates),
        pd.Series(cash_w_list, index=all_dates),
    )


def portfolio_metrics(nav: pd.Series, benchmark: pd.Series) -> dict:
    returns = nav.pct_change()
    returns.iloc[0] = nav.iloc[0] - 1.0
    benchmark = benchmark.reindex(nav.index)
    if benchmark.isna().any():
        raise ValueError('Benchmark does not cover every account date')
    benchmark_nav = (1.0 + benchmark).cumprod()
    benchmark_nav /= benchmark_nav.iloc[0]
    active = returns - benchmark
    active_std = active.std(ddof=1)
    return {
        'account_dates': len(nav),
        'cumulative_net_return_pct': 100.0 * (nav.iloc[-1] - 1.0),
        'excess_return_pct': 100.0 * (nav.iloc[-1] / benchmark_nav.iloc[-1] - 1.0),
        'annual_ir': float(np.sqrt(252) * active.mean() / active_std) if active_std > 0 else None,
    }
