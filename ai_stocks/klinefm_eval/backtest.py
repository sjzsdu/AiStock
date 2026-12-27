"""T+1 成交、扣费、停牌/涨跌停约束下的组合回测。

口径：
- 信号在 t 日收盘后生成，t+1 个交易日开盘价成交（execution="next_open"）；
- 换手率 turnover = Σ|w_new - w_old|（买卖双边成交名义 / 净值），成本 = turnover * cost_bps；
- 多头组合为预测分最高分位等权、满仓；多空组合为最高分位 +1、最低分位 -1（总敞口 2）；
- 分层组合收益按每个持有期（open → 下一调仓 open）等权计算，用于单调性检验。
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


@dataclass(frozen=True)
class BacktestConfig:
    cost_bps: float = 10.0
    holding_days: int = 5
    n_quantiles: int = 5
    annualization: int = 252
    execution: str = "next_open"

    def __post_init__(self) -> None:
        if self.cost_bps < 0:
            raise ValueError("cost_bps 不能为负")
        if self.holding_days < 1:
            raise ValueError("holding_days 必须 >= 1")
        if self.n_quantiles < 2:
            raise ValueError("n_quantiles 必须 >= 2")
        if self.execution != "next_open":
            raise ValueError("当前仅支持 execution='next_open'（T+1 次日开盘成交）")


@dataclass
class BacktestResult:
    metrics: dict[str, Any]
    daily: pd.DataFrame
    quantile_returns: list[float] = field(default_factory=list)
    rebalance_info: list[dict[str, Any]] = field(default_factory=list)


REQUIRED_BAR_COLUMNS = (
    "trade_date", "symbol", "open", "high", "low", "close", "volume",
    "adj_factor", "is_suspended", "limit_up", "limit_down", "bench_close",
)


def _normalize_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    mapping = {
        "true": True, "false": False, "1": True, "0": False,
        "yes": True, "no": False, "是": True, "否": False,
    }
    return series.map(
        lambda v: v if isinstance(v, (bool, np.bool_)) else mapping.get(str(v).strip().lower(), bool(v))
    ).astype(bool)


class _BarsView:
    """只读行情索引：PIT 复权价与可交易标记。"""

    def __init__(self, bars: pd.DataFrame) -> None:
        missing = [c for c in REQUIRED_BAR_COLUMNS if c not in bars.columns]
        if missing:
            raise ValueError(f"bars 缺少列：{missing}")
        df = bars.copy()
        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.normalize()
        df["symbol"] = df["symbol"].astype(str)
        for col in ("is_suspended", "limit_up", "limit_down"):
            df[col] = _normalize_bool(df[col])
        df = df.sort_values(["symbol", "trade_date"]).drop_duplicates(
            ["symbol", "trade_date"], keep="last"
        )
        adj = df["adj_factor"].astype(float)
        if (adj <= 0).any():
            raise ValueError("adj_factor 必须为正")
        df["open_adj"] = df["open"].astype(float) * adj
        df["close_adj"] = df["close"].astype(float) * adj
        df = df[(df["open_adj"] > 0) & (df["close_adj"] > 0)]

        self.calendar = pd.DatetimeIndex(sorted(df["trade_date"].unique()))
        if len(self.calendar) < 2:
            raise ValueError("bars 至少需要两个交易日")
        self.cal_pos = {d: i for i, d in enumerate(self.calendar)}
        bench = df.groupby("trade_date")["bench_close"].first().reindex(self.calendar)
        if bench.isna().any() or (bench.astype(float) <= 0).any():
            raise ValueError("bench_close 缺失或非正")
        self.bench_close = bench.astype(float)

        self.by_symbol: dict[str, dict[pd.Timestamp, tuple[float, float, bool, bool, bool]]] = {}
        self.symbol_dates: dict[str, list[pd.Timestamp]] = {}
        for symbol, group in df.groupby("symbol", sort=False):
            rows = {
                row.trade_date: (
                    float(row.open_adj), float(row.close_adj),
                    bool(row.is_suspended), bool(row.limit_up), bool(row.limit_down),
                )
                for row in group.itertuples(index=False)
            }
            symbol = str(symbol)
            self.by_symbol[symbol] = rows
            self.symbol_dates[symbol] = sorted(rows)


def _bar(view: _BarsView, symbol: str, date: pd.Timestamp):
    return view.by_symbol.get(symbol, {}).get(date)


def _can_trade(view: _BarsView, symbol: str, date: pd.Timestamp, direction: str) -> bool:
    row = _bar(view, symbol, date)
    if row is None or row[2]:
        return False
    if direction == "buy":
        return not row[3]
    if direction == "sell":
        return not row[4]
    raise ValueError(f"未知交易方向：{direction}")


def _price_at(view: _BarsView, symbol: str, date: pd.Timestamp, use_open: bool) -> float | None:
    rows = view.by_symbol.get(symbol)
    if not rows:
        return None
    row = rows.get(date)
    if row is not None and not row[2]:
        price = row[0] if use_open else row[1]
        if price > 0:
            return price
    dates = view.symbol_dates[symbol]
    idx = bisect.bisect_right(dates, date) - 1
    if idx < 0:
        return None
    fallback = rows[dates[idx]][1]
    return fallback if fallback > 0 else None


def select_rebalance_signal_dates(
    signal_dates: list[pd.Timestamp] | pd.DatetimeIndex,
    calendar: pd.DatetimeIndex,
    holding_days: int,
) -> list[pd.Timestamp]:
    """在信号日中选择间隔至少 holding_days 个交易日的调仓日。"""
    cal_pos = {d: i for i, d in enumerate(calendar)}
    valid = sorted({pd.Timestamp(d).normalize() for d in signal_dates if pd.Timestamp(d).normalize() in cal_pos})
    chosen: list[pd.Timestamp] = []
    last_pos: int | None = None
    for date in valid:
        pos = cal_pos[date]
        if last_pos is None or pos - last_pos >= holding_days:
            chosen.append(date)
            last_pos = pos
    return chosen


def _bucket_frame(group: pd.DataFrame, n_quantiles: int) -> pd.DataFrame | None:
    g = group[np.isfinite(group["score"].to_numpy(dtype=float))].copy()
    if len(g) < n_quantiles:
        return None
    if g["score"].nunique() < 2:
        return None
    order = np.lexsort((g["symbol"].astype(str).to_numpy(), g["score"].to_numpy(dtype=float)))
    g = g.iloc[order].reset_index(drop=True)
    g["bucket"] = (np.arange(len(g)) * n_quantiles) // len(g)
    return g


def _build_targets(
    signals: pd.DataFrame, view: _BarsView, config: BacktestConfig
) -> tuple[
    dict[pd.Timestamp, dict[str, float]],
    dict[pd.Timestamp, dict[str, float]],
    dict[pd.Timestamp, list[dict[str, float]]],
    list[dict[str, Any]],
]:
    df = signals.copy()
    if not {"date", "symbol", "score"}.issubset(df.columns):
        raise ValueError("signals 必须包含 date, symbol, score 三列")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["symbol"] = df["symbol"].astype(str)
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df[np.isfinite(df["score"])].drop_duplicates(["date", "symbol"], keep="last")
    grouped = {date: group for date, group in df.groupby("date", sort=True)}
    chosen = select_rebalance_signal_dates(
        list(grouped.keys()), view.calendar, config.holding_days
    )

    top_targets: dict[pd.Timestamp, dict[str, float]] = {}
    ls_targets: dict[pd.Timestamp, dict[str, float]] = {}
    layer_targets: dict[pd.Timestamp, list[dict[str, float]]] = {}
    infos: list[dict[str, Any]] = []

    for signal_date in chosen:
        pos = view.cal_pos[signal_date]
        if pos + 1 >= len(view.calendar):
            continue
        exec_date = view.calendar[pos + 1]
        buckets = _bucket_frame(grouped[signal_date], config.n_quantiles)
        if buckets is None:
            continue

        layers: list[dict[str, float]] = []
        for bucket in range(config.n_quantiles):
            members = sorted(buckets.loc[buckets["bucket"] == bucket, "symbol"].tolist())
            buyable = [s for s in members if _can_trade(view, s, exec_date, "buy")]
            if buyable:
                w = 1.0 / len(buyable)
                layers.append({s: w for s in buyable})
            else:
                layers.append({})

        top_targets[exec_date] = layers[-1]
        bottom_members = sorted(buckets.loc[buckets["bucket"] == 0, "symbol"].tolist())
        shortable = [s for s in bottom_members if _can_trade(view, s, exec_date, "sell")]
        ls: dict[str, float] = {}
        for symbol, weight in layers[-1].items():
            ls[symbol] = ls.get(symbol, 0.0) + weight
        if shortable:
            w_short = 1.0 / len(shortable)
            for symbol in shortable:
                ls[symbol] = ls.get(symbol, 0.0) - w_short
        ls_targets[exec_date] = {s: w for s, w in ls.items() if abs(w) > 1e-12}
        layer_targets[exec_date] = layers
        infos.append({
            "signal_date": signal_date,
            "exec_date": exec_date,
            "n_symbols": int(len(buckets)),
        })
    return top_targets, ls_targets, layer_targets, infos


def _reconcile(
    drifted: dict[str, float],
    desired: dict[str, float],
    view: _BarsView,
    exec_date: pd.Timestamp,
    gross_budget: float,
) -> tuple[dict[str, float], float]:
    keys = sorted(set(drifted) | set(desired))
    locked: dict[str, float] = {}
    free_targets: dict[str, float] = {}
    for symbol in keys:
        current = float(drifted.get(symbol, 0.0))
        target = float(desired.get(symbol, 0.0))
        diff = target - current
        if abs(diff) <= 1e-12:
            if abs(current) > 1e-12:
                locked[symbol] = current
            continue
        direction = "buy" if diff > 0 else "sell"
        if _can_trade(view, symbol, exec_date, direction):
            if abs(target) > 1e-12:
                free_targets[symbol] = target
        elif abs(current) > 1e-12:
            locked[symbol] = current  # 停牌/涨跌停无法卖出或买入，维持原仓位

    locked_gross = sum(abs(w) for w in locked.values())
    free_gross = sum(abs(w) for w in free_targets.values())
    available = max(0.0, gross_budget - locked_gross)
    scale = min(1.0, available / free_gross) if free_gross > 1e-12 else 1.0
    exec_weights: dict[str, float] = {}
    for symbol, weight in locked.items():
        if abs(weight) > 1e-12:
            exec_weights[symbol] = weight
    for symbol, weight in free_targets.items():
        scaled = weight * scale
        if abs(scaled) > 1e-12:
            exec_weights[symbol] = exec_weights.get(symbol, 0.0) + scaled
    turnover = sum(abs(exec_weights.get(s, 0.0) - drifted.get(s, 0.0)) for s in keys)
    return exec_weights, float(turnover)


def _simulate(
    view: _BarsView,
    targets: dict[pd.Timestamp, dict[str, float]],
    config: BacktestConfig,
    start_idx: int,
    end_idx: int,
    gross_budget: float,
) -> pd.DataFrame:
    cost_rate = config.cost_bps / 10_000.0
    calendar = view.calendar
    nav = 1.0
    weights: dict[str, float] = {}
    last_close: dict[str, float] = {}
    rows: list[dict[str, Any]] = []

    for idx in range(start_idx, end_idx + 1):
        date = calendar[idx]
        overnight_ret = 0.0
        drifted: dict[str, float] = {}
        if weights:
            r_over: dict[str, float] = {}
            for symbol, weight in weights.items():
                row = _bar(view, symbol, date)
                prev_close = last_close.get(symbol)
                if row is None or row[2] or prev_close is None or prev_close <= 0:
                    r = 0.0
                else:
                    r = row[0] / prev_close - 1.0
                r_over[symbol] = r
                overnight_ret += weight * r
            denom = 1.0 + overnight_ret
            for symbol, weight in weights.items():
                drifted[symbol] = weight * (1.0 + r_over[symbol]) / denom
            nav *= denom

        turnover = 0.0
        cost = 0.0
        if date in targets:
            active, turnover = _reconcile(drifted, targets[date], view, date, gross_budget)
            cost = turnover * cost_rate
            nav *= (1.0 - cost)
        else:
            active = drifted

        intra_ret = 0.0
        intra_r: dict[str, float] = {}
        for symbol, weight in active.items():
            row = _bar(view, symbol, date)
            if row is None or row[2] or row[0] <= 0 or row[1] <= 0:
                r = 0.0
            else:
                r = row[1] / row[0] - 1.0
            intra_r[symbol] = r
            intra_ret += weight * r
        denom = 1.0 + intra_ret
        nav *= denom

        new_weights: dict[str, float] = {}
        for symbol, weight in active.items():
            nw = weight * (1.0 + intra_r.get(symbol, 0.0)) / denom
            if abs(nw) > 1e-12:
                new_weights[symbol] = nw
        weights = new_weights
        for symbol in set(active) | set(weights):
            row = _bar(view, symbol, date)
            if row is not None and row[1] > 0:
                last_close[symbol] = row[1]

        rows.append({
            "date": date,
            "nav": float(nav),
            "turnover": float(turnover),
            "cost": float(cost),
            "n_positions": int(sum(1 for w in active.values() if abs(w) > 1e-12)),
        })
    return pd.DataFrame(rows)


def _max_drawdown(nav: np.ndarray) -> float:
    if len(nav) == 0:
        return float("nan")
    peaks = np.maximum.accumulate(nav)
    return float(np.min(nav / peaks - 1.0))


def _nav_metrics(
    daily: pd.DataFrame,
    benchmark_nav: pd.Series,
    config: BacktestConfig,
    n_rebalances: int,
) -> dict[str, float | int]:
    nav = daily["nav"].to_numpy(dtype=float)
    bench = benchmark_nav.to_numpy(dtype=float)
    n = len(nav)
    periods = max(n - 1, 1)
    ann = config.annualization

    def cagr(values: np.ndarray) -> float:
        if len(values) == 0 or values[-1] <= 0:
            return float("nan")
        return float(values[-1] ** (ann / periods) - 1.0)

    strategy_ann = cagr(nav)
    bench_ann = cagr(bench)
    rets = np.zeros(n, dtype=float)
    if n > 1:
        rets[1:] = np.diff(nav) / nav[:-1]
    vol = float(np.std(rets, ddof=1) * np.sqrt(ann)) if n > 2 else float("nan")
    total_turnover = float(daily["turnover"].sum())
    return {
        "annualized_return": strategy_ann,
        "benchmark_annualized_return": bench_ann,
        "annualized_excess_return": strategy_ann - bench_ann,
        "max_drawdown": _max_drawdown(nav),
        "benchmark_max_drawdown": _max_drawdown(bench),
        "annualized_volatility": vol,
        "turnover": float(total_turnover * ann / periods),
        "turnover_per_rebalance": float(total_turnover / n_rebalances) if n_rebalances else 0.0,
        "total_turnover": total_turnover,
        "total_cost": float(daily["cost"].sum()),
        "n_rebalances": int(n_rebalances),
        "n_days": int(n),
    }


def _quantile_period_returns(
    view: _BarsView,
    layer_targets: dict[pd.Timestamp, list[dict[str, float]]],
    end_date: pd.Timestamp,
    n_quantiles: int,
) -> list[float]:
    exec_dates = sorted(layer_targets.keys())
    if not exec_dates:
        return [float("nan")] * n_quantiles
    period_returns = np.full((len(exec_dates), n_quantiles), np.nan, dtype=float)
    for i, exec_date in enumerate(exec_dates):
        exit_date = exec_dates[i + 1] if i + 1 < len(exec_dates) else end_date
        layers = layer_targets[exec_date]
        for q, weights in enumerate(layers):
            if not weights:
                period_returns[i, q] = 0.0
                continue
            rets = []
            for symbol, weight in weights.items():
                entry = _price_at(view, symbol, exec_date, use_open=True)
                exit_price = _price_at(view, symbol, exit_date, use_open=(i + 1 < len(exec_dates)))
                if entry is None or exit_price is None:
                    continue
                rets.append(weight * (exit_price / entry - 1.0))
            period_returns[i, q] = float(np.sum(rets)) if rets else 0.0
    means = np.nanmean(period_returns, axis=0)
    return [float(v) for v in means]


def _monotonicity(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    valid = np.isfinite(arr)
    if valid.sum() < 2 or np.allclose(arr[valid], arr[valid][0]):
        return float("nan"), float("nan")
    corr = spearmanr(np.arange(len(arr))[valid], arr[valid]).statistic
    mono = float(corr) if np.isfinite(corr) else float("nan")
    pairs = float(np.mean(np.diff(arr[valid]) > 0)) if valid.sum() > 1 else float("nan")
    return mono, pairs


def run_backtest(
    signals: pd.DataFrame,
    bars: pd.DataFrame,
    config: BacktestConfig = BacktestConfig(),
) -> BacktestResult:
    """执行多分位多头与多空回测，返回指标、日度净值与调仓信息。"""
    view = _BarsView(bars)
    top_targets, ls_targets, layer_targets, rebalance_info = _build_targets(signals, view, config)
    if not rebalance_info:
        raise ValueError("没有可执行的调仓日：请检查信号日期、持有期与行情日期是否覆盖")

    first_signal = rebalance_info[0]["signal_date"]
    last_signal = rebalance_info[-1]["signal_date"]
    start_idx = view.cal_pos[first_signal]
    end_idx = min(len(view.calendar) - 1, view.cal_pos[last_signal] + 1 + config.holding_days)
    end_date = view.calendar[end_idx]

    top_daily = _simulate(view, top_targets, config, start_idx, end_idx, gross_budget=1.0)
    ls_daily = _simulate(view, ls_targets, config, start_idx, end_idx, gross_budget=2.0)
    top_targets = {d: w for d, w in top_targets.items() if d <= end_date}
    ls_targets = {d: w for d, w in ls_targets.items() if d <= end_date}
    layer_targets = {d: w for d, w in layer_targets.items() if d <= end_date}

    bench = view.bench_close.reindex(top_daily["date"]).ffill()
    benchmark_nav = bench / float(bench.iloc[0])
    top_daily["benchmark_nav"] = benchmark_nav.to_numpy()
    top_daily["benchmark_return"] = benchmark_nav.pct_change().fillna(0.0).to_numpy()
    top_daily["long_short_nav"] = ls_daily["nav"].to_numpy()

    top_metrics = _nav_metrics(top_daily, benchmark_nav, config, len(top_targets))
    ls_metrics = _nav_metrics(ls_daily, benchmark_nav * 0.0 + 1.0, config, len(ls_targets))

    quantile_returns = _quantile_period_returns(
        view, layer_targets, end_date, config.n_quantiles
    )
    spread = float(quantile_returns[-1] - quantile_returns[0])
    mono, pairs = _monotonicity(quantile_returns)

    metrics: dict[str, Any] = dict(top_metrics)
    metrics.update({
        "long_short_annualized_return": float(ls_metrics["annualized_return"]),
        "long_short_max_drawdown": float(ls_metrics["max_drawdown"]),
        "long_short_annualized_volatility": float(ls_metrics["annualized_volatility"]),
        "long_short_turnover": float(ls_metrics["turnover"]),
        "long_short_turnover_per_rebalance": float(ls_metrics["turnover_per_rebalance"]),
        "long_short_total_cost": float(ls_metrics["total_cost"]),
        "quantile_returns": quantile_returns,
        "quantile_spread": spread,
        "quantile_monotonicity": mono,
        "quantile_monotonic_pairs_ratio": pairs,
        "start_date": first_signal.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
    })
    return BacktestResult(
        metrics=metrics,
        daily=top_daily,
        quantile_returns=quantile_returns,
        rebalance_info=rebalance_info,
    )


def buy_and_hold_backtest(
    bars: pd.DataFrame,
    start_signal_date: pd.Timestamp | str,
    cost_bps: float = 10.0,
    annualization: int = 252,
    end_date: pd.Timestamp | str | None = None,
) -> BacktestResult:
    """买入持有基线：T+1 开盘等权买入全体可交易股票，持有至区间结束，不中途调仓。"""
    view = _BarsView(bars)
    start_date = pd.Timestamp(start_signal_date).normalize()
    if start_date not in view.cal_pos:
        # 对齐到不早于 start 的首个交易日
        later = [d for d in view.calendar if d >= start_date]
        if not later:
            raise ValueError(f"start_signal_date={start_date} 超出行情范围")
        start_date = later[0]
    start_idx = view.cal_pos[start_date]
    if end_date is None:
        end_idx = len(view.calendar) - 1
    else:
        end_ts = pd.Timestamp(end_date).normalize()
        end_idx = min(view.cal_pos.get(end_ts, len(view.calendar) - 1), len(view.calendar) - 1)
    if start_idx + 1 > end_idx:
        raise ValueError("买入持有区间不足两个交易日")

    exec_date = view.calendar[start_idx + 1]
    universe = sorted(
        s for s in view.by_symbol if _can_trade(view, s, exec_date, "buy")
    )
    if not universe:
        raise ValueError("首个执行日没有可买入标的")
    entry_prices = {
        s: _price_at(view, s, exec_date, use_open=True) for s in universe
    }
    entry_prices = {s: p for s, p in entry_prices.items() if p is not None and p > 0}
    if not entry_prices:
        raise ValueError("首个执行日缺少有效开盘价")
    weights = {s: 1.0 / len(entry_prices) for s in entry_prices}
    cost_rate = cost_bps / 10_000.0
    nav_after_entry = 1.0 - cost_rate  # 初始建仓换手 = 1.0

    last_close: dict[str, float] = {}
    nav_rows: list[dict[str, Any]] = []
    nav = 1.0
    cost_total = 0.0
    for idx in range(start_idx, end_idx + 1):
        date = view.calendar[idx]
        if idx == start_idx:
            nav_rows.append({"date": date, "nav": 1.0, "turnover": 0.0, "cost": 0.0, "n_positions": 0})
            continue
        gross_mult = 0.0
        for symbol, weight in weights.items():
            row = _bar(view, symbol, date)
            if row is not None and row[1] > 0:
                last_close[symbol] = row[1]
            px = last_close.get(symbol, entry_prices[symbol])
            gross_mult += weight * (px / entry_prices[symbol])
        if idx == start_idx + 1:
            nav = nav_after_entry * gross_mult
            cost_total = cost_rate
            turnover = 1.0
            cost = cost_rate
        else:
            nav = nav_after_entry * gross_mult
            turnover = 0.0
            cost = 0.0
        nav_rows.append({
            "date": date, "nav": float(nav), "turnover": float(turnover),
            "cost": float(cost), "n_positions": len(weights),
        })

    daily = pd.DataFrame(nav_rows)
    bench = view.bench_close.reindex(daily["date"]).ffill()
    benchmark_nav = bench / float(bench.iloc[0])
    daily["benchmark_nav"] = benchmark_nav.to_numpy()
    daily["benchmark_return"] = benchmark_nav.pct_change().fillna(0.0).to_numpy()

    config = BacktestConfig(
        cost_bps=cost_bps, holding_days=max(end_idx - start_idx, 1),
        n_quantiles=2, annualization=annualization,
    )
    base = _nav_metrics(daily, benchmark_nav, config, n_rebalances=1)
    base.update({
        "long_short_annualized_return": float("nan"),
        "long_short_max_drawdown": float("nan"),
        "long_short_annualized_volatility": float("nan"),
        "long_short_turnover": float("nan"),
        "long_short_turnover_per_rebalance": float("nan"),
        "long_short_total_cost": float("nan"),
        "quantile_returns": [],
        "quantile_spread": float("nan"),
        "quantile_monotonicity": float("nan"),
        "quantile_monotonic_pairs_ratio": float("nan"),
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": daily["date"].iloc[-1].strftime("%Y-%m-%d"),
        "total_cost": float(cost_total),
    })
    return BacktestResult(
        metrics=base,
        daily=daily,
        quantile_returns=[],
        rebalance_info=[{"signal_date": start_date, "exec_date": exec_date, "n_symbols": len(weights)}],
    )
