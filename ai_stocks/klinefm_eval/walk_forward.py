"""Walk-forward 评估：每 6 个月滚动重训，拼接 OOS 预测后统一计算指标与回测。"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, is_dataclass, replace
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .backtest import (
    BacktestConfig,
    buy_and_hold_backtest,
    run_backtest,
)
from .baselines import BASELINE_NAMES, BUY_AND_HOLD, BaselineSignalStrategy
from .metrics import signal_metrics
from .samples import (
    SampleSet,
    generate_samples,
    load_klinefm_data_module,
    run_leakage_audit,
)

SIGNAL_DEFINITIONS = {
    "rank_ic_mean": "逐日截面 Spearman(score, label) 的均值；label 为 KLineFM 数据层的 excess 标签",
    "icir": "rank_ic_mean / rank_ic_std（日频，未年化）",
    "label_quantile_means": "按 score 分 Q 层后各层 label 均值（低→高）",
    "label_monotonicity": "层序号与层 label 均值的 Spearman 相关",
    "annualized_return": "最高分位等权多头组合扣费后年化收益（T+1 开盘成交）",
    "annualized_excess_return": "最高分位多头年化收益 - 基准指数买入持有年化收益",
    "max_drawdown": "最高分位多头净值最大回撤（min(NAV/cummax(NAV)-1)）",
    "turnover": "年化换手率：Σ|Δw|（双边成交名义/净值）按年化系数折算",
    "quantile_returns": "各分层组合在持有期的等权实际收益均值（低→高）",
    "quantile_spread": "最高层 - 最低层持有期收益",
    "quantile_monotonicity": "层序号与层实际收益均值的 Spearman 相关",
    "long_short_annualized_return": "多空组合（最高层 +1 / 最低层 -1，总敞口 2）扣费后年化收益",
}


@dataclass(frozen=True)
class WalkForwardFold:
    index: int
    eval_start: pd.Timestamp
    eval_end: pd.Timestamp
    train_boundary: pd.Timestamp
    embargo_days: int


@dataclass
class FoldData:
    fold: WalkForwardFold
    train: SampleSet
    eval: SampleSet


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover - torch 为可选运行时
        pass


def plan_walk_forward_folds(
    eval_start: pd.Timestamp | str,
    eval_end: pd.Timestamp | str,
    retrain_every_months: int = 6,
    embargo_days: int = 21,
) -> list[WalkForwardFold]:
    """把评估区间切成每 retrain_every_months 个月一折的 OOS 窗口。"""
    start = pd.Timestamp(eval_start).normalize()
    end = pd.Timestamp(eval_end).normalize()
    if retrain_every_months < 1:
        raise ValueError("retrain_every_months 必须 >= 1")
    if start >= end:
        raise ValueError(f"eval_start={start.date()} 必须早于 eval_end={end.date()}")
    folds: list[WalkForwardFold] = []
    cursor = start
    index = 0
    while cursor < end:
        next_cursor = min(cursor + pd.DateOffset(months=retrain_every_months), end)
        folds.append(
            WalkForwardFold(
                index=index,
                eval_start=cursor,
                eval_end=next_cursor,
                # 折内 cfg.train_end 取 eval_start 前一日，保证 train_end < val_end < test_end
                train_boundary=cursor - pd.Timedelta(days=1),
                embargo_days=int(embargo_days),
            )
        )
        cursor = next_cursor
        index += 1
    return folds


def _fold_cfg(cfg: Any, fold: WalkForwardFold) -> Any:
    """构造折内切分配置：train_end=eval_start-1d, val_end=eval_start, test_end=eval_end。

    生产 DataConfig 要求 train_end < val_end < test_end；time_split 会从 train_end
    再向前留出 embargo 个交易日，val 在两者之间为空，test 从 eval_start 开始。
    """
    if not is_dataclass(cfg):
        raise TypeError("cfg 需为 klinefm_data.DataConfig dataclass 实例")
    train_end = fold.train_boundary.strftime("%Y-%m-%d")
    val_end = fold.eval_start.strftime("%Y-%m-%d")
    test_end = fold.eval_end.strftime("%Y-%m-%d")
    return replace(cfg, train_end=train_end, val_end=val_end, test_end=test_end)


def _is_empty_split_error(exc: ValueError) -> bool:
    message = str(exc)
    return "未生成任何样本" in message or "need at least one array" in message


def _cfg_to_dict(cfg: Any) -> dict[str, Any]:
    if is_dataclass(cfg):
        raw = asdict(cfg)
    elif isinstance(cfg, Mapping):
        raw = dict(cfg)
    else:
        raw = {k: getattr(cfg, k) for k in dir(cfg) if not k.startswith("_") and not callable(getattr(cfg, k))}
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, tuple):
            out[key] = list(value)
        elif isinstance(value, (np.integer, np.floating)):
            out[key] = value.item()
        else:
            out[key] = value
    return out


def _quantiles_to_json(label_spec: Any) -> dict[str, list[float]]:
    quantiles = getattr(label_spec, "quantiles", None)
    if not isinstance(quantiles, Mapping):
        return {}
    return {str(int(h)): [float(v) for v in np.asarray(q).ravel()] for h, q in quantiles.items()}


def _resolve_horizon(cfg: Any, horizon: int | None) -> int:
    horizons = tuple(int(h) for h in getattr(cfg, "horizons", (1, 5, 20)))
    if horizon is None:
        return 5 if 5 in horizons else horizons[len(horizons) // 2]
    if horizon not in horizons:
        raise ValueError(f"horizon={horizon} 不在 cfg.horizons={horizons} 中")
    return int(horizon)


def evaluate_strategies(
    bars: pd.DataFrame,
    cfg: Any,
    strategies: Mapping[str, Any],
    module: Any = None,
    eval_start: pd.Timestamp | str | None = None,
    eval_end: pd.Timestamp | str | None = None,
    retrain_every_months: int = 6,
    cost_bps: float = 10.0,
    holding_days: int | None = None,
    n_quantiles: int = 5,
    horizon: int | None = None,
    seed: int = 42,
    audit: bool = True,
    include_buy_and_hold: bool = True,
    min_train_samples: int = 1,
) -> dict[str, Any]:
    """滚动重训并评估任意实现 fit/score 的策略，返回统一报告字典。"""
    module = module or load_klinefm_data_module()
    audit_result = run_leakage_audit(bars, cfg, module) if audit else {}
    horizons = tuple(int(h) for h in getattr(cfg, "horizons", (1, 5, 20)))
    primary_horizon = _resolve_horizon(cfg, horizon)
    resolved_holding = int(holding_days or primary_horizon)

    start = pd.Timestamp(
        eval_start if eval_start is not None else getattr(cfg, "val_end", "2021-01-01")
    ).normalize()
    end = pd.Timestamp(
        eval_end if eval_end is not None else getattr(cfg, "test_end", "2026-01-01")
    ).normalize()
    folds = plan_walk_forward_folds(
        start, end, retrain_every_months, int(getattr(cfg, "embargo_days", 21))
    )

    trade_dates = pd.DatetimeIndex(
        sorted(pd.to_datetime(pd.Series(bars["trade_date"]).unique()).normalize())
    )
    per_strategy_frames: dict[str, list[pd.DataFrame]] = {name: [] for name in strategies}
    fold_infos: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for fold in folds:
        in_window = trade_dates[(trade_dates >= fold.eval_start) & (trade_dates < fold.eval_end)]
        if len(in_window) == 0:
            skipped.append({"fold": fold.index, "reason": "评估区间无交易日"})
            continue
        past = trade_dates[trade_dates < fold.eval_start]
        min_needed = int(getattr(cfg, "window_len", 0)) + max(horizons) + 2
        if len(past) < min_needed:
            skipped.append({"fold": fold.index, "reason": f"历史交易日不足 {min_needed}"})
            continue

        fold_cfg = _fold_cfg(cfg, fold)
        try:
            train_set = generate_samples(
                module, bars, fold_cfg, "train", horizons=horizons, audit=False
            )
        except ValueError as exc:
            if not _is_empty_split_error(exc):
                raise
            skipped.append({"fold": fold.index, "reason": f"训练样本为空：{exc}"})
            continue
        if len(train_set) < min_train_samples:
            skipped.append({"fold": fold.index, "reason": "训练样本不足"})
            continue
        try:
            eval_set = generate_samples(
                module,
                bars,
                fold_cfg,
                "test",
                label_spec=train_set.label_spec,
                horizons=horizons,
                audit=False,
            )
        except ValueError as exc:
            if not _is_empty_split_error(exc):
                raise
            skipped.append({"fold": fold.index, "reason": f"评估样本为空：{exc}"})
            continue
        if len(eval_set) == 0:
            skipped.append({"fold": fold.index, "reason": "评估样本为空"})
            continue

        fold_infos.append({
            "fold": fold.index,
            "eval_start": fold.eval_start.strftime("%Y-%m-%d"),
            "eval_end": fold.eval_end.strftime("%Y-%m-%d"),
            "train_cutoff_before_embargo": fold.train_boundary.strftime("%Y-%m-%d"),
            "embargo_days": fold.embargo_days,
            "n_train": int(len(train_set)),
            "n_eval": int(len(eval_set)),
            "train_date_min": train_set.meta["date"].min().strftime("%Y-%m-%d"),
            "train_date_max": train_set.meta["date"].max().strftime("%Y-%m-%d"),
            "eval_sample_date_min": eval_set.meta["date"].min().strftime("%Y-%m-%d"),
            "eval_sample_date_max": eval_set.meta["date"].max().strftime("%Y-%m-%d"),
            "label_thresholds": _quantiles_to_json(train_set.label_spec),
        })

        for name, strategy in strategies.items():
            _set_seed(seed + fold.index)
            strategy.fit(train_set)
            scores = np.asarray(strategy.score(eval_set), dtype=np.float64).ravel()
            frame = eval_set.frame(scores, horizon=primary_horizon)
            frame["fold"] = fold.index
            per_strategy_frames[name].append(frame)

    if not fold_infos:
        raise ValueError(
            f"walk-forward 没有任何可用折：eval=[{start.date()}, {end.date()})，"
            f"skipped={skipped}；请检查 bars 日期范围与数据配置"
        )

    strategy_results: dict[str, Any] = {}
    backtest_config = BacktestConfig(
        cost_bps=cost_bps,
        holding_days=resolved_holding,
        n_quantiles=n_quantiles,
    )
    all_dates: list[pd.Timestamp] = []
    backtest_end_dates: list[pd.Timestamp] = []
    for name in strategies:
        oos = pd.concat(per_strategy_frames[name], ignore_index=True)
        if oos.empty:
            raise ValueError(f"策略 {name} 没有 OOS 预测")
        signal = signal_metrics(
            oos["date"], oos["score"], oos["label"],
            symbols=oos["symbol"], n_quantiles=n_quantiles,
        )
        bt = run_backtest(oos[["date", "symbol", "score"]], bars, backtest_config)
        merged: dict[str, Any] = {}
        merged.update(signal)
        merged.update(bt.metrics)
        merged["oos_sample_count"] = int(len(oos))
        merged["oos_signal_days"] = int(oos["date"].nunique())
        strategy_results[name] = merged
        all_dates.extend(oos["date"].tolist())
        backtest_end_dates.append(pd.Timestamp(bt.metrics["end_date"]))

    first_signal_date = min(all_dates) if all_dates else None
    if backtest_end_dates:
        backtest_end = max(backtest_end_dates)
    else:
        window_dates = trade_dates[(trade_dates >= start) & (trade_dates < end)]
        if len(window_dates) < 2:
            raise ValueError(f"评估区间 [{start.date()}, {end.date()}) 内交易日不足")
        first_signal_date = window_dates[0]
        backtest_end = window_dates[-1]
    if first_signal_date is None:
        raise ValueError("无法确定买入持有基线起点")
    bnh = buy_and_hold_backtest(
        bars, start_signal_date=first_signal_date, cost_bps=cost_bps, end_date=backtest_end
    )
    benchmark = {
        "annualized_return": float(bnh.metrics["benchmark_annualized_return"]),
        "max_drawdown": float(bnh.metrics["benchmark_max_drawdown"]),
        "annualized_excess_return": 0.0,
    }
    if include_buy_and_hold:
        bnh_metrics = dict(bnh.metrics)
        bnh_metrics.update({
            "rank_ic_mean": float("nan"),
            "rank_ic_std": float("nan"),
            "icir": float("nan"),
            "ic_positive_ratio": float("nan"),
            "rank_ic_days": 0,
            "label_quantile_means": [],
            "label_quantile_spread": float("nan"),
            "label_monotonicity": float("nan"),
            "label_monotonic_pairs_ratio": float("nan"),
            "label_quantile_days": 0,
            "oos_sample_count": 0,
            "oos_signal_days": 0,
            "supports_signal_metrics": False,
        })
        ordered = {BUY_AND_HOLD: bnh_metrics}
        ordered.update(strategy_results)
        strategy_results = ordered
    else:
        for metrics in strategy_results.values():
            metrics["supports_signal_metrics"] = True
    if include_buy_and_hold:
        for name, metrics in strategy_results.items():
            if name != BUY_AND_HOLD:
                metrics["supports_signal_metrics"] = True

    walk_forward_info = {
        "retrain_every_months": int(retrain_every_months),
        "embargo_days": int(getattr(cfg, "embargo_days", 21)),
        "n_folds": len(fold_infos),
        "folds": fold_infos,
        "skipped_folds": skipped,
    }
    return {
        "meta": {
            "tool": "ai_stocks.klinefm_eval",
            "seed": int(seed),
            "primary_horizon": int(primary_horizon),
            "horizons": list(horizons),
            "eval_start": start.strftime("%Y-%m-%d"),
            "eval_end": end.strftime("%Y-%m-%d"),
            "walk_forward": walk_forward_info,
            "backtest": {
                "execution": "T+1 next_open",
                "cost_bps": float(cost_bps),
                "holding_days": resolved_holding,
                "n_quantiles": int(n_quantiles),
                "turnover_definition": "sum(|w_new - w_old|)",
                "long_short": "top +1 / bottom -1 (gross 2)",
                "annualization": 252,
                "untradable_handling": (
                    "停牌/退市：无当日行情按最后收盘价估值、收益记 0，无法卖出则冻结持仓至可交易或回测结束；"
                    "涨跌停：涨停不可买、跌停不可卖，无法成交仓位维持原权重并受可用资金上限约束"
                ),
            },
            "data_config": _cfg_to_dict(cfg),
            "leakage_audit": audit_result,
            "definitions": SIGNAL_DEFINITIONS,
        },
        "strategies": strategy_results,
        "benchmark": benchmark,
    }


def evaluate_baselines(
    bars: pd.DataFrame,
    cfg: Any,
    module: Any = None,
    baseline_names: tuple[str, ...] | list[str] = BASELINE_NAMES,
    **kwargs: Any,
) -> dict[str, Any]:
    """评估朴素基线：买入持有 + 20 日动量 / 5 日反转 / 均线交叉。"""
    names = list(baseline_names)
    include_buy_and_hold = kwargs.pop("include_buy_and_hold", BUY_AND_HOLD in names)
    strategies = {
        name: BaselineSignalStrategy(name)
        for name in names
        if name != BUY_AND_HOLD
    }
    if not strategies and not include_buy_and_hold:
        raise ValueError("至少需要一个基线策略")
    return evaluate_strategies(
        bars, cfg, strategies, module=module,
        include_buy_and_hold=include_buy_and_hold, **kwargs,
    )
