"""P1 验证集评估：模型与朴素基线在同一验证样本、同一指标/回测口径下对比。

模型打分口径：超额收益回归头在主 horizon（默认 5 日）的输出作为横截面排序分；
指标与组合回测复用 ``ai_stocks.klinefm_eval``（逐日 RankIC/ICIR、分层标签均值、
T+1 次日开盘成交、10bps 单边成本、停牌/涨跌停约束），不另立口径。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ai_stocks.klinefm_eval.backtest import (
    BacktestConfig,
    buy_and_hold_backtest,
    run_backtest,
)
from ai_stocks.klinefm_eval.baselines import (
    BUY_AND_HOLD,
    SIGNAL_BASELINE_NAMES,
    BaselineSignalStrategy,
)
from ai_stocks.klinefm_eval.metrics import signal_metrics
from ai_stocks.klinefm_eval.samples import SampleSet

SIGNAL_SCORE_COLUMNS = ("date", "symbol", "score")


def evaluate_scores_on_split(
    scores: np.ndarray,
    samples: SampleSet,
    bars: pd.DataFrame,
    *,
    horizon: int = 5,
    n_quantiles: int = 5,
    cost_bps: float = 10.0,
    holding_days: int | None = None,
) -> dict[str, Any]:
    """对同一 split 的预测分计算信号指标与扣费回测指标。"""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if len(scores) != len(samples):
        raise ValueError(f"scores 长度 {len(scores)} 与样本数 {len(samples)} 不一致")
    labels = samples.labels_for(horizon)
    signal = signal_metrics(
        samples.meta["date"], scores, labels,
        symbols=samples.meta["symbol"], n_quantiles=n_quantiles,
    )
    config = BacktestConfig(
        cost_bps=float(cost_bps),
        holding_days=int(holding_days or horizon),
        n_quantiles=int(n_quantiles),
    )
    bt = run_backtest(samples.frame(scores, horizon=horizon)[list(SIGNAL_SCORE_COLUMNS)], bars, config)
    merged: dict[str, Any] = {}
    merged.update(signal)
    merged.update(bt.metrics)
    merged["eval_sample_count"] = int(len(samples))
    merged["eval_signal_days"] = int(samples.meta["date"].nunique())
    return merged


def evaluate_baselines_on_split(
    train: SampleSet,
    val: SampleSet,
    bars: pd.DataFrame,
    *,
    horizon: int = 5,
    n_quantiles: int = 5,
    cost_bps: float = 10.0,
    holding_days: int | None = None,
    include_buy_and_hold: bool = True,
) -> dict[str, dict[str, Any]]:
    """在同一验证样本上评估朴素基线（与模型共用口径）。"""
    results: dict[str, dict[str, Any]] = {}
    for name in SIGNAL_BASELINE_NAMES:
        strategy = BaselineSignalStrategy(name).fit(train)
        scores = strategy.score(val)
        results[name] = evaluate_scores_on_split(
            scores, val, bars, horizon=horizon, n_quantiles=n_quantiles,
            cost_bps=cost_bps, holding_days=holding_days,
        )
    if include_buy_and_hold:
        start = val.meta["date"].min()
        end = None
        for metrics in results.values():
            end_date = pd.Timestamp(metrics["end_date"])
            end = end_date if end is None else max(end, end_date)
        if end is None:
            end = val.meta["date"].max()
        bnh = buy_and_hold_backtest(bars, start_signal_date=start, cost_bps=cost_bps, end_date=end)
        entry = dict(bnh.metrics)
        entry.update({
            "rank_ic_mean": float("nan"),
            "rank_ic_std": float("nan"),
            "icir": float("nan"),
            "ic_positive_ratio": float("nan"),
            "label_quantile_means": [],
            "label_monotonicity": float("nan"),
            "eval_sample_count": 0,
            "eval_signal_days": 0,
            "supports_signal_metrics": False,
        })
        results[BUY_AND_HOLD] = entry
    for name, metrics in results.items():
        metrics.setdefault("supports_signal_metrics", name != BUY_AND_HOLD)
    ordered = {}
    if include_buy_and_hold:
        ordered[BUY_AND_HOLD] = results[BUY_AND_HOLD]
    ordered.update({k: v for k, v in results.items() if k != BUY_AND_HOLD})
    return ordered


def model_score_vector(
    predictions: Mapping[str, np.ndarray],
    horizons: Sequence[int],
    horizon: int,
) -> np.ndarray:
    """从模型预测中取主 horizon 的超额收益回归输出作为横截面排序分。"""
    hs = tuple(int(h) for h in horizons)
    if horizon not in hs:
        raise ValueError(f"horizon={horizon} 不在 horizons={hs} 中")
    return np.asarray(predictions["excess"], dtype=np.float64)[:, hs.index(horizon)]
