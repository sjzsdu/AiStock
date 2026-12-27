"""截面预测质量指标：RankIC、ICIR、分层标签收益与单调性。"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    corr = spearmanr(x, y).statistic
    return float(corr) if np.isfinite(corr) else float("nan")


def daily_rank_ic(
    dates: Sequence,
    scores: Sequence[float],
    labels: Sequence[float],
    symbols: Sequence[str] | None = None,
    min_symbols: int = 3,
) -> pd.Series:
    """逐日 Spearman 截面 RankIC，返回按日期索引的序列。"""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(pd.Series(dates)).dt.normalize(),
            "score": np.asarray(scores, dtype=np.float64),
            "label": np.asarray(labels, dtype=np.float64),
        }
    )
    if symbols is not None:
        df["symbol"] = np.asarray(symbols).astype(str)
    df = df[np.isfinite(df["score"]) & np.isfinite(df["label"])]
    ics: dict[pd.Timestamp, float] = {}
    for date, group in df.groupby("date", sort=True):
        if len(group) < min_symbols:
            continue
        if group["score"].nunique() < 2 or group["label"].nunique() < 2:
            continue
        corr = _spearman(group["score"].to_numpy(), group["label"].to_numpy())
        if np.isfinite(corr):
            ics[pd.Timestamp(date)] = corr
    return pd.Series(ics, dtype=float)


def rank_ic_summary(daily_ic: pd.Series) -> dict[str, float | int]:
    """IC 均值、标准差、ICIR（均值/标准差，未年化）与正 IC 占比。"""
    arr = np.asarray(daily_ic, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n == 0:
        return {
            "rank_ic_mean": float("nan"),
            "rank_ic_std": float("nan"),
            "icir": float("nan"),
            "ic_positive_ratio": float("nan"),
            "rank_ic_days": 0,
        }
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else float("nan")
    icir = mean / std if np.isfinite(std) and std > 1e-12 else float("nan")
    return {
        "rank_ic_mean": mean,
        "rank_ic_std": std,
        "icir": float(icir),
        "ic_positive_ratio": float(np.mean(arr > 0)),
        "rank_ic_days": n,
    }


def _assign_buckets(
    scores: np.ndarray, n_quantiles: int, symbols: np.ndarray | None
) -> np.ndarray | None:
    n = len(scores)
    if n < n_quantiles:
        return None
    if symbols is None:
        order = np.argsort(scores, kind="stable")
    else:
        # 先按 score 升序，同分按 symbol 升序，保证可复现
        order = np.lexsort((symbols.astype(str), scores))
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n)
    return np.minimum((ranks * n_quantiles) // n, n_quantiles - 1)


def quantile_label_metrics(
    dates: Sequence,
    scores: Sequence[float],
    labels: Sequence[float],
    n_quantiles: int = 5,
    symbols: Sequence[str] | None = None,
) -> dict[str, object]:
    """按预测分分层后的标签均值、顶底价差与单调性（标签口径）。"""
    if n_quantiles < 2:
        raise ValueError("n_quantiles 必须 >= 2")
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(pd.Series(dates)).dt.normalize(),
            "score": np.asarray(scores, dtype=np.float64),
            "label": np.asarray(labels, dtype=np.float64),
        }
    )
    if symbols is not None:
        df["symbol"] = np.asarray(symbols).astype(str)
    df = df[np.isfinite(df["score"]) & np.isfinite(df["label"])]

    buckets_by_date: list[np.ndarray] = []
    for _, group in df.groupby("date", sort=True):
        symbols_arr = group["symbol"].to_numpy() if "symbol" in group else None
        buckets = _assign_buckets(group["score"].to_numpy(), n_quantiles, symbols_arr)
        if buckets is None:
            continue
        means = np.empty(n_quantiles, dtype=np.float64)
        labels_arr = group["label"].to_numpy()
        for bucket in range(n_quantiles):
            means[bucket] = float(np.mean(labels_arr[buckets == bucket]))
        buckets_by_date.append(means)

    if not buckets_by_date:
        nan = float("nan")
        return {
            "label_quantile_means": [nan] * n_quantiles,
            "label_quantile_spread": nan,
            "label_monotonicity": nan,
            "label_monotonic_pairs_ratio": nan,
            "label_quantile_days": 0,
        }

    matrix = np.stack(buckets_by_date)
    means = matrix.mean(axis=0)
    monotonicity = _spearman(np.arange(n_quantiles, dtype=float), means)
    pairs = np.diff(means) > 0
    return {
        "label_quantile_means": [float(v) for v in means],
        "label_quantile_spread": float(means[-1] - means[0]),
        "label_monotonicity": float(monotonicity),
        "label_monotonic_pairs_ratio": float(np.mean(pairs)),
        "label_quantile_days": int(len(matrix)),
    }


def signal_metrics(
    dates: Sequence,
    scores: Sequence[float],
    labels: Sequence[float],
    symbols: Sequence[str] | None = None,
    n_quantiles: int = 5,
) -> dict[str, object]:
    """合并 RankIC/ICIR 与标签分层指标。"""
    daily_ic = daily_rank_ic(dates, scores, labels, symbols=symbols)
    result: dict[str, object] = dict(rank_ic_summary(daily_ic))
    result.update(quantile_label_metrics(dates, scores, labels, n_quantiles, symbols))
    return result
