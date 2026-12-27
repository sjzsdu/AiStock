"""KLineFM PIT 日线数据层：schema、时间切分、窗口编码、多任务标签与防穿越自检。

硬约束：
1. 所有特征只用 [t-L+1, t] 的历史信息，归一化基准取自窗口内部。
2. 标签只用 (t, t+H] 的未来信息，且与特征窗口严格不重叠。
3. 训练/验证/测试按时间切分，并留 embargo（交易天数）防止标签跨切分点泄漏。
4. 方向分档阈值只在训练集上拟合，冻结后应用于验证/测试。
5. universe 必须包含退市股与停牌/涨跌停状态，避免幸存者偏差。
6. leakage_audit 任一失败必须阻断训练。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. 数据 Schema
# ---------------------------------------------------------------------------

BARS_SCHEMA: Dict[str, str] = {
    "trade_date": "datetime64[ns]  # 交易日，PIT 对齐的主时间键",
    "symbol": "str  # 含已退市标的的代码，如 000001.SZ",
    "delisted_date": "datetime64[ns]  # 退市日期，未退市为 NaT（用于幸存者偏差自检）",
    "open": "float64  # 未复权原始开盘价",
    "high": "float64  # 未复权原始最高价",
    "low": "float64  # 未复权原始最低价",
    "close": "float64  # 未复权原始收盘价",
    "volume": "float64  # 成交量（股）",
    "amount": "float64  # 成交额（元）",
    "adj_factor": "float64  # 该交易日可见的复权因子（PIT，不能用事后重算的前复权价）",
    "is_suspended": "bool  # 当日是否停牌",
    "limit_up": "bool  # 收盘是否涨停（次日不可买入）",
    "limit_down": "bool  # 收盘是否跌停（次日不可卖出）",
    "industry_code": "str  # 当日可知的行业分类（PIT 版本）",
    "bench_close": "float64  # 基准指数收盘点位（用于计算超额收益）",
}
REQUIRED_BARS_COLUMNS: Tuple[str, ...] = tuple(BARS_SCHEMA)

# 每根 K 线编码为 10 维特征；全部相对于窗口首日收盘价，无量纲。
BAR_FEATURES: Tuple[str, ...] = (
    "log_o",          # log(open / ref_close)
    "log_h",          # log(high / ref_close)
    "log_l",          # log(low / ref_close)
    "log_c",          # log(close / ref_close)
    "log_v",          # log((volume + 1) / (mean_volume_in_window + 1))
    "log_amt",        # log((amount + 1) / (mean_amount_in_window + 1))
    "amplitude",      # (high - low) / ref_close
    "upper_shadow",   # (high - max(open, close)) / ref_close
    "lower_shadow",   # (min(open, close) - low) / ref_close
    "body",           # (close - open) / ref_close
)

# 事后复权价或未来标签列一旦出现即视为穿越风险。
FORBIDDEN_FUTURE_COLUMNS: Tuple[str, ...] = (
    "adj_close_forward", "forward_adj_close", "qfq_close", "hfq_close",
    "excess_fwd", "future_vol", "future_return", "label", "target",
)


class LeakageAuditError(ValueError):
    """leakage_audit 未通过时抛出，用于阻断训练。"""


@dataclass(frozen=True)
class DataConfig:
    window_len: int = 120           # 输入 K 线根数 L
    horizons: Tuple[int, ...] = (1, 5, 20)  # 预测周期 H（交易日）
    train_end: str = "2018-01-01"
    val_end: str = "2021-01-01"
    test_end: str = "2026-01-01"
    min_history_days: int = 60      # 个股最少上市天数
    n_buckets: int = 3              # 方向标签分档数
    max_missing_ratio: float = 0.10 # 窗口内允许的最大停牌/缺失比例
    embargo_days: int = 21          # 必须 >= max(horizons)

    def __post_init__(self) -> None:
        if self.window_len <= 0:
            raise ValueError("window_len 必须为正整数")
        if not self.horizons or any(h <= 0 for h in self.horizons):
            raise ValueError("horizons 必须为非空正整数序列")
        if self.min_history_days <= 0:
            raise ValueError("min_history_days 必须为正整数")
        if self.n_buckets < 2:
            raise ValueError("n_buckets 至少为 2")
        if not 0.0 <= self.max_missing_ratio <= 1.0:
            raise ValueError("max_missing_ratio 必须在 [0, 1] 内")
        if self.embargo_days < max(self.horizons):
            raise ValueError("embargo 必须覆盖最长标签周期")
        if not (pd.Timestamp(self.train_end) < pd.Timestamp(self.val_end) < pd.Timestamp(self.test_end)):
            raise ValueError("切分边界必须满足 train_end < val_end < test_end")


@dataclass
class FittedLabelSpec:
    """只在训练集上拟合的标签分档阈值，冻结后供验证/测试使用。"""

    quantiles: Dict[int, np.ndarray] = field(default_factory=dict)

    def fit(self, y_excess: np.ndarray, horizon: int, n_buckets: int) -> None:
        arr = np.asarray(y_excess, dtype=np.float64).ravel()
        if arr.size == 0:
            raise ValueError("无法在空样本上拟合方向分档阈值")
        qs = np.linspace(0.0, 1.0, n_buckets + 1)[1:-1]
        self.quantiles[horizon] = np.quantile(arr, qs)

    def is_fitted(self, horizons: Tuple[int, ...]) -> bool:
        return all(h in self.quantiles for h in horizons)

    def to_bucket(self, y_excess: np.ndarray, horizon: int) -> np.ndarray:
        if horizon not in self.quantiles:
            raise ValueError(f"horizon={horizon} 的分档阈值尚未拟合")
        return np.searchsorted(
            self.quantiles[horizon], np.asarray(y_excess, dtype=np.float64)
        ).astype(np.int64)

    def to_dict(self) -> Dict[str, List[float]]:
        return {str(h): q.tolist() for h, q in self.quantiles.items()}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FittedLabelSpec":
        return cls({int(h): np.asarray(q, dtype=np.float64) for h, q in data.items()})


# ---------------------------------------------------------------------------
# 2. PIT 价格与时间切分
# ---------------------------------------------------------------------------

def pit_adjusted_close(bars: pd.DataFrame) -> pd.Series:
    """用当日可见的复权因子还原可比较的历史价格，绝不采用事后前复权价。"""
    return bars["close"].astype(np.float64) * bars["adj_factor"].astype(np.float64)


def time_split(
    trade_dates: pd.DatetimeIndex, cfg: DataConfig
) -> Dict[str, pd.DatetimeIndex]:
    """按时间点切分，并在相邻切分点之间预留 embargo（交易日）防止标签重叠。

    返回 {split_name: 可用于构造样本特征窗口的 t 日期集合}。
    记 i1 为首个 >= train_end 的交易日索引，则 train_t 截至 i1 - embargo - 1；
    其最长标签未来索引 <= i1 - 1，严格早于首个 val_t 日期。
    """
    unique_dates = pd.DatetimeIndex(sorted(pd.to_datetime(trade_dates).unique()))
    t1, t2, t3 = (pd.Timestamp(s) for s in (cfg.train_end, cfg.val_end, cfg.test_end))
    i1 = int(np.searchsorted(unique_dates, t1, side="left"))
    i2 = int(np.searchsorted(unique_dates, t2, side="left"))
    i3 = int(np.searchsorted(unique_dates, t3, side="left"))
    train_start = int(np.searchsorted(unique_dates, t1 - pd.Timedelta(days=365 * 15), side="left"))
    train_end = max(train_start, i1 - cfg.embargo_days)
    val_end = max(i1, i2 - cfg.embargo_days)
    return {
        "train": unique_dates[train_start:train_end],
        "val": unique_dates[i1:val_end],
        "test": unique_dates[i2:i3],
    }


# ---------------------------------------------------------------------------
# 3. 单窗口特征与多任务标签
# ---------------------------------------------------------------------------

def encode_window(window: pd.DataFrame, expected_len: Optional[int] = None) -> np.ndarray:
    """把 L 根 K 线编码为 (L, 10)。归一化仅使用窗口内部数据。

    window 必须按时间升序，且最后一行就是决策时刻 t。
    """
    if expected_len is None:
        expected_len = window.attrs.get("expected_len", len(window))
    if len(window) != expected_len:
        raise ValueError("窗口长度不足或超过预期")
    ref = float(pit_adjusted_close(window.iloc[[0]]).iloc[0])
    if not np.isfinite(ref) or ref <= 0:
        raise ValueError("参考价格非法")

    adj = window["adj_factor"].to_numpy(dtype=np.float64) / ref
    o = window["open"].to_numpy(dtype=np.float64) * adj
    h = window["high"].to_numpy(dtype=np.float64) * adj
    l = window["low"].to_numpy(dtype=np.float64) * adj
    c = window["close"].to_numpy(dtype=np.float64) * adj
    v = window["volume"].to_numpy(dtype=np.float64)
    a = window["amount"].to_numpy(dtype=np.float64)
    if not (np.isfinite(o).all() and np.isfinite(h).all() and np.isfinite(l).all() and np.isfinite(c).all()):
        raise ValueError("窗口内存在非法价格")
    if not (np.isfinite(v).all() and np.isfinite(a).all()) or (v < 0).any() or (a < 0).any():
        raise ValueError("窗口内存在非法成交量/成交额")

    return np.stack(
        [
            np.log(np.clip(o, 1e-6, None)),
            np.log(np.clip(h, 1e-6, None)),
            np.log(np.clip(l, 1e-6, None)),
            np.log(np.clip(c, 1e-6, None)),
            np.log((v + 1.0) / (v.mean() + 1.0)),
            np.log((a + 1.0) / (a.mean() + 1.0)),
            h - l,
            h - np.maximum(o, c),
            np.minimum(o, c) - l,
            c - o,
        ],
        axis=-1,
    ).astype(np.float32)


def build_labels(
    bars_by_symbol: Dict[str, pd.DataFrame],
    symbol: str,
    t_idx: int,
    cfg: DataConfig,
) -> Optional[Dict[str, np.ndarray]]:
    """构造 t 时刻样本的多任务标签；数据不足或不可交易时返回 None。"""
    df = bars_by_symbol[symbol]
    max_h = max(cfg.horizons)
    if t_idx < cfg.min_history_days - 1 or t_idx + max_h >= len(df):
        return None
    if bool(df["is_suspended"].iloc[t_idx]) or bool(df["limit_up"].iloc[t_idx]):
        return None  # 决策时刻涨停/停牌，次日无法按收盘价建仓

    adj_c = pit_adjusted_close(df).to_numpy(dtype=np.float64)
    bench_c = df["bench_close"].to_numpy(dtype=np.float64)
    c_t, b_t = adj_c[t_idx], bench_c[t_idx]
    if not (np.isfinite(c_t) and np.isfinite(b_t)) or c_t <= 0 or b_t <= 0:
        return None

    # 过去 20 日已实现波动率（仅用 t 及之前的数据）做标签缩放，稳定量纲
    hist_ret = np.diff(np.log(adj_c[max(0, t_idx - 20):t_idx + 1]))
    vol_scale = max(float(np.std(hist_ret)), 1e-4)
    if not np.isfinite(vol_scale):
        return None

    excess: Dict[int, float] = {}
    max_dd: Dict[int, float] = {}
    future_vol: Dict[int, float] = {}
    for h in cfg.horizons:
        fut = adj_c[t_idx + 1:t_idx + 1 + h]
        b_fut = bench_c[t_idx + 1:t_idx + 1 + h]
        if not (np.isfinite(fut).all() and np.isfinite(b_fut).all()) or (fut <= 0).any() or (b_fut <= 0).any():
            return None
        ret = np.log(fut[-1] / c_t) - np.log(b_fut[-1] / b_t)
        excess[h] = ret / vol_scale
        running_max = np.maximum.accumulate(np.concatenate([[c_t], fut]))
        max_dd[h] = float(np.min(fut / running_max[1:] - 1.0))
        future_vol[h] = float(np.std(np.diff(np.log(np.concatenate([[c_t], fut])))))

    return {
        "excess": np.array([excess[h] for h in cfg.horizons], dtype=np.float32),
        "max_dd": np.array([max_dd[h] for h in cfg.horizons], dtype=np.float32),
        "future_vol": np.array([future_vol[h] for h in cfg.horizons], dtype=np.float32),
    }


# ---------------------------------------------------------------------------
# 4. 防穿越自检
# ---------------------------------------------------------------------------

def leakage_audit(bars: pd.DataFrame, cfg: DataConfig) -> Dict[str, bool]:
    """上线前强制自检；任何一项为 False 都必须阻断训练。"""
    cols = set(bars.columns)
    delisted = bars["delisted_date"] if "delisted_date" in cols else pd.Series(pd.NaT, index=bars.index)
    last_dates = bars.groupby("symbol")["trade_date"].max() if "trade_date" in cols and "symbol" in cols else pd.Series(dtype="datetime64[ns]")
    has_ceased = bool(len(last_dates) > 0 and last_dates.min() < last_dates.max())
    includes_delisted = bool(not delisted.isna().all() and has_ceased)

    adj_factor_ok = bool(
        "adj_factor" in cols
        and np.isfinite(bars["adj_factor"].to_numpy(dtype=np.float64)).all()
        and (bars["adj_factor"].to_numpy(dtype=np.float64) > 0).all()
    )
    bench_ok = bool(
        "bench_close" in cols
        and np.isfinite(bars["bench_close"].to_numpy(dtype=np.float64)).all()
        and (bars["bench_close"].to_numpy(dtype=np.float64) > 0).all()
    )
    flags = {"is_suspended", "limit_up", "limit_down"}
    flags_ok = flags.issubset(cols) and all(pd.api.types.is_bool_dtype(bars[c]) for c in flags)

    ohlcv = ("open", "high", "low", "close", "volume", "amount")
    ohlcv_ok = set(ohlcv + ("trade_date", "symbol", "industry_code")).issubset(cols)
    if ohlcv_ok:
        o = bars["open"].to_numpy(dtype=np.float64)
        h = bars["high"].to_numpy(dtype=np.float64)
        l = bars["low"].to_numpy(dtype=np.float64)
        c = bars["close"].to_numpy(dtype=np.float64)
        v = bars["volume"].to_numpy(dtype=np.float64)
        a = bars["amount"].to_numpy(dtype=np.float64)
        ohlcv_ok = bool(
            np.isfinite(o).all() and np.isfinite(h).all() and np.isfinite(l).all() and np.isfinite(c).all()
            and np.isfinite(v).all() and np.isfinite(a).all()
            and (v >= 0).all() and (a >= 0).all()
            and (h >= np.maximum(o, c)).all() and (l <= np.minimum(o, c)).all()
        )

    unique_key = bool(
        {"trade_date", "symbol"}.issubset(cols)
        and not bars.duplicated(["trade_date", "symbol"]).any()
    )

    split_no_overlap = False
    if unique_key:
        split = time_split(bars["trade_date"], cfg)
        max_h = max(cfg.horizons)
        all_dates = pd.DatetimeIndex(sorted(bars["trade_date"].unique()))
        pos = {d: i for i, d in enumerate(all_dates)}
        for early, late in (("train", "val"), ("val", "test")):
            if len(split[early]) and len(split[late]):
                last_early_label_pos = pos[split[early][-1]] + max_h
                if last_early_label_pos >= pos[split[late][0]]:
                    split_no_overlap = False
                    break
        else:
            split_no_overlap = True

    return {
        "schema_complete": set(REQUIRED_BARS_COLUMNS).issubset(cols),
        "includes_delisted_symbols": includes_delisted,
        "pit_adj_factor_present": adj_factor_ok,
        "no_posthoc_forward_adjusted_price": not (cols & set(FORBIDDEN_FUTURE_COLUMNS)),
        "embargo_covers_horizon": cfg.embargo_days >= max(cfg.horizons),
        "bench_present": bench_ok,
        "trade_flags_present": flags_ok,
        "ohlcv_valid": ohlcv_ok,
        "unique_symbol_date": unique_key,
        "split_no_label_overlap": split_no_overlap,
    }


def require_leakage_audit(bars: pd.DataFrame, cfg: DataConfig) -> Dict[str, bool]:
    """任一自检项失败即阻断训练。"""
    results = leakage_audit(bars, cfg)
    failed = [name for name, ok in results.items() if not ok]
    if failed:
        raise LeakageAuditError("leakage_audit 失败，已阻断训练: " + ", ".join(failed))
    return results


# ---------------------------------------------------------------------------
# 5. 样本生成器与 Dataset
# ---------------------------------------------------------------------------

def generate_samples(
    bars: pd.DataFrame,
    cfg: DataConfig,
    split: str,
    label_spec: Optional[FittedLabelSpec] = None,
    audit: bool = True,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray, FittedLabelSpec]:
    """生成指定切分的窗口张量、多任务标签与元信息。

    bars 必须包含退市股全历史、按 (symbol, trade_date) 升序。
    返回 (X, y_dict, meta, label_spec)，其中 X.shape = (N, L, 10)，
    meta 为含 symbol / trade_date 字段的结构化数组。
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"未知切分: {split}")
    if audit:
        require_leakage_audit(bars, cfg)

    bars = bars.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    bars_by_symbol = {
        sym: g.reset_index(drop=True) for sym, g in bars.groupby("symbol", sort=False)
    }
    split_dates_set = set(time_split(bars["trade_date"], cfg)[split])
    max_h = max(cfg.horizons)

    X_list: List[np.ndarray] = []
    y_lists: Dict[str, List[np.ndarray]] = {"excess": [], "max_dd": [], "future_vol": []}
    meta_list: List[Tuple[str, pd.Timestamp]] = []

    for sym, df in bars_by_symbol.items():
        dates = df["trade_date"]
        first_t = max(cfg.window_len - 1, cfg.min_history_days - 1)
        for t_idx in range(first_t, len(df) - max_h):
            t_date = dates.iloc[t_idx]
            if t_date not in split_dates_set:
                continue
            win = df.iloc[t_idx - cfg.window_len + 1:t_idx + 1]
            invalid = ~np.isfinite(pit_adjusted_close(win).to_numpy(dtype=np.float64))
            if (win["is_suspended"].to_numpy() | invalid).mean() > cfg.max_missing_ratio:
                continue
            labels = build_labels(bars_by_symbol, sym, t_idx, cfg)
            if labels is None:
                continue
            X_list.append(encode_window(win, expected_len=cfg.window_len))
            for k in y_lists:
                y_lists[k].append(labels[k])
            meta_list.append((sym, t_date))

    if not X_list:
        raise ValueError(f"split={split} 未生成任何样本，请检查数据区间与切分配置")

    X = np.stack(X_list).astype(np.float32)
    y = {k: np.stack(v).astype(np.float32) for k, v in y_lists.items()}
    meta = np.array(meta_list, dtype=[("symbol", object), ("trade_date", "datetime64[ns]")])

    label_spec = label_spec if label_spec is not None else FittedLabelSpec()
    if split == "train":
        for i, h in enumerate(cfg.horizons):
            label_spec.fit(y["excess"][:, i], h, cfg.n_buckets)
    elif not label_spec.is_fitted(cfg.horizons):
        raise ValueError("val/test 必须传入训练集拟合后冻结的 label_spec")
    return X, y, meta, label_spec


class KLineWindowDataset:
    """最小 Dataset 接口，可直接传给 torch.utils.data.DataLoader。"""

    def __init__(
        self,
        X: np.ndarray,
        y: Dict[str, np.ndarray],
        label_spec: FittedLabelSpec,
        horizons: Tuple[int, ...] = (1, 5, 20),
    ) -> None:
        self.X = X
        self.y = y
        self.label_spec = label_spec
        self.horizons = horizons

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        excess = self.y["excess"][idx]
        buckets = np.stack(
            [
                self.label_spec.to_bucket(excess[i:i + 1], h)[0]
                for i, h in enumerate(self.horizons)
            ]
        )
        return {
            "features": self.X[idx],
            "excess": excess,
            "direction": buckets,
            "max_dd": self.y["max_dd"][idx],
            "future_vol": self.y["future_vol"][idx],
        }


# ---------------------------------------------------------------------------
# 6. 数据集统计与一键构建
# ---------------------------------------------------------------------------

def _summary(values: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).ravel()
    return {
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr)), 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def dataset_stats(
    X: np.ndarray,
    y: Dict[str, np.ndarray],
    label_spec: FittedLabelSpec,
    meta: np.ndarray,
    cfg: DataConfig,
    split: str,
) -> Dict[str, Any]:
    """输出数据集样本量与标签分布统计（纯 Python 类型，可直接 JSON 序列化）。"""
    direction: Dict[str, Any] = {}
    for i, h in enumerate(cfg.horizons):
        buckets = label_spec.to_bucket(y["excess"][:, i], h)
        counts = np.bincount(buckets, minlength=cfg.n_buckets)
        direction[f"h{h}"] = {
            "counts": {str(b): int(counts[b]) for b in range(cfg.n_buckets)},
            "ratios": {str(b): round(float(counts[b]) / len(buckets), 6) for b in range(cfg.n_buckets)},
        }
    return {
        "split": split,
        "n_samples": int(len(X)),
        "n_symbols": int(len(set(meta["symbol"].tolist()))),
        "date_range": [
            pd.Timestamp(meta["trade_date"].min()).strftime("%Y-%m-%d"),
            pd.Timestamp(meta["trade_date"].max()).strftime("%Y-%m-%d"),
        ],
        "window_shape": [int(d) for d in X.shape],
        "excess": {f"h{h}": _summary(y["excess"][:, i]) for i, h in enumerate(cfg.horizons)},
        "max_dd": {f"h{h}": _summary(y["max_dd"][:, i]) for i, h in enumerate(cfg.horizons)},
        "future_vol": {f"h{h}": _summary(y["future_vol"][:, i]) for i, h in enumerate(cfg.horizons)},
        "direction": direction,
        "label_spec_quantiles": label_spec.to_dict(),
    }


def build_klinefm_datasets(
    bars: pd.DataFrame, cfg: DataConfig
) -> Dict[str, Any]:
    """先做 leakage_audit，再按 train → val → test 顺序生成并冻结分档阈值。"""
    require_leakage_audit(bars, cfg)
    result: Dict[str, Any] = {"datasets": {}, "stats": {}}
    label_spec: Optional[FittedLabelSpec] = None
    for split in ("train", "val", "test"):
        X, y, meta, label_spec = generate_samples(
            bars, cfg, split, label_spec=label_spec, audit=False
        )
        result["datasets"][split] = (X, y, meta)
        result["stats"][split] = dataset_stats(X, y, label_spec, meta, cfg, split)
    result["label_spec"] = label_spec
    return result


def default_cfg_for_bars(
    bars: pd.DataFrame,
    train_end: Optional[str] = None,
    val_end: Optional[str] = None,
    test_end: Optional[str] = None,
) -> DataConfig:
    """按数据自身交易日历推导 60% / 20% / 20% 时间切分边界。"""
    dates = pd.DatetimeIndex(sorted(bars["trade_date"].unique()))
    return DataConfig(
        train_end=train_end or str(dates[int(len(dates) * 0.60)].date()),
        val_end=val_end or str(dates[int(len(dates) * 0.80)].date()),
        test_end=test_end or str(dates[-1].date() + pd.Timedelta(days=1)),
    )


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    """离线统计入口：python -m ai_stocks.klinefm [--bars path.csv | --synthetic]。"""
    import argparse

    from ai_stocks.klinefm.synthetic import make_synthetic_bars

    parser = argparse.ArgumentParser(description="KLineFM PIT 数据集统计")
    parser.add_argument("--bars", default=None, help="PIT daily_bars CSV 路径")
    parser.add_argument("--synthetic", action="store_true", help="使用确定性合成 PIT 行情")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-end", default=None)
    parser.add_argument("--val-end", default=None)
    parser.add_argument("--test-end", default=None)
    args = parser.parse_args(argv)

    if args.bars:
        bars = pd.read_csv(args.bars)
        for col in ("trade_date", "delisted_date"):
            if col in bars.columns:
                bars[col] = pd.to_datetime(bars[col])
    elif args.synthetic:
        bars = make_synthetic_bars(seed=args.seed)
    else:
        parser.error("必须指定 --bars 或 --synthetic")

    cfg = default_cfg_for_bars(bars, args.train_end, args.val_end, args.test_end)
    stats = build_klinefm_datasets(bars, cfg)["stats"]
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats
