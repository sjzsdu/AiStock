"""KLineFM 数据层参考实现：PIT 数据 schema、时间切分、样本窗口与多任务标签。

依赖：numpy, pandas（不依赖 torch，可直接交给 DataLoader）。

硬约束：
1. 所有特征只用 [t-L+1, t] 的历史信息，归一化基准取自窗口内部。
2. 标签只用 (t, t+H] 的未来信息，且与特征窗口严格不重叠。
3. 训练/验证/测试按时间切分，并留 embargo 防止标签跨切分点泄漏。
4. 分档阈值只在训练集上拟合，冻结后应用于验证/测试。
5.  universe 必须包含退市股，避免幸存者偏差。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. 数据 Schema
# ---------------------------------------------------------------------------

BARS_SCHEMA: Dict[str, str] = {
    "trade_date": "datetime64[ns]  # 交易日，PIT 对齐的主时间键",
    "symbol": "str  # 含已退市标的的代码，如 000001.SZ",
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
        assert self.embargo_days >= max(self.horizons), "embargo 必须覆盖最长标签周期"


@dataclass
class FittedLabelSpec:
    """只在训练集上拟合的标签分档阈值，冻结后供验证/测试使用。"""

    quantiles: Dict[int, np.ndarray] = field(default_factory=dict)

    def fit(self, y_excess: np.ndarray, horizon: int, n_buckets: int) -> None:
        qs = np.linspace(0.0, 1.0, n_buckets + 1)[1:-1]
        self.quantiles[horizon] = np.quantile(y_excess, qs)

    def to_bucket(self, y_excess: np.ndarray, horizon: int) -> np.ndarray:
        return np.searchsorted(self.quantiles[horizon], y_excess).astype(np.int64)


# ---------------------------------------------------------------------------
# 2. PIT 价格与时间切分
# ---------------------------------------------------------------------------

def pit_adjusted_close(bars: pd.DataFrame) -> pd.Series:
    """用当日可见的复权因子还原可比较的历史价格，绝不采用事后前复权价。"""
    return bars["close"] * bars["adj_factor"]


def time_split(
    trade_dates: pd.DatetimeIndex, cfg: DataConfig
) -> Dict[str, pd.DatetimeIndex]:
    """按时间点切分，并在相邻切分点之间预留 embargo 防止标签重叠。

    返回 {split_name: 可用于构造样本特征窗口的 t 日期集合}。
    """
    unique_dates = pd.DatetimeIndex(sorted(trade_dates.unique()))
    t1, t2, t3 = (pd.Timestamp(s) for s in (cfg.train_end, cfg.val_end, cfg.test_end))
    embargo = pd.Timedelta(days=cfg.embargo_days * 2)  # 自然日近似，足够保守

    train_t = unique_dates[(unique_dates >= t1 - pd.Timedelta(days=365 * 15)) &
                           (unique_dates < t1 - embargo)]
    val_t = unique_dates[(unique_dates >= t1) & (unique_dates < t2 - embargo)]
    test_t = unique_dates[(unique_dates >= t2) & (unique_dates < t3)]
    return {"train": train_t, "val": val_t, "test": test_t}


# ---------------------------------------------------------------------------
# 3. 单窗口特征与多任务标签
# ---------------------------------------------------------------------------

def encode_window(window: pd.DataFrame) -> np.ndarray:
    """把 L 根 K 线编码为 (L, 10)。归一化仅使用窗口内部数据。

    window 必须按时间升序，且最后一行就是决策时刻 t。
    """
    if len(window) != window.attrs.get("expected_len", len(window)):
        raise ValueError("窗口长度不足或超过预期")
    ref = float(pit_adjusted_close(window.iloc[[0]]).iloc[0])
    if ref <= 0:
        raise ValueError("参考价格非法")

    o = window["open"].to_numpy() * window["adj_factor"].to_numpy() / ref
    h = window["high"].to_numpy() * window["adj_factor"].to_numpy() / ref
    l = window["low"].to_numpy() * window["adj_factor"].to_numpy() / ref
    c = window["close"].to_numpy() * window["adj_factor"].to_numpy() / ref
    v = window["volume"].to_numpy(dtype=np.float64)
    a = window["amount"].to_numpy(dtype=np.float64)

    return np.stack(
        [
            np.log(np.clip(o, 1e-6, None)),
            np.log(np.clip(h, 1e-6, None)),
            np.log(np.clip(l, 1e-6, None)),
            np.log(np.clip(c, 1e-6, None)),
            np.log1p(v / (v.mean() + 1.0)),
            np.log1p(a / (a.mean() + 1.0)),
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
    end = t_idx + 1
    if end + max(cfg.horizons) >= len(df):
        return None
    if bool(df["is_suspended"].iloc[t_idx]) or bool(df["limit_up"].iloc[t_idx]):
        return None  # 决策时刻涨停/停牌，次日无法按收盘价建仓

    adj_c = pit_adjusted_close(df).to_numpy(dtype=np.float64)
    bench_c = df["bench_close"].to_numpy(dtype=np.float64)
    c_t, b_t = adj_c[t_idx], bench_c[t_idx]
    if c_t <= 0 or b_t <= 0:
        return None

    # 过去 20 日已实现波动率（仅用 t 及之前的数据）做标签缩放，稳定量纲
    hist_ret = np.diff(np.log(adj_c[max(0, t_idx - 20):t_idx + 1]))
    vol_scale = max(float(np.std(hist_ret)), 1e-4)

    excess: Dict[int, float] = {}
    max_dd: Dict[int, float] = {}
    future_vol: Dict[int, float] = {}
    for h in cfg.horizons:
        fut = adj_c[t_idx + 1:t_idx + 1 + h]
        b_fut = bench_c[t_idx + 1:t_idx + 1 + h]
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
# 4. 样本生成器与 Dataset
# ---------------------------------------------------------------------------

def generate_samples(
    bars: pd.DataFrame,
    cfg: DataConfig,
    split: str,
    label_spec: Optional[FittedLabelSpec] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray, FittedLabelSpec]:
    """生成指定切分的窗口张量、多任务标签与元信息。

    bars 必须包含退市股全历史、按 (symbol, trade_date) 升序。
    返回 (X, y_dict, meta, label_spec)，其中 X.shape = (N, L, 10)。
    注意：生产环境应按交易日分组流式生成，此处为清晰起见一次性构建。
    """
    assert split in ("train", "val", "test")
    bars = bars.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    bars_by_symbol = {
        sym: g.reset_index(drop=True) for sym, g in bars.groupby("symbol", sort=False)
    }
    split_dates = time_split(bars["trade_date"], cfg)[split]
    split_dates_set = set(split_dates)

    X_list: List[np.ndarray] = []
    y_lists: Dict[str, List[np.ndarray]] = {"excess": [], "max_dd": [], "future_vol": []}
    meta_list: List[Tuple[str, pd.Timestamp]] = []

    for sym, df in bars_by_symbol.items():
        dates = df["trade_date"]
        for t_idx in range(cfg.window_len - 1, len(df) - max(cfg.horizons) - 1):
            t_date = dates.iloc[t_idx]
            if t_date not in split_dates_set:
                continue
            win = df.iloc[t_idx - cfg.window_len + 1:t_idx + 1].copy()
            win.attrs["expected_len"] = cfg.window_len
            if win["is_suspended"].mean() > cfg.max_missing_ratio:
                continue
            labels = build_labels(bars_by_symbol, sym, t_idx, cfg)
            if labels is None:
                continue
            X_list.append(encode_window(win))
            for k in y_lists:
                y_lists[k].append(labels[k])
            meta_list.append((sym, t_date))

    X = np.stack(X_list)
    y = {k: np.stack(v) for k, v in y_lists.items()}
    meta = np.array(meta_list, dtype=object)

    label_spec = label_spec if label_spec is not None else FittedLabelSpec()
    if split == "train":
        for i, h in enumerate(cfg.horizons):
            label_spec.fit(y["excess"][:, i], h, cfg.n_buckets)
        # 生产环境需将 label_spec 序列化落盘，供 val/test 复用
    elif not label_spec.quantiles:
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


def leakage_audit(bars: pd.DataFrame, cfg: DataConfig) -> Dict[str, bool]:
    """上线前强制自检；任何一项为 False 都必须阻断训练。"""
    return {
        "includes_delisted_symbols": bars["symbol"].nunique() > 0 and "delisted_date" in bars.columns,
        "pit_adj_factor_present": "adj_factor" in bars.columns,
        "no_posthoc_forward_adjusted_price": "adj_close_forward" not in bars.columns,
        "embargo_covers_horizon": cfg.embargo_days >= max(cfg.horizons),
        "bench_present": "bench_close" in bars.columns,
        "trade_flags_present": {"is_suspended", "limit_up", "limit_down"}.issubset(bars.columns),
    }
