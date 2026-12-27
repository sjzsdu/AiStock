"""朴素基线信号：只使用 KLineFM 数据层编码窗口 X(L, 10) 中 t 及之前的信息。

窗口编码约定（与 ai_stocks.klinefm.data.BAR_FEATURES 对齐）：
- 通道 3 为 log(close / ref_close)，ref_close 为窗口首日复权收盘价；
- 同一窗口内各日共享 ref_close，因此通道 3 的差分即对数收益。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .samples import SampleSet

BUY_AND_HOLD = "buy_and_hold"
MOMENTUM_20D = "momentum_20d"
REVERSAL_5D = "reversal_5d"
MA_CROSS = "moving_average_cross"
SIGNAL_BASELINE_NAMES: tuple[str, ...] = (MOMENTUM_20D, REVERSAL_5D, MA_CROSS)
BASELINE_NAMES: tuple[str, ...] = (BUY_AND_HOLD, *SIGNAL_BASELINE_NAMES)
LOG_CLOSE_CHANNEL = 3


def _log_close(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"X 需为 (N, L, F) 三维数组，当前 shape={X.shape}")
    if X.shape[2] <= LOG_CLOSE_CHANNEL:
        raise ValueError("X 特征维度不足，缺少 log_close 通道")
    return X[:, :, LOG_CLOSE_CHANNEL]


def momentum_20d(X: np.ndarray, lookback: int = 20) -> np.ndarray:
    log_c = _log_close(X)
    if log_c.shape[1] <= lookback:
        raise ValueError(f"窗口长度 {log_c.shape[1]} 不足以计算 {lookback} 日动量")
    return log_c[:, -1] - log_c[:, -1 - lookback]


def reversal_5d(X: np.ndarray, lookback: int = 5) -> np.ndarray:
    log_c = _log_close(X)
    if log_c.shape[1] <= lookback:
        raise ValueError(f"窗口长度 {log_c.shape[1]} 不足以计算 {lookback} 日反转")
    return log_c[:, -1 - lookback] - log_c[:, -1]


def moving_average_cross(X: np.ndarray, short: int = 5, long: int = 20) -> np.ndarray:
    log_c = _log_close(X)
    if log_c.shape[1] < long:
        raise ValueError(f"窗口长度 {log_c.shape[1]} 不足以计算 MA{short}/MA{long}")
    close_rel = np.exp(log_c[:, -long:])
    ma_short = close_rel[:, -short:].mean(axis=1)
    ma_long = close_rel.mean(axis=1)
    return ma_short / ma_long - 1.0


SIGNAL_FUNCTIONS = {
    MOMENTUM_20D: momentum_20d,
    REVERSAL_5D: reversal_5d,
    MA_CROSS: moving_average_cross,
}


class BaselineSignalStrategy:
    """无状态规则基线；fit 仅校验训练样本，score 只用评估窗口 X 计算。"""

    def __init__(self, name: str, **params: Any) -> None:
        if name not in SIGNAL_FUNCTIONS:
            raise ValueError(f"未知信号基线：{name}，可选 {SIGNAL_BASELINE_NAMES}")
        self.name = name
        self.params = params

    def fit(self, train_samples: SampleSet) -> "BaselineSignalStrategy":
        if len(train_samples) == 0:
            raise ValueError("训练样本为空")
        return self

    def score(self, eval_samples: SampleSet) -> np.ndarray:
        scores = SIGNAL_FUNCTIONS[self.name](eval_samples.X, **self.params)
        return np.asarray(scores, dtype=np.float64)
