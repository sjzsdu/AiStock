"""离线测试夹具：不依赖外部行情数据源。"""

import numpy as np
import pandas as pd
import pytest
import torch

# 本机 torch CPU 的 oneDNN 后端在 pytest 进程中执行 LSTM 会报
# "could not create a primitive"；仅测试环境关闭该后端。
torch.backends.mkldnn.enabled = False

from ai_stocks.datas.base_dataloader import BaseDataloader


def make_ohlcv(n=120, start="2020-01-01", seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d")
    close = 10 + np.cumsum(rng.normal(0, 0.2, n))
    close = np.clip(close, 5, 20)
    open_ = close + rng.normal(0, 0.05, n)
    high = np.maximum(open_, close) + rng.uniform(0, 0.2, n)
    low = np.minimum(open_, close) - rng.uniform(0, 0.2, n)
    prev_close = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "日期": dates,
            "股票代码": ["601688"] * n,
            "开盘": open_,
            "收盘": close,
            "最高": high,
            "最低": low,
            "成交量": rng.uniform(1e4, 1e5, n),
            "成交额": rng.uniform(1e5, 1e6, n),
            "振幅": (high - low) / prev_close * 100,
            "涨跌幅": (close - prev_close) / prev_close * 100,
            "换手率": rng.uniform(0.5, 5.0, n),
        }
    )


@pytest.fixture
def ohlcv():
    return make_ohlcv()


@pytest.fixture
def frame():
    n = 100
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "f1": np.arange(n, dtype=float),
            "f2": rng.normal(size=n),
            "label": np.arange(n, dtype=float) + 1,
        }
    )


@pytest.fixture
def loader(frame):
    return BaseDataloader(
        frame,
        feature_cols=["f1", "f2"],
        label_cols=["label"],
        sequence_length=10,
        horizon=1,
        test_ratio=0.2,
        purge_gap=10,
        batch_size=8,
    )
