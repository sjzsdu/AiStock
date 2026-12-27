"""确定性合成 PIT 日线行情：用于离线测试与统计演示，不访问外部数据源。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_stocks.klinefm.data import BARS_SCHEMA


def make_synthetic_bars(
    n_symbols: int = 12,
    n_days: int = 900,
    seed: int = 42,
    start: str = "2015-01-01",
) -> pd.DataFrame:
    """生成符合 BARS_SCHEMA 的全市场日线，含退市股、PIT 复权因子与交易状态。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    bench_ret = rng.normal(0.0003, 0.010, n_days)
    bench_close = 3000.0 * np.exp(np.cumsum(bench_ret))
    rows = []

    for i in range(n_symbols):
        symbol = f"{500000 + i:06d}.SH"
        delisted = i == n_symbols - 1
        last_day = n_days - max(1, n_days // 10) if delisted else n_days

        # PIT 复权因子：仅在该交易日及之后可见，分红送转时阶梯上升
        adj_factor = np.ones(last_day, dtype=np.float64)
        for step in range(60, last_day, 180):
            adj_factor[step:] *= 1.0 + 0.05 * ((i % 3) + 1)

        idio_ret = rng.normal(0.0001, 0.018, last_day)
        adj_close = 10.0 * (1.0 + 0.2 * i) * np.exp(np.cumsum(idio_ret + bench_ret[:last_day]))
        close = adj_close / adj_factor
        open_ = close * np.exp(rng.normal(0.0, 0.004, last_day))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0.0, 0.006, last_day)))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0.0, 0.006, last_day)))
        volume = rng.uniform(1e5, 1e7, last_day)
        amount = volume * close

        ret = np.r_[0.0, np.diff(np.log(adj_close))]
        is_suspended = rng.random(last_day) < 0.01
        limit_up = ret >= 0.098
        limit_down = ret <= -0.098

        frame = pd.DataFrame({
            "trade_date": dates[:last_day],
            "symbol": symbol,
            "delisted_date": pd.Timestamp(dates[last_day - 1]) if delisted else pd.NaT,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "amount": amount,
            "adj_factor": adj_factor,
            "is_suspended": is_suspended,
            "limit_up": limit_up,
            "limit_down": limit_down,
            "industry_code": f"I{i % 5:02d}",
            "bench_close": bench_close[:last_day],
        })
        rows.append(frame)

    bars = pd.concat(rows, ignore_index=True)
    bars = bars.sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    return bars[list(BARS_SCHEMA)]
