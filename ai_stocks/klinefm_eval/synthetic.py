"""确定性合成 PIT 日线数据，字段与 klinefm_data.BARS_SCHEMA 对齐，用于离线测试与冒烟。"""

from __future__ import annotations

import numpy as np
import pandas as pd

BARS_SCHEMA_COLUMNS = [
    "trade_date", "symbol", "open", "high", "low", "close", "volume", "amount",
    "adj_factor", "is_suspended", "limit_up", "limit_down", "industry_code",
    "bench_close", "delisted_date",
]


def make_synthetic_bars(
    n_symbols: int = 20,
    n_days: int = 1400,
    seed: int = 42,
    start: str = "2019-01-01",
) -> pd.DataFrame:
    """生成市场因子 + 弱动量个股因子的多股日线，含少量停牌/涨跌停与退市标记。

    固定 seed 时输出逐元素一致；样本数足以覆盖 klinefm_data 默认 2018/2021/2026 切分。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    symbols = [f"{600000 + i:06d}.SH" if i % 2 == 0 else f"{1 + i:06d}.SZ" for i in range(n_symbols)]

    market_ret = rng.normal(0.0002, 0.009, n_days)
    bench_close = 3000.0 * np.exp(np.cumsum(market_ret))
    industries = ["银行", "电子", "医药", "消费", "机械"]
    rows: list[pd.DataFrame] = []

    for i, symbol in enumerate(symbols):
        beta = rng.uniform(0.8, 1.2)
        idio = np.zeros(n_days)
        noise = rng.normal(0.0, 0.012, n_days)
        for t in range(1, n_days):
            idio[t] = 0.10 * idio[t - 1] + noise[t]
        ret = beta * market_ret + idio
        base = 8.0 + rng.uniform(0.0, 25.0)
        close = base * np.exp(np.cumsum(ret))
        prev_close = np.r_[close[0], close[:-1]]
        open_ = prev_close * (1.0 + rng.normal(0.0, 0.003, n_days))
        high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0, 0.012, n_days))
        low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0, 0.012, n_days))
        volume = rng.uniform(2e5, 2e6, n_days)

        is_suspended = rng.random(n_days) < 0.004
        limit_up = ret > 0.095
        limit_down = ret < -0.095
        open_ = np.where(is_suspended, prev_close, open_)
        high = np.where(is_suspended, prev_close, high)
        low = np.where(is_suspended, prev_close, low)
        close = np.where(is_suspended, prev_close, close)
        volume = np.where(is_suspended, 0.0, volume)

        # 最后一只股票模拟区间内退市，保证 leakage_audit 的退市字段语义可用
        delisted_date = pd.NaT
        if i == n_symbols - 1 and n_days > 60:
            cut = n_days - max(10, n_days // 10)
            delisted_date = dates[cut]
            keep = np.arange(n_days) < cut
            dates_i = dates[keep]
            frame = pd.DataFrame({
                "trade_date": dates_i,
                "symbol": symbol,
                "open": open_[keep],
                "high": high[keep],
                "low": low[keep],
                "close": close[keep],
                "volume": volume[keep],
            })
            frame["delisted_date"] = delisted_date
        else:
            frame = pd.DataFrame({
                "trade_date": dates,
                "symbol": symbol,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
            })
            frame["delisted_date"] = pd.NaT

        frame["amount"] = frame["volume"] * frame["close"]
        frame["adj_factor"] = 1.0
        frame["is_suspended"] = frame["trade_date"].map(dict(zip(dates, is_suspended)))
        frame["is_suspended"] = frame["is_suspended"].fillna(False).astype(bool)
        frame["limit_up"] = frame["trade_date"].map(dict(zip(dates, limit_up))).fillna(False).astype(bool)
        frame["limit_down"] = frame["trade_date"].map(dict(zip(dates, limit_down))).fillna(False).astype(bool)
        frame["industry_code"] = industries[i % len(industries)]
        frame["bench_close"] = frame["trade_date"].map(dict(zip(dates, bench_close)))
        rows.append(frame)

    out = pd.concat(rows, ignore_index=True)
    out["trade_date"] = pd.to_datetime(out["trade_date"])
    out["delisted_date"] = pd.to_datetime(out["delisted_date"])
    return out[BARS_SCHEMA_COLUMNS].sort_values(["symbol", "trade_date"]).reset_index(drop=True)
