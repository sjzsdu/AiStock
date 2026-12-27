"""面板数据来源：真实行情适配器（惰性导入）与确定性合成数据提供器。"""

import numpy as np
import pandas as pd


class ChinaStockPanelProvider:
    """通过 china_stock_data 提供个股日 K 与沪深 300 基准。"""

    def __init__(self, days=365 * 10):
        self.days = days

    def symbol_frame(self, symbol):
        from china_stock_data import StockData
        return StockData(symbol, days=self.days).kline

    def benchmark_frame(self):
        from china_stock_data import StockMarket
        motion = StockMarket().market_motion
        return motion[["日期", "沪深300指数"]].rename(columns={"沪深300指数": "收盘"})


class SyntheticPanelProvider:
    """确定性合成多股面板：市场因子 + 弱动量个体因子，用于离线测试与冒烟。"""

    def __init__(self, n_symbols=20, n_days=400, seed=42):
        self.dates = pd.bdate_range("2020-01-01", periods=n_days).strftime("%Y-%m-%d")
        self.symbols = [f"{600000 + i:06d}" for i in range(n_symbols)]
        rng = np.random.default_rng(seed)
        market_ret = rng.normal(0.0003, 0.008, n_days)
        benchmark_close = 3000 * np.exp(np.cumsum(market_ret))
        self._benchmark = pd.DataFrame({"日期": self.dates, "收盘": benchmark_close})
        self._frames = {}
        for i, symbol in enumerate(self.symbols):
            beta = rng.uniform(0.8, 1.2)
            idio = np.zeros(n_days)
            noise = rng.normal(0, 0.012, n_days)
            for t in range(1, n_days):
                idio[t] = 0.08 * idio[t - 1] + noise[t]
            ret = beta * market_ret + idio
            close = (10 + rng.uniform(0, 20)) * np.exp(np.cumsum(ret))
            spread = rng.uniform(0.002, 0.01, n_days)
            self._frames[symbol] = pd.DataFrame({
                "日期": self.dates,
                "开盘": close * (1 - spread / 2),
                "收盘": close,
                "最高": close * (1 + spread),
                "最低": close * (1 - spread),
                "成交量": rng.uniform(5e4, 2e5, n_days) * (1 + 10 * np.abs(ret)),
            })

    def symbol_frame(self, symbol):
        return self._frames[symbol].copy()

    def benchmark_frame(self):
        return self._benchmark.copy()
