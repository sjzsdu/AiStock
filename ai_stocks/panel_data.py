"""面板数据来源：真实行情适配器（惰性导入）与确定性合成数据提供器。"""

import json
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


class TencentStockData:
    """腾讯行情（gtimg 前复权日 K）适配器，输出与 china_stock_data.StockData.kline 同构的 DataFrame。

    with_benchmark=True 时额外拉取上证综指（sh000001）收盘价，供市场相对特征使用；
    基准拉取失败不伪造数据，benchmark_close 保持 None，市场特征按中性 0 处理。
    """

    source = "tencent"
    endpoint = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    max_rows = 640
    benchmark_key = "sh000001"

    def __init__(self, symbol, days=365 * 10, timeout=20, with_benchmark=False):
        self.symbol = str(symbol).strip()
        self.key = self._prefix(self.symbol) + self.symbol
        count = min(max(int(days), 60), self.max_rows)
        rows = self._fetch(self.key, count, timeout)
        if not rows:
            raise RuntimeError(f"腾讯行情未返回 {self.symbol} 的日 K 数据")
        frame = pd.DataFrame([row[:6] for row in rows],
                             columns=["日期", "开盘", "收盘", "最高", "最低", "成交量"])
        cols = ["开盘", "收盘", "最高", "最低", "成交量"]
        frame[cols] = frame[cols].astype(float)
        prev_close = frame["收盘"].shift(1)
        frame["振幅"] = (frame["最高"] - frame["最低"]) / prev_close * 100
        frame["涨跌幅"] = (frame["收盘"] - prev_close) / prev_close * 100
        frame.insert(1, "股票代码", self.symbol)
        self.kline = frame
        self.benchmark_close = None
        if with_benchmark:
            try:
                bench_rows = self._fetch(self.benchmark_key, count, timeout)
                if bench_rows:
                    bench = pd.DataFrame(
                        [row[:2] for row in bench_rows], columns=["日期", "收盘"]
                    )
                    bench["日期"] = pd.to_datetime(bench["日期"]).dt.strftime("%Y-%m-%d")
                    self.benchmark_close = bench.set_index("日期")["收盘"].astype(float)
            except Exception:
                # 基准不可用不影响个股预测，只是市场相对特征退化为 0
                self.benchmark_close = None

    @staticmethod
    def _prefix(symbol):
        head = symbol[:1]
        if head in ("5", "6", "9"):
            return "sh"
        if head in ("4", "8"):
            return "bj"
        return "sz"

    def _fetch(self, key, count, timeout):
        url = f"{self.endpoint}?param={key},day,,,{count},qfq"
        req = Request(url, headers={"Referer": "https://gu.qq.com/", "User-Agent": "Mozilla/5.0"})
        payload = json.loads(urlopen(req, timeout=timeout).read().decode("utf-8"))
        if payload.get("code") != 0:
            raise RuntimeError(f"腾讯行情返回错误: {payload.get('msg') or payload.get('code')}")
        data = payload.get("data", {}).get(key, {})
        return data.get("qfqday") or data.get("day") or []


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

    def __init__(self, n_symbols=20, n_days=400, seed=42, end=None):
        end = pd.Timestamp(end) if end is not None else pd.Timestamp.today().normalize()
        self.dates = pd.bdate_range(end=end, periods=n_days).strftime("%Y-%m-%d")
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
