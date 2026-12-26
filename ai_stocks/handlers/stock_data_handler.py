"""K线 + 筹码 + 外围指数数据清洗，以及因果买卖点标注。"""

import pandas as pd
from scipy.signal import find_peaks

from .base_handler import BaseStockHandler

ACTION_MAP = {"buy": 0, "sell": 1, "inaction": 2}


class StockDataHandler(BaseStockHandler):
    price_cols = [
        "开盘", "收盘", "最高", "最低", "涨跌额", "平均", "加权平均", "平均成本",
        "90成本-低", "90成本-高", "70成本-低", "70成本-高",
    ]
    other_cols = ["成交量", "成交额", "us_volume", "us_price", "沪深300指数"]

    def __init__(self, symbol, stock_data=None, market_data=None, days=365 * 10,
                 train_ratio=0.8, lookback=20):
        self.lookback = lookback
        super().__init__(symbol, stock_data=stock_data,
                         market_data=market_data if market_data is not None else self._load_market_data(),
                         days=days, train_ratio=train_ratio)

    def handle_data(self):
        kline = self.stock_data.kline.reset_index(drop=True)
        chip = self.stock_data.chip.reset_index(drop=True)
        origin = pd.merge(kline, chip, on="日期", how="left").fillna(0)

        us_index = self.market_data.us_index.rename(
            columns={"date": "日期", "close": "us_price", "volume": "us_volume"}
        )
        origin = pd.merge(origin, self.market_data.market_motion, on="日期", how="left").fillna(0)
        origin = pd.merge(origin, us_index, on="日期", how="left").fillna(0)
        origin = origin.reset_index(drop=True)

        close_prices = origin["收盘"].to_numpy(dtype=float)
        origin["操盘"] = [
            self.determine_action(i, close_prices, self.lookback)
            for i in range(len(close_prices))
        ]
        self.origin = origin
        return origin

    @staticmethod
    def find_peaks_and_troughs(prices, distance=5, prominence=1):
        peaks, _ = find_peaks(prices, distance=distance, prominence=prominence)
        troughs, _ = find_peaks(-prices, distance=distance, prominence=prominence)
        return peaks, troughs

    def determine_action(self, row_index, prices, lookback=20):
        """只用 row_index 及之前的收盘价判定，不含未来信息。"""
        start = max(0, row_index - lookback)
        trailing = prices[start : row_index + 1]
        peaks, troughs = self.find_peaks_and_troughs(trailing)
        for trough in troughs:
            abs_idx = start + trough
            if abs_idx >= row_index - 5 and prices[row_index] <= prices[abs_idx] * 1.05:
                return "buy"
        for peak in peaks:
            abs_idx = start + peak
            if abs_idx >= row_index - 3 and prices[row_index] >= prices[abs_idx] * 0.95:
                return "sell"
        return "inaction"

    def format_data(self, train_end=None):
        data = super().format_data(train_end=train_end)
        data["操盘"] = data["操盘"].map(ACTION_MAP).astype(int)
        self.add_date_features(data)
        self.data = data
        return self

    def plot_signals(self, days=None):
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt

        origin = self.origin.copy()
        origin["日期"] = pd.to_datetime(origin["日期"])
        data_to_plot = origin.tail(days) if days is not None else origin

        fig, ax = plt.subplots(figsize=(14, 7))
        ax.plot(data_to_plot["日期"], data_to_plot["收盘"], label="Close Price", color="blue", linewidth=1.5)
        for action, label, marker, color in [("buy", "Buy Signal", "^", "green"), ("sell", "Sell Signal", "v", "red")]:
            signals = data_to_plot[data_to_plot["操盘"] == action]
            ax.scatter(signals["日期"], signals["收盘"], label=label, marker=marker, color=color, s=100)
        ax.set_title("Stock Price with Buy and Sell Signals")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=10))
        fig.autofmt_xdate()
        plt.show()
