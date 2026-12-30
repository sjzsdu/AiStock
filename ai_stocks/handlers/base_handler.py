"""行情数据清洗层基类：统一只在训练区间拟合归一化参数。"""

import math
from abc import ABC, abstractmethod

import pandas as pd

from ai_stocks.config import DATE_FORMAT


class BaseStockHandler(ABC):
    price_cols = ["开盘", "收盘", "最高", "最低"]
    other_cols = []

    def __init__(self, symbol, stock_data=None, market_data=None, days=365 * 10, train_ratio=0.8):
        self.symbol = symbol
        self.train_ratio = train_ratio
        self.stock_data = stock_data if stock_data is not None else self._load_stock_data(symbol, days)
        # 数据来源标识：参与 checkpoint key，避免合成行情与真实行情的权重互相覆盖
        self.source = getattr(self.stock_data, "source", "real")
        self.market_data = market_data
        self.handle_data()
        self.format_data()

    @staticmethod
    def _load_stock_data(symbol, days):
        from china_stock_data import StockData
        return StockData(symbol, days=days)

    @staticmethod
    def _load_market_data():
        from china_stock_data import StockMarket
        return StockMarket()

    @abstractmethod
    def handle_data(self):
        """构建 self.origin（原始合并后的 DataFrame）。"""

    def _fit_normalization(self, data, train_end=None):
        if train_end is None:
            train_end = max(1, int(len(data) * self.train_ratio))
        train = data.iloc[:train_end]
        self.max_price = math.ceil(train["最高"].max())
        self.min_price = math.floor(train["最低"].min())
        self.price_scale = self.max_price - self.min_price or 1.0
        self.other_scales = {}
        for col in self.other_cols:
            col_min = train[col].min()
            span = train[col].max() - col_min
            self.other_scales[col] = (col_min, span if span != 0 else 1.0)

    def normalize_price(self, val):
        return (val - self.min_price) / self.price_scale

    def unnormalize_price(self, val):
        return val * self.price_scale + self.min_price

    def min_max_normalize(self, series):
        col_min, scale = self.other_scales[series.name]
        return (series - col_min) / scale

    def format_data(self, train_end=None):
        data = self.origin.copy().reset_index(drop=True)
        self._fit_normalization(data, train_end)
        if "股票代码" in data.columns:
            data = data.drop(["股票代码"], axis=1)
        data[self.price_cols] = data[self.price_cols].apply(self.normalize_price)
        if self.other_cols:
            data[self.other_cols] = data[self.other_cols].apply(self.min_max_normalize)
        self.data = data
        return data

    def add_date_features(self, data):
        dates = pd.to_datetime(data["日期"], format=DATE_FORMAT)
        data["年"] = dates.dt.year / 2000
        data["月"] = dates.dt.month / 12
        data["日"] = dates.dt.day / 30
        data["星期"] = dates.dt.day_of_week / 7
        return data
