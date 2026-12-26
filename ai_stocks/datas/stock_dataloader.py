import numpy as np

from ai_stocks.handlers import StockHandler
from .base_dataloader import BaseDataloader, fit_handler_normalization


class StockDataloader(BaseDataloader):
    """多步收盘价预测：Y[i] = 未来 horizon 天的归一化收盘价序列。"""

    feature_cols = ["开盘", "收盘", "最高", "最低", "成交量"]
    label_cols = ["收盘"]

    def __init__(self, symbol, handler=None, **kwargs):
        self.symbol = symbol
        self.data_handler = handler if handler is not None else StockHandler(symbol)
        kwargs.setdefault("sequence_length", 90)
        kwargs.setdefault("horizon", 5)
        kwargs.setdefault("test_ratio", 0.2)
        fit_handler_normalization(
            self.data_handler, kwargs["sequence_length"], kwargs["horizon"],
            kwargs["test_ratio"], kwargs.get("purge_gap"),
        )
        super().__init__(self.data_handler.data, self.feature_cols, self.label_cols, scale_labels=False, **kwargs)

    def _create_sequences(self, data):
        n = len(data) - self.sequence_length - self.horizon + 1
        if n <= 0:
            raise ValueError("data too short for sequence_length and horizon")
        features = data[self.feature_cols].to_numpy(dtype=np.float32)
        labels = data[self.label_cols].to_numpy(dtype=np.float32)
        X = np.stack([features[i : i + self.sequence_length] for i in range(n)])
        Y = np.stack([labels[i + self.sequence_length : i + self.sequence_length + self.horizon] for i in range(n)])
        return X, Y

    def inverse_transform_labels(self, values):
        return self.data_handler.unnormalize_price(values)
