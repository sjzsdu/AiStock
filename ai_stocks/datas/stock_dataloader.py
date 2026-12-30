import numpy as np

from ai_stocks.handlers import StockHandler
from .base_dataloader import BaseDataloader
from .panel import relative_features


class StockDataloader(BaseDataloader):
    """多步日收益率预测：特征无量纲，Y[i] = 未来 horizon 天逐日收益率。"""

    feature_cols = ["ret_1", "amplitude", "volume_ratio", "volatility_20", "ma_bias_5", "ma_bias_20"]

    def __init__(self, symbol, handler=None, **kwargs):
        self.symbol = symbol
        self.data_handler = handler if handler is not None else StockHandler(symbol)
        kwargs.setdefault("sequence_length", 90)
        kwargs.setdefault("horizon", 5)
        kwargs.setdefault("test_ratio", 0.2)
        origin = self.data_handler.origin.reset_index(drop=True)
        data = relative_features(origin.set_index("日期"))[self.feature_cols].reset_index(drop=True)
        self.close = origin["收盘"].astype(float).reset_index(drop=True)
        self.last_close = float(self.close.iloc[-1])
        super().__init__(data, self.feature_cols, ["ret_1"], scale_labels=False,
                         source=getattr(self.data_handler, "source", None), **kwargs)

    def _create_sequences(self, data):
        n = len(data) - self.sequence_length - self.horizon + 1
        if n <= 0:
            raise ValueError("data too short for sequence_length and horizon")
        features = data[self.feature_cols].to_numpy(dtype=np.float32)
        close = self.close.to_numpy(dtype=np.float64)
        X = np.stack([features[i : i + self.sequence_length] for i in range(n)])
        Y = np.stack([
            close[i + self.sequence_length : i + self.sequence_length + self.horizon]
            / close[i + self.sequence_length - 1 : i + self.sequence_length + self.horizon - 1] - 1
            for i in range(n)
        ]).astype(np.float32)
        return X, Y

    def recent_closes(self):
        return self.close.iloc[-self.sequence_length:].to_numpy(dtype=np.float64)
