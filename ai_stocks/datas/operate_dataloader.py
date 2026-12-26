from ai_stocks.handlers import StockDataHandler
from .base_dataloader import BaseDataloader, fit_handler_normalization


class OperateDataloader(BaseDataloader):
    feature_cols = [
        "开盘", "收盘", "最高", "最低", "成交量", "成交额", "振幅", "涨跌幅", "涨跌额", "换手率",
        "平均", "加权平均", "获利比例", "平均成本", "90成本-低", "90成本-高", "90集中度",
        "70成本-低", "70成本-高", "70集中度", "操盘",
    ]
    label_cols = ["操盘"]

    def __init__(self, symbol, handler=None, **kwargs):
        self.data_handler = handler if handler is not None else StockDataHandler(symbol)
        kwargs.setdefault("sequence_length", 30)
        kwargs.setdefault("horizon", 1)
        kwargs.setdefault("test_ratio", 0.2)
        fit_handler_normalization(
            self.data_handler, kwargs["sequence_length"], kwargs["horizon"],
            kwargs["test_ratio"], kwargs.get("purge_gap"),
        )
        data = self.data_handler.data[self.feature_cols]
        super().__init__(data, self.feature_cols, self.label_cols, scale_labels=False, **kwargs)
