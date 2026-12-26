from ai_stocks.handlers import StockDataHandler
from .base_dataloader import BaseDataloader, fit_handler_normalization


class PriceDataloader(BaseDataloader):
    feature_cols = [
        "开盘", "成交量", "成交额", "涨跌额", "年", "月", "日", "星期",
        "us_price", "us_volume", "沪深300指数",
    ]
    label_cols = ["收盘"]

    def __init__(self, symbol, handler=None, **kwargs):
        self.data_handler = handler if handler is not None else StockDataHandler(symbol)
        kwargs.setdefault("sequence_length", 30)
        kwargs.setdefault("horizon", 1)
        kwargs.setdefault("test_ratio", 0.2)
        fit_handler_normalization(
            self.data_handler, kwargs["sequence_length"], kwargs["horizon"],
            kwargs["test_ratio"], kwargs.get("purge_gap"),
        )
        super().__init__(self.data_handler.data, self.feature_cols, self.label_cols, scale_labels=False, **kwargs)

    def inverse_transform_labels(self, values):
        return self.data_handler.unnormalize_price(values)
