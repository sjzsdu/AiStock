from .base_handler import BaseStockHandler


class StockHandler(BaseStockHandler):
    def handle_data(self):
        self.origin = self.stock_data.kline.copy().reset_index(drop=True)
        if "成交量" in self.origin.columns:
            self.origin["成交量"] = self.origin["成交量"].astype(float)
        return self.origin
