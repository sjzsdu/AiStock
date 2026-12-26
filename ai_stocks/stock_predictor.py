from ai_stocks.predictions import StockPrediction
from ai_stocks.utils import is_a_share


class StockPredictor:
    def __init__(self, symbols=None, index=None, start=None, limit=None, **kwargs):
        self.stocks: dict[str, StockPrediction] = {}
        self.kwargs = kwargs
        self.stocks_by_growth = None
        self.symbols = list(symbols) if symbols is not None else []

        if index:
            from china_stock_data import StockMarket
            codes = StockMarket(index)["index_codes"]
            start = start or 0
            limit = limit if limit is not None else len(codes)
            for symbol in codes[start : min(start + limit, len(codes))]:
                if is_a_share(symbol) and symbol not in self.symbols:
                    self.symbols.append(symbol)

        for symbol in self.symbols:
            self.stocks[symbol] = StockPrediction(symbol, **kwargs)

    def train(self):
        for symbol, stock in self.stocks.items():
            stock.train()
            print(f"{symbol} trained")

    def predict(self, symbols=None):
        results = {}
        for symbol in (self.symbols if symbols is None else symbols):
            stock = self.stocks.get(symbol) or StockPrediction(symbol=symbol, **self.kwargs)
            results[symbol] = stock.predict()
        return results

    def predict_all(self):
        if self.stocks_by_growth is not None:
            return self
        self.stocks_by_growth = {i: [] for i in range(1, 6)}
        for symbol, stock in self.stocks.items():
            st = stock.predict()
            growth = st.grow_percent()
            self.stocks[symbol] = st
            for i in range(5, 1, -1):
                if growth > i:
                    self.stocks_by_growth[i].append(st)
                    break
        return self

    def show_predicts(self, percent=5):
        for stock in self.stocks_by_growth.get(percent, []) if self.stocks_by_growth else []:
            print(f"{stock.symbol} will grow {stock.grow_percent()}%")
            stock.show()
