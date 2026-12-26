"""批量股票预测器基类：按配置隔离训练历史，支持 index 成分股筛选。"""

from abc import ABC, abstractmethod
from datetime import datetime
import json
from pathlib import Path

from ai_stocks.config import DEFAULT_DATA_DIR
from ai_stocks.utils import generate_short_md5, is_a_share


class BaseStocks(ABC):
    def __init__(self, symbols=None, index=None, start=None, limit=None, **kwargs):
        self.data_dir = kwargs.pop("data_dir", DEFAULT_DATA_DIR)
        self.kwargs = kwargs
        self.symbols = list(symbols) if symbols is not None else []
        if index:
            from china_stock_data import StockMarket
            self.stock_market = StockMarket(index)
            codes = self.stock_market["index_codes"]
            start = start or 0
            limit = limit if limit is not None else len(codes)
            for symbol in codes[start : min(start + limit, len(codes))]:
                if is_a_share(symbol):
                    self.symbols.append(symbol)
        self.trained_stocks = self._load_training_history()

    def _config_key(self):
        return generate_short_md5(json.dumps(self.kwargs, sort_keys=True, default=str, ensure_ascii=False))

    def _get_history_file(self):
        path = Path(self.data_dir) / "training_history"
        path.mkdir(parents=True, exist_ok=True)
        return path / f"{self.__class__.__name__}_{self._config_key()}.json"

    def _load_training_history(self):
        history_file = self._get_history_file()
        if history_file.exists():
            with history_file.open("r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save_training_history(self):
        history_file = self._get_history_file()
        tmp = history_file.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(self.trained_stocks, f)
        tmp.replace(history_file)

    def train(self, **kwargs):
        res = {}
        for i, symbol in enumerate(self.symbols):
            if symbol in self.trained_stocks:
                print(f"跳过已训练的股票 {symbol}, 上次训练时间: {self.trained_stocks[symbol]}")
                continue
            stock = self.create_prediction_instance(symbol, data_dir=self.data_dir, **self.kwargs)
            res[symbol] = stock.train(**kwargs)
            self.trained_stocks[symbol] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self._save_training_history()
            del stock
            print(f"{symbol}训练完成", f"已完成{i + 1}/{len(self.symbols)}")
        return res

    def evaluate(self, **kwargs):
        res, metrics = {}, []
        for symbol in self.symbols:
            stock = self.create_prediction_instance(symbol, data_dir=self.data_dir, **self.kwargs)
            metric = stock.evaluate(**kwargs)
            res[symbol] = metric
            metrics.append(metric)
            print(f"{symbol}评估完成", f"指标: {metric}")
            del stock
        return res, (sum(metrics) / len(metrics) if metrics else 0.0)

    def predict(self, **kwargs):
        res = {}
        for symbol in self.symbols:
            stock = self.create_prediction_instance(symbol, data_dir=self.data_dir, **self.kwargs)
            res[symbol] = stock.predict(**kwargs)
            del stock
        return res

    def module_file(self):
        if not self.symbols:
            raise ValueError("no symbols configured")
        stock = self.create_prediction_instance(self.symbols[0], data_dir=self.data_dir, **self.kwargs)
        try:
            return stock.module_file()
        finally:
            del stock

    @abstractmethod
    def create_prediction_instance(self, symbol, **kwargs):
        """创建单只股票的预测实例。"""

    def train_test(self, **kwargs):
        for symbol in self.symbols:
            stock = self.create_prediction_instance(symbol, data_dir=self.data_dir, **self.kwargs)
            stock.train_test(**kwargs)
            del stock
