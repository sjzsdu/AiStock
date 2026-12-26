"""四个具体预测器的端到端离线验证（注入合成 handler/loader，不访问外网）。"""

import numpy as np
import torch
from torch.utils.data import DataLoader

from ai_stocks.handlers import StockHandler
from ai_stocks.predictions import (
    KlinePrediction, OperatePrediction, PricePrediction, StockPrediction,
)
from tests.conftest import make_ohlcv
from tests.test_handlers import FakeStockData, make_extra


def make_stock_handler(symbol="601688", seed=0):
    return StockHandler(symbol, stock_data=FakeStockData(make_ohlcv(n=120, seed=seed)))


def make_data_handler(symbol="601688", seed=0):
    ohlcv = make_ohlcv(n=120, seed=seed)
    chip, market = make_extra(120)
    return StockDataHandlerFactory(symbol, ohlcv, chip, market)


def StockDataHandlerFactory(symbol, ohlcv, chip, market):
    from ai_stocks.handlers import StockDataHandler
    return StockDataHandler(symbol, stock_data=FakeStockData(ohlcv, chip), market_data=market)


def test_stock_prediction_end_to_end_and_checkpoint_isolation(tmp_path):
    loader_kwargs = {"sequence_length": 20, "horizon": 3, "test_ratio": 0.2, "purge_gap": 22, "batch_size": 8}
    p1 = StockPrediction("601688", handler=make_stock_handler("601688"), loader_kwargs=loader_kwargs,
                         data_dir=tmp_path, epochs=1)
    p2 = StockPrediction("000001", handler=make_stock_handler("000001", seed=1), loader_kwargs=loader_kwargs,
                         data_dir=tmp_path, epochs=1)
    p1.train()
    assert p1.evaluate() >= 0
    result = p1.predict()
    assert result is p1
    assert len(p1.vals) == 20 and len(p1.predicts) == 3
    assert 5 < p1.predicts[0] < 25  # 还原到真实价格区间
    assert np.isfinite(p1.grow_percent())
    assert p1.file != p2.file
    assert p1.file.exists()


def test_price_and_operate_prediction_end_to_end(tmp_path):
    handler = make_data_handler()
    common = {"sequence_length": 10, "test_ratio": 0.2, "purge_gap": 10, "batch_size": 8, "epochs": 1}
    price = PricePrediction("601688", handler=handler, data_dir=tmp_path, **common)
    price.train()
    assert price.evaluate() >= 0
    assert price.evaluate_recent().df.shape[1] == 2

    operate = OperatePrediction("601688", handler=handler, data_dir=tmp_path, **common)
    operate.train()
    assert 0.0 <= operate.evaluate() <= 1.0
    assert operate.predict().shape[0] == 1


class FakeKlineLoader:
    def get_train_loader(self):
        x = np.random.default_rng(0).normal(size=(12, 60, 60)).astype(np.float32)
        y = np.eye(5, dtype=np.float32)[np.arange(12) % 5]
        return DataLoader(list(zip(torch.from_numpy(x), torch.from_numpy(y))), batch_size=4)

    def get_test_loader(self):
        return self.get_train_loader()

    def get_recent_data(self):
        return np.random.default_rng(1).normal(size=(60, 60)).astype(np.float32)


def test_kline_prediction_end_to_end(tmp_path):
    pred = KlinePrediction("601688", loader=FakeKlineLoader(), data_dir=tmp_path, epochs=1)
    pred.train()
    assert 0.0 <= pred.evaluate() <= 1.0
    assert pred.predict().shape == (1, 5)
