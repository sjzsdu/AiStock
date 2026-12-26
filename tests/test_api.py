import subprocess
import sys

import pytest

from ai_stocks.base_stocks import BaseStocks
from ai_stocks.stock_info import StockInfo
from ai_stocks.stock_predictor import StockPredictor


def test_no_circular_import_from_datas_package():
    result = subprocess.run(
        [sys.executable, "-c", "import ai_stocks.datas.stock_dataloader"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_stock_info_uses_symbol_and_default_predicts(monkeypatch):
    captured = []

    class FakePredict:
        name = "stock"
        def __init__(self, symbol, **kwargs):
            captured.append(symbol)
            self.symbol = symbol
        def train(self, **kwargs):
            return "trained"
        def predict(self):
            return self

    monkeypatch.setattr("ai_stocks.stock_info.predictions_list", [FakePredict])
    info = StockInfo("601688")
    assert captured == ["601688"]
    assert info.train() == {"stock": "trained"}


def test_base_stocks_empty_symbols_guards():
    class EmptyStocks(BaseStocks):
        def create_prediction_instance(self, symbol, **kwargs):
            raise AssertionError("should not be called")

    stocks = EmptyStocks(symbols=[])
    assert stocks.evaluate() == ({}, 0.0)
    with pytest.raises(ValueError, match="symbols"):
        stocks.module_file()


def test_stock_predictor_predict_defaults_to_all_symbols(monkeypatch):
    class FakePrediction:
        def __init__(self, symbol, **kwargs):
            self.symbol = symbol
            self.predicted = False
        def predict(self):
            self.predicted = True
            return self
        def grow_percent(self):
            return 6.0

    monkeypatch.setattr("ai_stocks.stock_predictor.StockPrediction", FakePrediction)
    predictor = StockPredictor(symbols=["601688", "000001"])
    assert set(predictor.symbols) == {"601688", "000001"}
    predictor.predict()
    predictor.predict_all()
    assert len(predictor.stocks_by_growth[5]) == 2


def test_stock_info_predict_next_day(monkeypatch):
    import numpy as np

    class FakePredict:
        name = "stock"
        def __init__(self, symbol, **kwargs):
            self.symbol = symbol
        def predict(self):
            self.predicts = np.array([12.5, 13.0, 13.5])
            return self

    monkeypatch.setattr("ai_stocks.stock_info.predictions_list", [FakePredict])
    assert StockInfo("601688").predict_next_day() == 12.5


def test_base_stocks_propagates_data_dir_to_all_instance_calls(tmp_path):
    calls = []

    class FakePrediction:
        def __init__(self, symbol, **kwargs):
            calls.append(kwargs)

        def train(self, **kwargs):
            return "trained"

        def evaluate(self, **kwargs):
            return 1.0

        def predict(self, **kwargs):
            return "predicted"

        def module_file(self):
            return str(tmp_path / "ckpt.pth")

        def train_test(self, **kwargs):
            return None

    class RecordingStocks(BaseStocks):
        def create_prediction_instance(self, symbol, **kwargs):
            return FakePrediction(symbol, **kwargs)

    stocks = RecordingStocks(symbols=["601688"], data_dir=tmp_path, epochs=1)
    stocks.train()
    stocks.evaluate()
    stocks.predict()
    assert stocks.module_file() == str(tmp_path / "ckpt.pth")
    stocks.train_test()
    assert len(calls) == 5
    assert all(call["data_dir"] == tmp_path for call in calls)
    assert stocks._get_history_file().exists()
    assert stocks._get_history_file().parent.parent == tmp_path


def test_base_stocks_history_key_varies_with_config(tmp_path):
    class DummyStocks(BaseStocks):
        def create_prediction_instance(self, symbol, **kwargs):
            raise AssertionError("not used")

    s1 = DummyStocks(symbols=[], data_dir=tmp_path, epochs=10)
    s2 = DummyStocks(symbols=[], data_dir=tmp_path, epochs=20)
    assert s1._get_history_file() != s2._get_history_file()
