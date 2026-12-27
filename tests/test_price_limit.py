"""涨跌停约束与相对收益标签测试。"""

import numpy as np
import pytest
import torch

from ai_stocks.datas import StockDataloader
from ai_stocks.handlers import StockHandler
from ai_stocks.predictions import StockPrediction
from ai_stocks.utils import daily_limit_ratio
from tests.conftest import make_ohlcv
from tests.test_handlers import FakeStockData


def handler(seed=0, factor=1.0):
    ohlcv = make_ohlcv(n=160, seed=seed)
    if factor != 1.0:
        for col in ["开盘", "收盘", "最高", "最低"]:
            ohlcv[col] *= factor
    return StockHandler("601688", stock_data=FakeStockData(ohlcv))


def test_daily_limit_ratio_by_board():
    assert daily_limit_ratio("601688") == 0.10
    assert daily_limit_ratio("300750") == 0.20
    assert daily_limit_ratio("688981") == 0.20
    assert daily_limit_ratio("000001") == 0.10


def test_stock_loader_features_and_labels_are_scale_invariant():
    kwargs = {"sequence_length": 10, "horizon": 3, "test_ratio": 0.2, "purge_gap": 12}
    a = StockDataloader("601688", handler=handler(), **kwargs)
    b = StockDataloader("601688", handler=handler(factor=3.0), **kwargs)
    assert not any(col in a.feature_cols for col in ["开盘", "收盘", "最高", "最低"])
    Xa, Ya = a.create_sequences()
    Xb, Yb = b.create_sequences()
    np.testing.assert_allclose(Xa, Xb, atol=1e-4)
    np.testing.assert_allclose(Ya, Yb, atol=1e-4)
    assert Ya.shape == (len(Xa), 3)
    # 标签应是逐日收益率，绝对值远小于 1
    assert np.abs(Ya).max() < 0.5
    assert b.last_close == pytest.approx(3.0 * a.last_close, rel=1e-5)


@pytest.mark.parametrize("symbol,expected_limit", [("601688", 0.10), ("300750", 0.20), ("688981", 0.20)])
def test_predict_clamps_to_daily_limit(tmp_path, symbol, expected_limit):
    kwargs = {"sequence_length": 10, "horizon": 3, "test_ratio": 0.2, "purge_gap": 12}
    pred = StockPrediction(symbol, handler=handler(), loader_kwargs=kwargs, data_dir=tmp_path, epochs=1)
    pred.model.forward = lambda x: torch.full((x.shape[0], 3), 5.0)  # 极端无界输出

    pred.predict()
    last_close = pred.vals[-1]
    assert np.allclose(pred.predicted_returns, expected_limit)
    assert pred.predicts[0] <= last_close * (1 + expected_limit) + 1e-6
    assert pred.predicts[0] >= last_close * (1 - expected_limit) - 1e-6
    assert abs(pred.grow_percent()) <= expected_limit * 100 + 1e-6
    for k, price in enumerate(pred.predicts, start=1):
        assert price <= last_close * (1 + expected_limit) ** k + 1e-6
        assert price >= last_close * (1 - expected_limit) ** k - 1e-6


def test_limit_ratio_override_for_st(tmp_path):
    kwargs = {"sequence_length": 10, "horizon": 2, "test_ratio": 0.2, "purge_gap": 11}
    pred = StockPrediction("601688", handler=handler(), loader_kwargs=kwargs,
                           data_dir=tmp_path, epochs=1, limit_ratio=0.05)
    pred.model.forward = lambda x: torch.full((x.shape[0], 2), -5.0)
    pred.predict()
    assert np.allclose(pred.predicted_returns, -0.05)
    assert abs(pred.grow_percent()) <= 5.0 + 1e-6
