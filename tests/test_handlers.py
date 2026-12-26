import numpy as np
import pandas as pd

from ai_stocks.handlers.stock_data_handler import StockDataHandler
from ai_stocks.handlers.stock_handler import StockHandler
from tests.conftest import make_ohlcv


class FakeStockData:
    def __init__(self, kline, chip=None):
        self.kline = kline
        self.chip = chip if chip is not None else pd.DataFrame({"日期": kline["日期"]})


class FakeMarketData:
    def __init__(self, dates):
        self.us_index = pd.DataFrame({"date": dates, "close": 100.0, "volume": 1000.0})
        self.market_motion = pd.DataFrame({"日期": dates, "沪深300指数": 3000.0})


def make_extra(n=120, start="2020-01-01"):
    dates = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d")
    return (
        pd.DataFrame({
            "日期": dates,
            "涨跌额": 0.1, "平均": 10.0, "加权平均": 10.0, "获利比例": 0.5, "平均成本": 10.0,
            "90成本-低": 9.0, "90成本-高": 11.0, "90集中度": 0.1,
            "70成本-低": 9.5, "70成本-高": 10.5, "70集中度": 0.05,
        }),
        FakeMarketData(dates),
    )


def test_causal_labels_do_not_depend_on_future_prices():
    ohlcv = make_ohlcv(n=120, seed=3)
    chip, market = make_extra(120)
    cut = 60
    base = StockDataHandler("601688",
                            stock_data=FakeStockData(ohlcv.copy(), chip.copy()),
                            market_data=market)
    mutated = ohlcv.copy()
    mutated.loc[cut:, ["开盘", "收盘", "最高", "最低"]] *= 3.0
    changed = StockDataHandler("601688",
                               stock_data=FakeStockData(mutated, chip.copy()),
                               market_data=market)
    assert (base.origin["操盘"].iloc[:cut] == changed.origin["操盘"].iloc[:cut]).all()


def test_labels_are_valid_actions():
    ohlcv = make_ohlcv(n=80, seed=5)
    chip, market = make_extra(80)
    handler = StockDataHandler("601688", stock_data=FakeStockData(ohlcv, chip), market_data=market)
    assert set(handler.data["操盘"].unique()).issubset({0, 1, 2})


def test_normalization_fits_on_train_slice_only():
    ohlcv = make_ohlcv(n=100, seed=1)
    h1 = StockHandler("601688", stock_data=FakeStockData(ohlcv.copy()))
    mutated = ohlcv.copy()
    mutated.loc[80:, ["开盘", "收盘", "最高", "最低"]] *= 5.0
    h2 = StockHandler("601688", stock_data=FakeStockData(mutated))
    np.testing.assert_allclose(h1.data["收盘"].iloc[:80], h2.data["收盘"].iloc[:80])
    np.testing.assert_allclose(h1.unnormalize_price(h1.data["收盘"].iloc[0]), ohlcv["收盘"].iloc[0], atol=1e-4)


def test_nonzero_pandas_index_is_supported():
    ohlcv = make_ohlcv(n=80, seed=9)
    ohlcv.index = range(100, 180)
    chip, market = make_extra(80)
    handler = StockDataHandler("601688", stock_data=FakeStockData(ohlcv, chip), market_data=market)
    assert len(handler.data) == 80
