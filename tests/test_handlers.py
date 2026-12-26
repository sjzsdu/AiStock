import numpy as np
import pandas as pd

from ai_stocks.datas.price_dataloader import PriceDataloader
from ai_stocks.datas.stock_dataloader import StockDataloader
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


def _first_test_feature_row(loader):
    """从真实切分结果反推首个测试样本的特征行，而非硬编码 80% 行边界。"""
    X_train, X_test, _, _ = loader.get_dataset()
    assert len(X_test) > 0
    return len(X_train) + loader.purge_gap


def test_stock_loader_normalization_ignores_test_rows():
    ohlcv = make_ohlcv(n=200, seed=4)
    kwargs = {"sequence_length": 20, "horizon": 5, "test_ratio": 0.2}
    handler = StockHandler("601688", stock_data=FakeStockData(ohlcv.copy()))
    loader = StockDataloader("601688", handler=handler, **kwargs)
    first_test_row = _first_test_feature_row(loader)
    assert loader.split_plan["train_data_end"] <= first_test_row

    base_stats = (handler.max_price, handler.min_price, handler.price_scale, dict(handler.other_scales))
    base_train_close = loader.data.iloc[:first_test_row]["收盘"].to_numpy().copy()

    mutated = ohlcv.copy()
    mutated.loc[first_test_row:, ["开盘", "收盘", "最高", "最低"]] *= 5.0
    mutated_handler = StockHandler("601688", stock_data=FakeStockData(mutated))
    mutated_loader = StockDataloader("601688", handler=mutated_handler, **kwargs)

    assert (mutated_handler.max_price, mutated_handler.min_price,
            mutated_handler.price_scale, dict(mutated_handler.other_scales)) == base_stats
    np.testing.assert_allclose(mutated_loader.data.iloc[:first_test_row]["收盘"].to_numpy(), base_train_close)


def test_price_loader_normalization_ignores_test_rows():
    ohlcv = make_ohlcv(n=200, seed=6)
    chip, market = make_extra(200)
    kwargs = {"sequence_length": 20, "horizon": 3, "test_ratio": 0.2}
    handler = StockDataHandler("601688", stock_data=FakeStockData(ohlcv.copy(), chip.copy()),
                               market_data=market)
    loader = PriceDataloader("601688", handler=handler, **kwargs)
    first_test_row = _first_test_feature_row(loader)
    assert loader.split_plan["train_data_end"] <= first_test_row

    numeric_cols = loader.data.select_dtypes(include=[np.number]).columns
    base_stats = (handler.max_price, handler.min_price, handler.price_scale, dict(handler.other_scales))
    base_train = loader.data.iloc[:first_test_row][numeric_cols].to_numpy().copy()

    mutated = ohlcv.copy()
    mutated.loc[first_test_row:, ["开盘", "收盘", "最高", "最低", "成交量"]] *= 5.0
    mutated_handler = StockDataHandler("601688", stock_data=FakeStockData(mutated, chip.copy()),
                                       market_data=market)
    mutated_loader = PriceDataloader("601688", handler=mutated_handler, **kwargs)

    assert (mutated_handler.max_price, mutated_handler.min_price,
            mutated_handler.price_scale, dict(mutated_handler.other_scales)) == base_stats
    np.testing.assert_allclose(
        mutated_loader.data.iloc[:first_test_row][numeric_cols].to_numpy(), base_train
    )


def test_nonzero_pandas_index_is_supported():
    ohlcv = make_ohlcv(n=80, seed=9)
    ohlcv.index = range(100, 180)
    chip, market = make_extra(80)
    handler = StockDataHandler("601688", stock_data=FakeStockData(ohlcv, chip), market_data=market)
    assert len(handler.data) == 80
