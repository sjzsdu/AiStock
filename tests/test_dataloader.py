import numpy as np
import pandas as pd
import pytest

from ai_stocks.datas.base_dataloader import BaseDataloader
from ai_stocks.datas.stock_dataloader import StockDataloader
from ai_stocks.handlers import StockHandler
from tests.conftest import make_ohlcv
from tests.test_handlers import FakeStockData


def assert_no_train_test_overlap(dl):
    X_train, X_test, Y_train, _ = dl.get_dataset()
    assert len(X_train) > 0 and len(X_test) > 0
    first_test_feature_pos = len(X_train) + dl.purge_gap
    last_train_label_pos = dl.sequence_length + dl.horizon - 1 + (len(Y_train) - 1)
    assert last_train_label_pos < first_test_feature_pos


def test_sequence_alignment_next_day(loader, frame):
    X, Y = loader.create_sequences()
    assert X.shape == (90, 10, 2)
    assert Y.shape == (90,)
    np.testing.assert_allclose(X[0, -1, 0], frame["f1"].iloc[9])
    np.testing.assert_allclose(Y[0], frame["label"].iloc[10])


def test_sequence_alignment_with_horizon(frame):
    dl = BaseDataloader(frame, ["f1", "f2"], ["label"], sequence_length=10, horizon=5)
    X, Y = dl.create_sequences()
    assert len(X) == len(Y) == 86
    np.testing.assert_allclose(Y[0], frame["label"].iloc[14])


def test_chronological_split_with_purge_gap(loader, frame):
    X_train, X_test, Y_train, Y_test = loader.get_dataset()
    assert len(X_train) + len(X_test) + loader.purge_gap == len(loader.create_sequences()[0])
    # 训练集最后一个样本的标签时间早于测试集第一个样本的特征起点
    X, Y = loader.create_sequences()
    last_train_label_pos = loader.sequence_length + loader.horizon - 1 + (len(Y_train) - 1)
    first_test_feature_pos = len(X_train) + loader.purge_gap
    assert last_train_label_pos < first_test_feature_pos


def test_predict_uses_only_real_recent_data(loader, frame):
    X, Y = loader.create_sequences(is_predict=True)
    assert X.shape == (1, 10, 2)
    np.testing.assert_allclose(X[0, -1, 0], frame["f1"].iloc[-1])
    assert Y.shape == (1, 1)


def test_recent_data_shape(loader, frame):
    recent = loader.get_recent_data()
    assert recent.shape == (10, 2)
    np.testing.assert_allclose(recent[-1, 0], frame["f1"].iloc[-1])


def test_get_key_stable_and_depends_on_config(loader, frame):
    same = BaseDataloader(frame, ["f1", "f2"], ["label"], sequence_length=10, horizon=1,
                          test_ratio=0.2, purge_gap=10, batch_size=8)
    other = BaseDataloader(frame, ["f1", "f2"], ["label"], sequence_length=20, horizon=1,
                           test_ratio=0.2, purge_gap=20, batch_size=8)
    assert loader.get_key() == same.get_key()
    assert loader.get_key() != other.get_key()


def test_short_data_raises_clear_error(frame):
    with pytest.raises(ValueError, match="sequence_length"):
        BaseDataloader(frame.head(5), ["f1", "f2"], ["label"], sequence_length=10)


def test_inverse_transform_labels_uses_fitted_scaler():
    dl = BaseDataloader(pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                                      "y": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]}),
                        ["x"], ["y"], sequence_length=1, horizon=1, test_ratio=0.5)
    # 标签缩放器只用训练区间标签（20/30）拟合，不泄漏测试集
    assert_no_train_test_overlap(dl)
    np.testing.assert_allclose(dl.inverse_transform_labels(np.array([[0.0], [0.5], [1.0]])),
                               [[20.0], [25.0], [30.0]])


def test_default_purge_gap_prevents_overlap(frame):
    dl = BaseDataloader(frame, ["f1", "f2"], ["label"], sequence_length=10, horizon=1)
    assert dl.purge_gap == 10
    assert_no_train_test_overlap(dl)


def test_default_purge_gap_prevents_overlap_with_multi_step_horizon(frame):
    dl = BaseDataloader(frame, ["f1", "f2"], ["label"], sequence_length=10, horizon=5)
    assert dl.purge_gap == 14
    assert_no_train_test_overlap(dl)


def test_insufficient_purge_gap_raises(frame):
    with pytest.raises(ValueError, match="purge_gap"):
        BaseDataloader(frame, ["f1", "f2"], ["label"], sequence_length=10, horizon=5, purge_gap=10)


def test_stock_dataloader_default_no_overlap():
    ohlcv = make_ohlcv(n=400, seed=11)
    handler = StockHandler("601688", stock_data=FakeStockData(ohlcv))
    dl = StockDataloader("601688", handler=handler)
    assert dl.horizon == 5
    assert dl.purge_gap >= dl.sequence_length + dl.horizon - 1
    assert_no_train_test_overlap(dl)
