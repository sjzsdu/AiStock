import numpy as np
import pandas as pd
import pytest

from ai_stocks.datas.base_dataloader import BaseDataloader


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
                           test_ratio=0.2, purge_gap=10, batch_size=8)
    assert loader.get_key() == same.get_key()
    assert loader.get_key() != other.get_key()


def test_short_data_raises_clear_error(frame):
    with pytest.raises(ValueError, match="sequence_length"):
        BaseDataloader(frame.head(5), ["f1", "f2"], ["label"], sequence_length=10)


def test_inverse_transform_labels_uses_fitted_scaler():
    dl = BaseDataloader(pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [10.0, 20.0, 30.0, 40.0, 50.0]}),
                        ["x"], ["y"], sequence_length=2, horizon=1)
    # 标签缩放器只用训练区间标签（30/40）拟合，不泄漏测试集
    np.testing.assert_allclose(dl.inverse_transform_labels(np.array([[0.0], [0.5], [1.0]])),
                               [[30.0], [35.0], [40.0]])
