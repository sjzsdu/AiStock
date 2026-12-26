import numpy as np

from ai_stocks.datas.scaler import MinMaxScaler


def test_scaler_fit_transform_inverse_roundtrip():
    train = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]])
    scaler = MinMaxScaler().fit(train)
    scaled = scaler.transform(train)
    np.testing.assert_allclose(scaled, [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
    np.testing.assert_allclose(scaler.inverse_transform(scaled), train)


def test_scaler_ignores_values_outside_fit_range():
    train = np.array([[1.0], [3.0]])
    scaler = MinMaxScaler().fit(train)
    assert scaler.transform(np.array([[100.0]]))[0, 0] > 1.0


def test_scaler_handles_constant_column():
    train = np.array([[5.0, 1.0], [5.0, 3.0]])
    scaler = MinMaxScaler().fit(train)
    scaled = scaler.transform(train)
    assert np.isfinite(scaled).all()
    np.testing.assert_allclose(scaler.inverse_transform(scaled), train)


def test_scaler_zero_range_inverse_does_not_divide_by_zero():
    scaler = MinMaxScaler().fit(np.array([[7.0], [7.0]]))
    np.testing.assert_allclose(scaler.inverse_transform(np.array([[0.0], [0.0]])), [[7.0], [7.0]])
    np.testing.assert_allclose(scaler.inverse_transform(scaler.transform(np.array([[7.0], [7.0]]))), [[7.0], [7.0]])
