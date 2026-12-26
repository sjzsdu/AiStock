import torch

from ai_stocks.moduls import KlineModule, LSTMModule, OperateModule, PriceModule


def test_lstm_module_forward_shape():
    model = LSTMModule(input_size=5, output_size=1)
    out = model(torch.randn(4, 30, 5))
    assert out.shape == (4, 1)


def test_price_module_forward_shape():
    model = PriceModule(input_size=11, output_size=1)
    out = model(torch.randn(4, 30, 11))
    assert out.shape == (4, 1)


def test_operate_module_forward_shape():
    model = OperateModule(input_size=21, output_size=3)
    out = model(torch.randn(4, 30, 21))
    assert out.shape == (4, 3)


def test_operate_module_returns_logits_not_probabilities():
    model = OperateModule(input_size=21, output_size=3)
    out = model(torch.randn(4, 30, 21))
    assert out.shape == (4, 3)
    assert not torch.allclose(out.sum(dim=1), torch.ones(4), atol=1e-4)


def test_kline_module_returns_logits_not_probabilities():
    model = KlineModule(num_classes=5)
    out = model(torch.randn(4, 1, 60, 60))
    assert out.shape == (4, 5)
    assert not torch.allclose(out.sum(dim=1), torch.ones(4), atol=1e-4)
