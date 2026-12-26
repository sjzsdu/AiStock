import torch

from ai_stocks.datas.base_dataloader import BaseDataloader
from ai_stocks.predictions.base_prediction import BasePrediction
from ai_stocks.moduls import PriceModule


class DummyPrediction(BasePrediction):
    def format_output(self, output, label):
        return output.squeeze(1), label

    def evaluate_output(self, output, label):
        err = ((output - label) ** 2).sum().item() / label.numel()
        return err, label.numel()


def make_dummy(frame, tmp_path):
    loader = BaseDataloader(frame, ["f1", "f2"], ["label"], sequence_length=5, batch_size=8)
    model = PriceModule(input_size=2, output_size=1)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    return loader, model, opt, tmp_path / "ckpt" / "model.pth"


def test_checkpoint_saved_atomically_and_loaded(frame, tmp_path):
    loader, model, opt, file = make_dummy(frame, tmp_path)
    pred = DummyPrediction(loader, model, torch.nn.MSELoss(), opt, file, epochs=1)
    pred.train()
    assert file.exists()
    assert not file.with_suffix(".pth.tmp").exists()
    loader2, model2, opt2, _ = make_dummy(frame, tmp_path)
    pred2 = DummyPrediction(loader2, model2, torch.nn.MSELoss(), opt2, file, epochs=1)
    assert pred2.trained is True


def test_corrupt_checkpoint_raises_instead_of_deleting(frame, tmp_path):
    loader, model, opt, file = make_dummy(frame, tmp_path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(b"not a checkpoint")
    import pytest
    with pytest.raises(Exception):
        DummyPrediction(loader, model, torch.nn.MSELoss(), opt, file, epochs=1)
    assert file.exists()


def test_evaluate_returns_finite_metric(frame, tmp_path):
    loader, model, opt, file = make_dummy(frame, tmp_path)
    pred = DummyPrediction(loader, model, torch.nn.MSELoss(), opt, file, epochs=1)
    assert pred.evaluate() >= 0


def test_operate_prediction_is_concrete_and_trainable(tmp_path, monkeypatch):
    import pandas as pd
    import numpy as np
    from ai_stocks.predictions import OperatePrediction

    class FakeLoader:
        feature_cols = ["f1", "f2"]
        label_cols = ["操盘"]
        def __init__(self, *args, **kwargs):
            self.data = pd.DataFrame({"f1": np.arange(60.0), "f2": 1.0, "操盘": np.zeros(60)})
        def feature_length(self):
            return 2
        def get_key(self):
            return "k"
        def get_train_loader(self):
            return BaseDataloader(self.data, ["f1", "f2"], ["操盘"], sequence_length=5,
                                  batch_size=8, test_ratio=0.2).get_train_loader()
        def get_test_loader(self):
            return BaseDataloader(self.data, ["f1", "f2"], ["操盘"], sequence_length=5,
                                  batch_size=8, test_ratio=0.2).get_test_loader()

    monkeypatch.setattr("ai_stocks.predictions.operate_prediction.OperateDataloader", FakeLoader)
    pred = OperatePrediction("601688", data_dir=tmp_path, epochs=1)
    pred.train()
    assert 0.0 <= pred.evaluate() <= 1.0
