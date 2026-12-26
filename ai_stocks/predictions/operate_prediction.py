import torch
import torch.nn as nn

from ai_stocks.config import DEFAULT_DATA_DIR
from ai_stocks.datas import OperateDataloader
from ai_stocks.moduls import OperateModule
from .base_prediction import BasePrediction, checkpoint_path


class OperatePrediction(BasePrediction):
    name = "operate"

    def __init__(self, symbol, loader_kwargs=None, model_kwargs=None, opt_kwargs=None,
                 handler=None, **kwargs):
        data_dir = kwargs.pop("data_dir", DEFAULT_DATA_DIR)
        self.symbol = symbol
        loader = OperateDataloader(symbol, handler=handler, **(loader_kwargs or {}))
        model_kwargs = dict(model_kwargs or {})
        opt_kwargs = dict(opt_kwargs or {})
        _model_kwargs = {"input_size": loader.feature_length(), "output_size": 3} | model_kwargs
        _opt_kwargs = {"lr": 0.001} | opt_kwargs

        model = OperateModule(**_model_kwargs)
        optimizer = torch.optim.Adam(model.parameters(), **_opt_kwargs)
        file = checkpoint_path(symbol, self.name, {
            "loader": loader.get_key(), "model": _model_kwargs, "optimizer": _opt_kwargs,
        }, data_dir)
        super().__init__(loader=loader, model=model, criterion=nn.CrossEntropyLoss(),
                         optimizer=optimizer, file=file, **kwargs)

    def format_output(self, output, label):
        if label is not None:
            label = label.long()
        return output, label

    def evaluate_output(self, output, label):
        return self.classification_accuracy(output, label)
