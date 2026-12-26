import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ai_stocks.config import DEFAULT_DATA_DIR
from ai_stocks.datas import PriceDataloader
from ai_stocks.moduls import PriceModule
from .base_prediction import BasePrediction, checkpoint_path


class PricePrediction(BasePrediction):
    name = "price"

    def __init__(self, symbol, loader_kwargs=None, model_kwargs=None, opt_kwargs=None,
                 sch_kwargs=None, handler=None, **kwargs):
        data_dir = kwargs.pop("data_dir", DEFAULT_DATA_DIR)
        self.symbol = symbol
        loader = PriceDataloader(symbol, handler=handler, **(loader_kwargs or {}))
        model_kwargs = dict(model_kwargs or {})
        opt_kwargs = dict(opt_kwargs or {})
        sch_kwargs = dict(sch_kwargs or {})
        _model_kwargs = {
            "input_size": loader.feature_length(),
            "output_size": loader.label_length(),
        } | model_kwargs
        _opt_kwargs = {"lr": 0.01, "weight_decay": 1e-5} | opt_kwargs
        _sch_kwargs = {"patience": 5, "factor": 0.2} | sch_kwargs

        model = PriceModule(**_model_kwargs)
        optimizer = torch.optim.Adam(model.parameters(), **_opt_kwargs)
        scheduler = ReduceLROnPlateau(optimizer, "min", **_sch_kwargs)
        file = checkpoint_path(symbol, self.name, {
            "loader": loader.get_key(), "model": _model_kwargs,
            "optimizer": _opt_kwargs, "scheduler": _sch_kwargs,
        }, data_dir)
        super().__init__(loader=loader, model=model, criterion=nn.MSELoss(),
                         optimizer=optimizer, scheduler=scheduler, file=file, **kwargs)

    def format_output(self, output, label):
        return output.squeeze(1), label

    def evaluate_output(self, output, label):
        return self.regression_mse(output, label)

    def evaluate_recent(self, **kwargs):
        self.model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for data, label in self.loader.get_recent_loader(**kwargs):
                pred, label = self._model_func(data, label)
                preds.append(pred.tolist())
                labels.append(label.tolist())
        self.create_dataframe(preds, labels)
        return self
