import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ai_stocks.config import DEFAULT_DATA_DIR
from ai_stocks.datas import StockDataloader
from ai_stocks.moduls import PriceModule
from .base_prediction import BasePrediction, checkpoint_path


class StockPrediction(BasePrediction):
    name = "stock"

    def __init__(self, symbol, loader_kwargs=None, model_kwargs=None, opt_kwargs=None,
                 sch_kwargs=None, handler=None, file=None, **kwargs):
        data_dir = kwargs.pop("data_dir", DEFAULT_DATA_DIR)
        self.symbol = symbol
        loader = StockDataloader(symbol, handler=handler, **(loader_kwargs or {}))
        model_kwargs = dict(model_kwargs or {})
        opt_kwargs = dict(opt_kwargs or {})
        sch_kwargs = dict(sch_kwargs or {})
        _model_kwargs = {
            "input_size": loader.feature_length(),
            "output_size": loader.horizon,
        } | model_kwargs
        _opt_kwargs = {"lr": 0.01, "weight_decay": 1e-5} | opt_kwargs
        _sch_kwargs = {"patience": 5, "factor": 0.2} | sch_kwargs

        model = PriceModule(**_model_kwargs)
        optimizer = torch.optim.Adam(model.parameters(), **_opt_kwargs)
        scheduler = ReduceLROnPlateau(optimizer, "min", **_sch_kwargs)
        file = file or checkpoint_path(symbol, self.name, {
            "loader": loader.get_key(), "model": _model_kwargs,
            "optimizer": _opt_kwargs, "scheduler": _sch_kwargs,
        }, data_dir)
        super().__init__(loader=loader, model=model, criterion=nn.MSELoss(),
                         optimizer=optimizer, scheduler=scheduler, file=file, **kwargs)

    def format_output(self, output, label):
        if label is not None and label.ndim == 3:
            label = label.squeeze(-1)
        return output, label

    def evaluate_output(self, output, label):
        return self.regression_mse(output, label)

    def predict(self):
        self.model.eval()
        with torch.no_grad():
            inputs, _ = next(iter(self.loader.get_recent_loader()))
            output = self.model(inputs.to(self.device))
            self.vals = np.asarray(
                self.loader.inverse_transform_labels(inputs[0, :, 1].cpu().numpy().reshape(-1, 1))
            ).ravel()
            self.predicts = np.asarray(
                self.loader.inverse_transform_labels(output[0].cpu().numpy().reshape(-1, 1))
            ).ravel()
        return self

    def grow_percent(self):
        return round(float((self.predicts[0] - self.vals[-1]) * 100 / self.vals[-1]), 2)

    def show(self):
        from matplotlib import pyplot as plt
        vals_index_list = list(range(len(self.vals)))
        predicts_index_list = list(range(len(self.vals), len(self.vals) + len(self.predicts)))
        plt.figure(figsize=(10, 6))
        plt.plot(vals_index_list, self.vals, label="Actual Values", color="green", marker="x")
        plt.plot(predicts_index_list, self.predicts, label="Predictions", color="red", marker="o")
        plt.title("Predictions vs Actual Values " + self.loader.symbol)
        plt.xlabel("Index")
        plt.ylabel("Value")
        plt.legend()
        plt.show()
