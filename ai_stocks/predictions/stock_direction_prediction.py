"""单股次日方向概率模型：预测「明天上涨」的概率并给出样本外准确率。"""

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ai_stocks.config import DEFAULT_DATA_DIR
from ai_stocks.datas import StockDataloader
from ai_stocks.evaluation import binary_metrics, verdict
from ai_stocks.moduls import ClassifierModule
from .base_prediction import BasePrediction, checkpoint_path


class StockDirectionPrediction(BasePrediction):
    name = "direction"

    def __init__(self, symbol, loader_kwargs=None, model_kwargs=None, opt_kwargs=None,
                 sch_kwargs=None, handler=None, file=None, **kwargs):
        data_dir = kwargs.pop("data_dir", DEFAULT_DATA_DIR)
        self.symbol = symbol
        loader = StockDataloader(symbol, handler=handler, **(loader_kwargs or {}))
        model_kwargs = dict(model_kwargs or {})
        opt_kwargs = dict(opt_kwargs or {})
        sch_kwargs = dict(sch_kwargs or {})
        _model_kwargs = {"input_size": loader.feature_length(), "output_size": 1} | model_kwargs
        _opt_kwargs = {"lr": 0.01, "weight_decay": 0.01} | opt_kwargs
        _sch_kwargs = {"patience": 5, "factor": 0.2} | sch_kwargs

        model = ClassifierModule(**_model_kwargs)
        optimizer = torch.optim.Adam(model.parameters(), **_opt_kwargs)
        scheduler = ReduceLROnPlateau(optimizer, "min", **_sch_kwargs)
        file = file or checkpoint_path(symbol, self.name, {
            "loader": loader.get_key(), "model": _model_kwargs,
            "optimizer": _opt_kwargs, "scheduler": _sch_kwargs,
        }, data_dir)
        super().__init__(loader=loader, model=model, criterion=nn.BCEWithLogitsLoss(),
                         optimizer=optimizer, scheduler=scheduler, file=file, **kwargs)

    def format_output(self, output, label):
        if label is not None:
            label = (label[:, 0] > 0).float()
        return output.squeeze(1), label

    def evaluate_output(self, output, label):
        return self.regression_mse(torch.sigmoid(output), label)

    def _probabilities(self, loader):
        self.model.eval()
        probs = []
        with torch.no_grad():
            for data, _ in loader:
                probs.extend(torch.sigmoid(self.model(data.to(self.device)).squeeze(1)).cpu().numpy().tolist())
        return np.asarray(probs, dtype=np.float64)

    def evaluate_metrics(self):
        """留出集次日方向准确率、Brier、AUC 与 verdict。"""
        _, _, _, y_test = self.loader.get_dataset()
        labels = (y_test[:, 0] > 0).astype(np.float64)
        probs = self._probabilities(self.loader.get_test_loader())
        b = binary_metrics(probs, labels)
        v = verdict(b)
        return {"symbol": self.symbol, "checkpoint": str(self.file), **b,
                "verdict": v["verdict"], "verdict_reasons": v["reasons"]}

    def predict_probability(self):
        """最新窗口的次日上涨概率。"""
        self.model.eval()
        with torch.no_grad():
            inputs, _ = next(iter(self.loader.get_recent_loader()))
            prob = float(torch.sigmoid(self.model(inputs.to(self.device)).squeeze(1)).item())
        self.up_probability = prob
        return {
            "symbol": self.symbol,
            "last_close": round(float(self.loader.last_close), 4),
            "up_probability": round(prob, 4),
            "direction": "up" if prob >= 0.5 else "down",
        }
