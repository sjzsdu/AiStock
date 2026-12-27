"""跨股票共享的横截面打分模型：输出可直接横向比较的截面分位分数。"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ai_stocks.config import DEFAULT_DATA_DIR
from ai_stocks.datas.panel import PanelDataloader
from ai_stocks.moduls import PriceModule
from .base_prediction import BasePrediction, checkpoint_path


class CrossSectionPrediction(BasePrediction):
    name = "cross_section"

    def __init__(self, loader: PanelDataloader, model_kwargs=None, opt_kwargs=None,
                 sch_kwargs=None, data_dir=DEFAULT_DATA_DIR, file=None, **kwargs):
        model_kwargs = dict(model_kwargs or {})
        opt_kwargs = dict(opt_kwargs or {})
        sch_kwargs = dict(sch_kwargs or {})
        _model_kwargs = {"input_size": loader.feature_length(), "output_size": 1} | model_kwargs
        _opt_kwargs = {"lr": 0.001, "weight_decay": 1e-5} | opt_kwargs
        _sch_kwargs = {"patience": 5, "factor": 0.2} | sch_kwargs

        model = PriceModule(**_model_kwargs)
        optimizer = torch.optim.Adam(model.parameters(), **_opt_kwargs)
        scheduler = ReduceLROnPlateau(optimizer, "min", **_sch_kwargs)
        file = file or checkpoint_path("pooled", self.name, {
            "loader": loader.get_key(), "model": _model_kwargs,
            "optimizer": _opt_kwargs, "scheduler": _sch_kwargs,
        }, data_dir)
        super().__init__(loader=loader, model=model, criterion=nn.MSELoss(),
                         optimizer=optimizer, scheduler=scheduler, file=file, **kwargs)

    def format_output(self, output, label):
        return output.squeeze(1), label

    def evaluate_output(self, output, label):
        return self.regression_mse(output, label)

    def predict_scores(self):
        self.model.eval()
        scores = []
        with torch.no_grad():
            for data, _ in self.loader.get_test_loader():
                scores.extend(self.model(data.to(self.device)).squeeze(1).cpu().tolist())
        return np.asarray(scores, dtype=np.float64)

    def evaluate_rank_ic(self):
        """返回 (mean_ic, std_ic, positive_ratio)。"""
        return self.loader.cross_section_ic(self.predict_scores())

    def predict_latest(self):
        """最新交易日全股票打分，按分数降序返回。"""
        self.model.eval()
        features = torch.as_tensor(self.loader.latest_features(), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            scores = self.model(features).squeeze(1).cpu().numpy()
        return pd.DataFrame({
            "symbol": self.loader.symbols,
            "score": scores,
            "last_close": self.loader.latest_close(),
        }).sort_values("score", ascending=False).reset_index(drop=True)
