"""横截面概率模型：预测个股跑赢当日截面中位数的概率，输出 Brier 与准确率报告。"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ai_stocks.config import DEFAULT_DATA_DIR
from ai_stocks.datas.panel import PanelDataloader
from ai_stocks.evaluation import binary_metrics, cross_section_metrics, verdict
from ai_stocks.moduls import ClassifierModule
from .base_prediction import BasePrediction, checkpoint_path


class CrossSectionProbabilityPrediction(BasePrediction):
    name = "cross_section_prob"

    def __init__(self, loader: PanelDataloader, model_kwargs=None, opt_kwargs=None,
                 sch_kwargs=None, data_dir=DEFAULT_DATA_DIR, file=None, **kwargs):
        model_kwargs = dict(model_kwargs or {})
        opt_kwargs = dict(opt_kwargs or {})
        sch_kwargs = dict(sch_kwargs or {})
        _model_kwargs = {"input_size": loader.feature_length(), "output_size": 1} | model_kwargs
        _opt_kwargs = {"lr": 0.01, "weight_decay": 0.01} | opt_kwargs
        _sch_kwargs = {"patience": 5, "factor": 0.2} | sch_kwargs

        model = ClassifierModule(**_model_kwargs)
        optimizer = torch.optim.Adam(model.parameters(), **_opt_kwargs)
        scheduler = ReduceLROnPlateau(optimizer, "min", **_sch_kwargs)
        file = file or checkpoint_path("pooled", self.name, {
            "loader": loader.get_key(), "model": _model_kwargs,
            "optimizer": _opt_kwargs, "scheduler": _sch_kwargs,
        }, data_dir)
        super().__init__(loader=loader, model=model, criterion=nn.BCEWithLogitsLoss(),
                         optimizer=optimizer, scheduler=scheduler, file=file, **kwargs)

    def format_output(self, output, label):
        if label is not None:
            label = (label >= 0.5).float()
        return output.squeeze(1), label

    def evaluate_output(self, output, label):
        return self.regression_mse(torch.sigmoid(output), label)

    def _probabilities(self, loader):
        self.model.eval()
        probs = []
        with torch.no_grad():
            for data, _ in loader:
                logits = self.model(data.to(self.device)).squeeze(1)
                probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
        return np.asarray(probs, dtype=np.float64)

    def predict_probabilities(self):
        """留出集上每个样本「跑赢截面中位数」的概率。"""
        return self._probabilities(self.loader.get_test_loader())

    def evaluate_metrics(self):
        """返回方向准确率、Brier、Rank IC/ICIR 与 verdict。"""
        loader = self.loader
        _, X_test, _, Y_test = loader.get_dataset()
        probs = self._probabilities(loader.get_test_loader())
        labels = (Y_test >= 0.5).astype(np.float64)
        # 与 get_test_loader 顺序一致：_build_sequences 按日期展开，每日期 n_symbols 个样本
        meta_date = loader.test_meta_date
        meta_sym = loader.test_meta_sym
        excess = np.array([
            loader.excess_fwd_array[d, s] for d, s in zip(meta_date, meta_sym)
        ], dtype=np.float64)
        b = binary_metrics(probs, labels)
        c = cross_section_metrics(probs, excess, meta_date, meta_sym)
        v = verdict(b, c)
        return {"checkpoint": str(self.file), **b, **c, **v}

    def predict_latest(self):
        """最新交易日全股票上涨/跑赢概率，降序返回。"""
        self.model.eval()
        features = torch.as_tensor(self.loader.latest_features(), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            probs = torch.sigmoid(self.model(features).squeeze(1)).cpu().numpy()
        return pd.DataFrame({
            "symbol": self.loader.symbols,
            "probability": probs,
            "last_close": self.loader.latest_close(),
        }).sort_values("probability", ascending=False).reset_index(drop=True)
