import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ai_stocks.config import DEFAULT_DATA_DIR
from ai_stocks.moduls import KlineModule
from ai_stocks.utils import generate_short_md5
from .base_prediction import BasePrediction


class KlinePrediction(BasePrediction):
    name = "kline"

    def __init__(self, symbol, loader=None, loader_kwargs=None, model_kwargs=None,
                 opt_kwargs=None, sch_kwargs=None, **kwargs):
        data_dir = kwargs.pop("data_dir", DEFAULT_DATA_DIR)
        self.symbol = symbol
        loader_kwargs = dict(loader_kwargs or {})
        _loader_kwargs = {
            "show_volume": True,
            "figsize": (3, 3),
            "sequence_length": 60,
            "predict_length": 5,
            "categtory_nums": (5, 2, -2, -5),
        } | loader_kwargs
        if loader is None:
            from astock_loaders import StockKlineLoader
            loader = StockKlineLoader(symbol, **_loader_kwargs)

        model_kwargs = dict(model_kwargs or {})
        opt_kwargs = dict(opt_kwargs or {})
        sch_kwargs = dict(sch_kwargs or {})
        _model_kwargs = {"num_classes": len(_loader_kwargs["categtory_nums"]) + 1} | model_kwargs
        _opt_kwargs = {"lr": 0.001, "weight_decay": 1e-5} | opt_kwargs
        _sch_kwargs = {"patience": 5, "factor": 0.2} | sch_kwargs

        model = KlineModule(**_model_kwargs)
        optimizer = torch.optim.Adam(model.parameters(), **_opt_kwargs)
        scheduler = ReduceLROnPlateau(optimizer, "min", **_sch_kwargs)
        key = generate_short_md5(f"{_loader_kwargs}-{_model_kwargs}-{_opt_kwargs}-{_sch_kwargs}")
        file = f"{data_dir}/kline/kline-{symbol}-{key}.pth"
        super().__init__(loader=loader, model=model, criterion=nn.CrossEntropyLoss(),
                         optimizer=optimizer, scheduler=scheduler, file=file, **kwargs)

    def format_input(self, input, label):
        if input.ndim == 3:
            input = input.unsqueeze(1)
        return input, label

    def evaluate_output(self, output, label):
        return self.classification_accuracy(output, label)

    def get_recent_data(self):
        return np.array([self.loader.get_recent_data()])

    def show(self):
        raise NotImplementedError()
