"""训练/评估/预测统一模板：子类只需提供 forward 格式转换与评估指标。"""

from abc import ABC, abstractmethod
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ai_stocks.config import DEFAULT_DATA_DIR
from ai_stocks.datas import BaseDataloader
from ai_stocks.utils import generate_short_md5


def checkpoint_path(symbol, name, config, data_dir=DEFAULT_DATA_DIR):
    """按股票代码 + 配置哈希隔离检查点，避免跨股票/跨超参复用。"""
    key = generate_short_md5(json.dumps(config, sort_keys=True, default=str, ensure_ascii=False))
    return Path(data_dir) / symbol / f"{name}-{key}.pth"


class BasePrediction(ABC):
    def __init__(self, loader: BaseDataloader, model: nn.Module, criterion: nn.Module,
                 optimizer: torch.optim.Optimizer, file: str, epochs=10, device=None,
                 scheduler=None, **kwargs):
        self.epochs = epochs
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.loader = loader
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler or torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, "min", patience=5, factor=0.2
        )
        self.model.to(self.device)
        self.file = Path(file)
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.trained = False
        if self.file.exists():
            checkpoint = torch.load(self.file, map_location=self.device, weights_only=True)
            self.model.load_state_dict(checkpoint["state_dict"])
            self.trained = True
        for key, value in kwargs.items():
            setattr(self, key, value)

    def _save_checkpoint(self):
        tmp = self.file.with_name(self.file.name + ".tmp")
        torch.save({"state_dict": self.model.state_dict()}, tmp)
        tmp.replace(self.file)

    def train(self, show_loss=False):
        return self.do_train(self.loader.get_train_loader(), show_loss)

    def show_loss_history(self, loss_history):
        from matplotlib import pyplot as plt
        plt.figure(figsize=(10, 5))
        plt.plot(range(len(loss_history)), loss_history)
        plt.title("Training Loss Over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.show()

    def do_train(self, loader, show_loss=False):
        self.model.train()
        loss_history = []
        for epoch in range(self.epochs):
            loss_history.append(self.single_train(loader, epoch))
        self.trained = True
        self._save_checkpoint()
        if show_loss:
            self.show_loss_history(loss_history)
        return loss_history

    def single_train(self, loader, epoch):
        total_loss, count = 0.0, 0
        for data, label in loader:
            self.optimizer.zero_grad()
            output, label = self._model_func(data, label)
            loss = self.criterion(output, label)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item() * len(data)
            count += len(data)
        average_loss = total_loss / max(count, 1)
        if epoch % 10 == 0:
            self._save_checkpoint()
            print(f"Epoch [{epoch + 1}/{self.epochs}], Loss: {average_loss:.4f}, "
                  f"Learning Rate: {self.optimizer.param_groups[0]['lr']}")
        if self.scheduler is not None:
            self.scheduler.step(average_loss)
        return average_loss

    def _model_func(self, data, label):
        data, label = self.format_input(data, label)
        data = data.to(self.device)
        if label is not None:
            label = label.to(self.device)
        output = self.model(data)
        return self.format_output(output, label)

    def format_input(self, data, label):
        return data, label

    def format_output(self, output, label):
        return output, label

    @abstractmethod
    def evaluate_output(self, output, label):
        """返回 (指标分子, 权重)，由 evaluate 按权重汇总。"""

    @staticmethod
    def classification_accuracy(output, label):
        preds = output.argmax(dim=1)
        targets = label.argmax(dim=1) if label.ndim > 1 else label.long()
        return (preds == targets).sum().item() / label.shape[0], label.shape[0]

    @staticmethod
    def regression_mse(output, label):
        return ((output - label) ** 2).sum().item() / label.numel(), label.numel()

    def evaluate(self):
        self.model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for data, label in self.loader.get_test_loader():
                output, label = self._model_func(data, label)
                metric, weight = self.evaluate_output(output, label)
                total += metric * weight
                count += weight
        if count == 0:
            raise ValueError("empty test set")
        return total / count

    def train_test(self, show_loss=False):
        return self.do_train(self.loader.get_test_loader(), show_loss)

    def get_recent_data(self):
        return self.loader.get_recent_data()[None, ...]

    def predict(self):
        self.model.eval()
        with torch.no_grad():
            data = torch.as_tensor(self.get_recent_data(), dtype=torch.float32)
            data, _ = self.format_input(data, None)
            return self.model(data.to(self.device))

    def create_dataframe(self, preds, labels):
        pred_values = np.asarray([v for batch in preds for v in np.asarray(batch).ravel()], dtype=np.float32)
        label_values = np.asarray([v for batch in labels for v in np.asarray(batch).ravel()], dtype=np.float32)
        self.df = pd.DataFrame({
            "Predictions": np.asarray(self.loader.inverse_transform_labels(pred_values)).ravel(),
            "Actual Values": np.asarray(self.loader.inverse_transform_labels(label_values)).ravel(),
        })
        return self.df

    def show(self):
        from matplotlib import pyplot as plt
        row = self.df
        index_list = list(range(len(row["Predictions"])))
        plt.figure(figsize=(10, 6))
        plt.plot(index_list, row["Predictions"], label="Predictions", color="blue", marker="o")
        plt.plot(index_list, row["Actual Values"], label="Actual Values", color="red", marker="x")
        plt.title("Predictions vs Actual Values")
        plt.xlabel("Index")
        plt.ylabel("Value")
        plt.legend()
        plt.show()

    def module_file(self):
        return str(self.file)
