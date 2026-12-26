"""序列构造与按时间切分的数据加载器基类。

契约：X[i] 覆盖 [i, i+sequence_length)，Y[i] 为 i+sequence_length+horizon-1 处的标签；
训练集与测试集按时间顺序切分，中间丢弃 purge_gap 个样本避免窗口重叠。
"""

import json

import numpy as np
from torch.utils.data import DataLoader

from ai_stocks.utils import generate_short_md5
from .scaler import MinMaxScaler
from .stock_dataset import StockDataset


class BaseDataloader:
    def __init__(self, data, feature_cols, label_cols, sequence_length=30, horizon=1,
                 batch_size=32, test_ratio=0.1, purge_gap=0, num_workers=0, scale_labels=True):
        if not feature_cols or not label_cols:
            raise ValueError("feature_cols and label_cols are required")
        if len(data) < sequence_length + horizon:
            raise ValueError(
                f"data too short: {len(data)} rows for sequence_length={sequence_length}, horizon={horizon}"
            )
        self.data = data.reset_index(drop=True)
        self.feature_cols = list(feature_cols)
        self.label_cols = list(label_cols)
        self.sequence_length = sequence_length
        self.horizon = horizon
        self.batch_size = batch_size
        self.test_ratio = test_ratio
        self.purge_gap = purge_gap
        self.num_workers = num_workers
        self.cached_dataset = None
        self.label_scaler = (
            MinMaxScaler().fit(self.data[self.label_cols].iloc[self._train_label_indices()].values)
            if scale_labels else None
        )

    def _train_label_indices(self):
        n_seq = max(1, len(self.data) - self.sequence_length - self.horizon + 1)
        n_test = min(max(1, int(n_seq * self.test_ratio)), n_seq - 1)
        split = n_seq - n_test
        end = max(1, split - self.purge_gap)
        start = self.sequence_length + self.horizon - 1
        return np.arange(start, min(start + end, len(self.data)))

    def _create_sequences(self, data):
        n = len(data) - self.sequence_length - self.horizon + 1
        if n <= 0:
            raise ValueError(
                f"data too short: {len(data)} rows for sequence_length={self.sequence_length}, horizon={self.horizon}"
            )
        features = data[self.feature_cols].to_numpy(dtype=np.float32)
        labels = data[self.label_cols].to_numpy(dtype=np.float32)
        X = np.stack([features[i : i + self.sequence_length] for i in range(n)])
        label_positions = np.arange(n) + self.sequence_length + self.horizon - 1
        Y = labels[label_positions]
        return X, Y.ravel() if len(self.label_cols) == 1 else Y

    def create_sequences(self, is_predict=False):
        if is_predict:
            if len(self.data) < self.sequence_length:
                raise ValueError("data shorter than sequence_length")
            features = self.data[self.feature_cols].iloc[-self.sequence_length:].to_numpy(dtype=np.float32)
            dummy_labels = np.zeros((1, len(self.label_cols)), dtype=np.float32)
            return features[None, ...], dummy_labels
        if not hasattr(self, "cached_X"):
            self.cached_X, self.cached_Y = self._create_sequences(self.data)
        return self.cached_X, self.cached_Y

    def get_dataset(self):
        if self.cached_dataset is None:
            X, Y = self.create_sequences()
            n = len(X)
            n_test = min(max(1, int(n * self.test_ratio)), n - 1)
            split = n - n_test
            train_end = split - self.purge_gap
            if train_end <= 0:
                raise ValueError("not enough samples for train/test split with purge_gap")
            self.cached_dataset = (X[:train_end], X[split:], Y[:train_end], Y[split:])
        return self.cached_dataset

    def get_train_loader(self):
        X_train, _, Y_train, _ = self.get_dataset()
        return DataLoader(StockDataset(X_train, Y_train), batch_size=self.batch_size,
                          shuffle=False, num_workers=self.num_workers)

    def get_test_loader(self):
        _, X_test, _, Y_test = self.get_dataset()
        return DataLoader(StockDataset(X_test, Y_test), batch_size=self.batch_size,
                          shuffle=False, num_workers=self.num_workers)

    def get_recent_loader(self):
        X, Y = self.create_sequences(is_predict=True)
        return DataLoader(StockDataset(X, Y), batch_size=1, shuffle=False)

    def get_recent_data(self):
        return self.data[self.feature_cols].iloc[-self.sequence_length:].to_numpy(dtype=np.float32)

    def inverse_transform_labels(self, values):
        if self.label_scaler is None:
            return values
        return self.label_scaler.inverse_transform(values)

    def feature_length(self):
        return len(self.feature_cols)

    def label_length(self):
        return len(self.label_cols)

    def get_key(self):
        spec = {
            "feature_cols": self.feature_cols,
            "label_cols": self.label_cols,
            "sequence_length": self.sequence_length,
            "horizon": self.horizon,
            "test_ratio": self.test_ratio,
            "purge_gap": self.purge_gap,
        }
        return generate_short_md5(json.dumps(spec, sort_keys=True, ensure_ascii=False))
