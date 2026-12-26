"""按列 min-max 归一化，统计量只从训练区间拟合。"""

import numpy as np


class MinMaxScaler:
    def __init__(self):
        self.min_ = None
        self.max_ = None
        self.scale_ = None

    def fit(self, values):
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if len(arr) == 0:
            raise ValueError("cannot fit scaler on empty data")
        self.min_ = arr.min(axis=0)
        self.max_ = arr.max(axis=0)
        span = self.max_ - self.min_
        self.scale_ = np.where(span == 0, 1.0, span)
        return self

    def transform(self, values):
        arr = np.asarray(values, dtype=np.float32)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr[:, None]
        out = (arr - self.min_) / self.scale_
        return out.ravel() if squeeze else out

    def inverse_transform(self, values):
        arr = np.asarray(values, dtype=np.float32)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr[:, None]
        out = arr * self.scale_ + self.min_
        return out.ravel() if squeeze else out

    def fit_transform(self, values):
        return self.fit(values).transform(values)
