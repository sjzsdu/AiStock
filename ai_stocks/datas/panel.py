"""横截面面板数据层：多股票按日期对齐、无量纲相对特征、全局时间切分。

特征只使用 t 及之前的数据；标签为 t 时刻之后 horizon 日的超额收益在全市场的截面分位。
所有归一化统计量只用测试起点之前的特征拟合，不同股票共享同一套尺度。
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from ai_stocks.datas.stock_dataset import StockDataset
from ai_stocks.utils import compute_split_plan, generate_short_md5

FEATURE_COLS = [
    "ret_1", "amplitude", "volume_ratio", "volatility_20",
    "ma_bias_5", "ma_bias_20", "cs_rank_ret_1", "market_ret_1", "excess_ret_1",
]
REQUIRED_COLS = ["日期", "收盘", "最高", "最低", "成交量"]


class StandardScaler:
    """仅从训练段拟合的标准化，零方差列安全退化为 1。"""

    def fit(self, values):
        arr = np.asarray(values, dtype=np.float64)
        self.mean_ = arr.mean(axis=0)
        std = arr.std(axis=0)
        self.scale_ = np.where(std == 0, 1.0, std)
        return self

    def transform(self, values):
        return ((np.asarray(values, dtype=np.float32) - self.mean_) / self.scale_).astype(np.float32)


def _normalize_frame(df, required=REQUIRED_COLS):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns in kline frame: {missing}")
    out = df.copy()
    out["日期"] = pd.to_datetime(out["日期"]).dt.strftime("%Y-%m-%d")
    return out.drop_duplicates("日期").sort_values("日期").reset_index(drop=True)


def _single_symbol_frame(kline, bench_close):
    close = kline["收盘"].astype(float)
    prev_close = close.shift(1)
    ret_1 = close / prev_close - 1
    bench_ret = bench_close.pct_change() if bench_close is not None else pd.Series(0.0, index=kline.index)
    volume = kline["成交量"].astype(float)
    return pd.DataFrame({
        "ret_1": ret_1,
        "amplitude": (kline["最高"].astype(float) - kline["最低"].astype(float)) / prev_close,
        "volume_ratio": volume / volume.rolling(20, min_periods=1).mean(),
        "volatility_20": ret_1.rolling(20, min_periods=2).std(),
        "ma_bias_5": close / close.rolling(5, min_periods=1).mean() - 1,
        "ma_bias_20": close / close.rolling(20, min_periods=1).mean() - 1,
        "market_ret_1": bench_ret,
        "excess_ret_1": ret_1 - bench_ret,
        "close": close,
    }).fillna(0.0)


def relative_features(kline, bench_close=None):
    """单只股票的无量纲相对特征（不含绝对价格列）。"""
    return _single_symbol_frame(kline, bench_close).drop(columns=["close"])


def build_panel(symbols, data_provider, benchmark_provider=None, horizon=5):
    """按日期取交集构造面板；data_provider(symbol) 返回日 K，benchmark_provider() 返回基准日 K。"""
    symbols = list(dict.fromkeys(symbols))
    if len(symbols) < 2:
        raise ValueError("cross-sectional model requires at least 2 symbols")
    frames = {symbol: _normalize_frame(data_provider(symbol)).set_index("日期") for symbol in symbols}
    common_dates = sorted(set.intersection(*(set(df.index) for df in frames.values())))
    if benchmark_provider is not None:
        bench = _normalize_frame(benchmark_provider(), required=("日期", "收盘")).set_index("日期")
        common_dates = sorted(set(common_dates) & set(bench.index))
        bench_close = bench.loc[common_dates, "收盘"].astype(float)
    else:
        bench_close = pd.Series(1.0, index=common_dates)

    rows = []
    for symbol in symbols:
        kline = frames[symbol].loc[common_dates]
        feat = _single_symbol_frame(kline, bench_close)
        bench_fwd = bench_close.shift(-horizon) / bench_close - 1
        feat["excess_fwd"] = kline["收盘"].astype(float).shift(-horizon) / kline["收盘"].astype(float) - 1 - bench_fwd
        feat["date"] = common_dates
        feat["symbol"] = symbol
        rows.append(feat.reset_index(drop=True))

    panel = pd.concat(rows, ignore_index=True)

    def _cs_percentile(col):
        group = panel.groupby("date")[col]
        rank = group.rank(method="average")
        count = group.transform("count").clip(lower=2)
        return (rank - 1) / (count - 1)

    panel["cs_rank_ret_1"] = _cs_percentile("ret_1").fillna(0.5)
    panel["label"] = _cs_percentile("excess_fwd")
    return panel[["date", "symbol", *FEATURE_COLS, "label", "excess_fwd", "close"]]


class PanelDataloader:
    """把面板转成 (样本, 序列长度, 特征数) 张量，按全局日期顺序切分训练/测试。"""

    def __init__(self, panel, sequence_length=20, horizon=5, batch_size=64,
                 test_ratio=0.2, purge_gap=None, feature_cols=None):
        self.feature_cols = list(feature_cols or FEATURE_COLS)
        self.sequence_length = sequence_length
        self.horizon = horizon
        self.batch_size = batch_size
        self.test_ratio = test_ratio
        self.dates = np.sort(panel["date"].unique())
        self.symbols = np.sort(panel["symbol"].unique())
        self.split_plan = compute_split_plan(
            len(self.dates), sequence_length, horizon, test_ratio, purge_gap
        )
        self.purge_gap = self.split_plan["purge_gap"]
        self.n_seq = len(self.dates) - sequence_length - horizon + 1
        self.cached_dataset = None

        n_dates, n_symbols, n_features = len(self.dates), len(self.symbols), len(self.feature_cols)
        date_idx = {d: i for i, d in enumerate(self.dates)}
        sym_idx = {s: i for i, s in enumerate(self.symbols)}
        rows = panel["date"].map(date_idx).to_numpy()
        cols = panel["symbol"].map(sym_idx).to_numpy()
        self.feature_array = np.zeros((n_dates, n_symbols, n_features), dtype=np.float32)
        self.label_array = np.zeros((n_dates, n_symbols), dtype=np.float32)
        self.excess_fwd_array = np.full((n_dates, n_symbols), np.nan, dtype=np.float32)
        self.close_array = np.zeros((n_dates, n_symbols), dtype=np.float32)
        self.feature_array[rows, cols] = panel[self.feature_cols].to_numpy(dtype=np.float32)
        self.label_array[rows, cols] = np.nan_to_num(panel["label"].to_numpy(dtype=np.float32))
        self.excess_fwd_array[rows, cols] = panel["excess_fwd"].to_numpy(dtype=np.float32)
        self.close_array[rows, cols] = panel["close"].to_numpy(dtype=np.float32)

        # 标准化只用测试起点之前（split）的特征，避免测试集统计量泄漏
        self.scaler = StandardScaler().fit(self.feature_array[: self.split_plan["split"]].reshape(-1, n_features))
        self.feature_array = self.scaler.transform(self.feature_array.reshape(-1, n_features)).reshape(
            n_dates, n_symbols, n_features
        )

    def _build_sequences(self):
        n_symbols = len(self.symbols)
        X = np.stack([
            self.feature_array[i : i + self.sequence_length].transpose(1, 0, 2)
            for i in range(self.n_seq)
        ]).reshape(-1, self.sequence_length, len(self.feature_cols))
        label_dates = np.arange(self.n_seq) + self.sequence_length - 1
        Y = np.stack([self.label_array[d] for d in label_dates]).ravel()
        meta_date = np.repeat(label_dates, n_symbols)
        meta_sym = np.tile(np.arange(n_symbols), self.n_seq)
        return X, Y, meta_date, meta_sym

    def get_dataset(self):
        if self.cached_dataset is None:
            X, Y, meta_date, meta_sym = self._build_sequences()
            train_end = self.split_plan["train_end"]
            split = self.split_plan["split"]
            n_symbols = len(self.symbols)
            self.cached_dataset = (
                X[: train_end * n_symbols], X[split * n_symbols :],
                Y[: train_end * n_symbols], Y[split * n_symbols :],
            )
            self.test_meta_date = meta_date[split * n_symbols :]
            self.test_meta_sym = meta_sym[split * n_symbols :]
        return self.cached_dataset

    def get_train_loader(self):
        X_train, _, Y_train, _ = self.get_dataset()
        return DataLoader(StockDataset(X_train, Y_train), batch_size=self.batch_size, shuffle=False)

    def get_test_loader(self):
        _, X_test, _, Y_test = self.get_dataset()
        return DataLoader(StockDataset(X_test, Y_test), batch_size=self.batch_size, shuffle=False)

    def latest_features(self):
        """最新 sequence_length 个日期的全股票特征，形状 (S, seq, F)。"""
        return self.feature_array[-self.sequence_length:].transpose(1, 0, 2)

    def latest_date(self):
        return str(self.dates[-1])

    def latest_close(self):
        return self.close_array[-1]

    def cross_section_ic(self, scores, split="test"):
        """按日期计算预测分与未来超额收益的 Spearman 截面 IC，返回 (均值, 标准差, 正 IC 占比)。"""
        scores = np.asarray(scores, dtype=np.float64).ravel()
        if split == "test":
            self.get_dataset()
            meta_date, meta_sym = self.test_meta_date, self.test_meta_sym
        else:
            train_end = self.split_plan["train_end"]
            n_symbols = len(self.symbols)
            meta_date = np.repeat(np.arange(self.sequence_length - 1, train_end + self.sequence_length - 1), n_symbols)
            meta_sym = np.tile(np.arange(n_symbols), train_end)
        if len(scores) != len(meta_date):
            raise ValueError("scores length does not match sample metadata")
        ics = []
        for date_idx in np.unique(meta_date):
            mask = meta_date == date_idx
            actual = self.excess_fwd_array[date_idx, meta_sym[mask]]
            valid = np.isfinite(actual)
            if valid.sum() < 3:
                continue
            corr = spearmanr(scores[mask][valid], actual[valid]).statistic
            if np.isfinite(corr):
                ics.append(corr)
        if not ics:
            raise ValueError("no valid cross-section dates for IC")
        return float(np.mean(ics)), float(np.std(ics)), float(np.mean(np.asarray(ics) > 0))

    def feature_length(self):
        return len(self.feature_cols)

    def get_key(self):
        spec = {
            "feature_cols": self.feature_cols,
            "sequence_length": self.sequence_length,
            "horizon": self.horizon,
            "test_ratio": self.test_ratio,
            "purge_gap": self.purge_gap,
            "symbols": list(self.symbols),
            "dates": [str(self.dates[0]), str(self.dates[-1]), len(self.dates)],
        }
        return generate_short_md5(json.dumps(spec, sort_keys=True, ensure_ascii=False))
