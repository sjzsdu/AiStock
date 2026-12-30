"""单股日 K 特征工程：只用 t 及之前的行情，全部为无量纲比率，便于跨价格区间复用。

数据只有日 K（开高低收量）时，可稳定提取的信息主要来自：
动量/反转、波动率、量能、均线偏离、RSI/MACD/ATR/布林、日内结构与市场相对强弱。
所有滚动窗口都向后看，不会引入未来数据；缺失值统一填 0（中性）。
"""

import numpy as np
import pandas as pd

# 至少需要 60 根日 K 才能让最长窗口（60 日波动/均线）有意义
WARMUP = 60

FEATURE_COLS = [
    # 动量 / 反转
    "ret_1", "ret_2", "ret_5", "ret_10", "ret_20",
    # 日内结构
    "amplitude", "range_pos", "gap", "intraday",
    # 量能
    "volume_ratio_5", "volume_ratio_20", "log_vol_chg",
    # 波动率
    "volatility_5", "volatility_10", "volatility_20", "volatility_60",
    # 均线偏离
    "ma_bias_5", "ma_bias_10", "ma_bias_20", "ma_bias_60",
    # 技术指标
    "rsi_6", "rsi_14", "macd", "atr_14", "bb_pctb", "bb_width", "stoch_k",
    # 收益分布形态
    "skew_20", "kurt_20", "dow",
    # 市场基准（沪深综指），不可用时为 0
    "mkt_ret_1", "mkt_ret_5", "mkt_ma_bias_20",
    "excess_ret_1", "excess_ret_5", "corr_20", "beta_20", "rel_mom_20",
]


def _as_benchmark_series(benchmark_close):
    """把基准收盘统一成以 YYYY-MM-DD 为索引的 float Series。"""
    if benchmark_close is None:
        return None
    if isinstance(benchmark_close, pd.DataFrame):
        frame = benchmark_close.copy()
        date_col = "日期" if "日期" in frame.columns else frame.columns[0]
        close_col = "收盘" if "收盘" in frame.columns else frame.columns[-1]
        series = pd.Series(
            frame[close_col].astype(float).to_numpy(),
            index=pd.to_datetime(frame[date_col]).dt.strftime("%Y-%m-%d"),
        )
    else:
        series = pd.Series(benchmark_close).astype(float)
        series.index = pd.to_datetime(series.index).strftime("%Y-%m-%d")
    return series.sort_index()


def build_features(kline, benchmark_close=None, drop_warmup=False, warmup=WARMUP):
    """返回按日期升序的特征表。

    列包含 date、close（原始收盘，用于构造标签/价格）以及 FEATURE_COLS。
    默认保留全部行以保持与原始日 K 的行号对齐；预热期特征因窗口不足会填 0。
    benchmark_close 可为 Series 或含「日期/收盘」的 DataFrame；缺失时市场特征置 0。
    drop_warmup=True 时丢弃前 warmup 行（回测等不需要行号对齐的场景）。
    """
    frame = kline.copy()
    if "日期" not in frame.columns:
        raise ValueError("kline 缺少「日期」列")
    frame["date"] = pd.to_datetime(frame["日期"]).dt.strftime("%Y-%m-%d")
    frame = frame.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    close = frame["收盘"].astype(float)
    high = frame["最高"].astype(float)
    low = frame["最低"].astype(float)
    open_ = frame["开盘"].astype(float)
    volume = frame["成交量"].astype(float)
    prev_close = close.shift(1)

    out = pd.DataFrame({"date": frame["date"], "close": close.to_numpy()})
    out["ret_1"] = close / prev_close - 1
    out["ret_2"] = close / close.shift(2) - 1
    out["ret_5"] = close / close.shift(5) - 1
    out["ret_10"] = close / close.shift(10) - 1
    out["ret_20"] = close / close.shift(20) - 1
    out["amplitude"] = (high - low) / prev_close
    intraday_range = (high - low).replace(0, np.nan)
    out["range_pos"] = (close - low) / intraday_range
    out["gap"] = open_ / prev_close - 1
    out["intraday"] = close / open_.replace(0, np.nan) - 1
    out["volume_ratio_5"] = volume / volume.rolling(5, min_periods=1).mean()
    out["volume_ratio_20"] = volume / volume.rolling(20, min_periods=1).mean()
    out["log_vol_chg"] = np.log(volume.replace(0, np.nan)).diff()

    for window in (5, 10, 20, 60):
        out[f"volatility_{window}"] = out["ret_1"].rolling(window).std()
        out[f"ma_bias_{window}"] = close / close.rolling(window).mean() - 1

    diff = close.diff()
    gain = diff.clip(lower=0)
    loss = (-diff).clip(lower=0)
    for window in (6, 14):
        avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()
        out[f"rsi_{window}"] = avg_gain / (avg_gain + avg_loss).replace(0, np.nan)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    out["macd"] = (macd - macd_signal) / close
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    out["atr_14"] = true_range.rolling(14).mean() / close

    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    out["bb_pctb"] = (close - ma20) / (2 * std20).replace(0, np.nan)
    out["bb_width"] = 4 * std20 / ma20
    low14 = low.rolling(14).min()
    high14 = high.rolling(14).max()
    out["stoch_k"] = (close - low14) / (high14 - low14).replace(0, np.nan)
    out["skew_20"] = out["ret_1"].rolling(20).skew()
    out["kurt_20"] = out["ret_1"].rolling(20).kurt()
    out["dow"] = pd.to_datetime(out["date"]).dt.day_of_week / 4

    benchmark = _as_benchmark_series(benchmark_close)
    if benchmark is not None:
        bench = benchmark.reindex(out["date"]).astype(float)
        bench_ret = bench.pct_change()
        out["mkt_ret_1"] = bench_ret.to_numpy()
        out["mkt_ret_5"] = (bench / bench.shift(5) - 1).to_numpy()
        out["mkt_ma_bias_20"] = (bench / bench.rolling(20).mean() - 1).to_numpy()
        out["excess_ret_1"] = out["ret_1"] - out["mkt_ret_1"]
        out["excess_ret_5"] = out["ret_5"] - out["mkt_ret_5"]
        out["corr_20"] = out["ret_1"].rolling(20).corr(out["mkt_ret_1"])
        out["beta_20"] = (
            out["ret_1"].rolling(20).cov(out["mkt_ret_1"])
            / out["mkt_ret_1"].rolling(20).var().replace(0, np.nan)
        )
        out["rel_mom_20"] = out["ret_20"] - (bench / bench.shift(20) - 1).to_numpy()
    else:
        for col in (
            "mkt_ret_1", "mkt_ret_5", "mkt_ma_bias_20",
            "excess_ret_1", "excess_ret_5", "corr_20", "beta_20", "rel_mom_20",
        ):
            out[col] = 0.0

    out = out.replace([np.inf, -np.inf], np.nan)
    if drop_warmup and warmup > 0:
        out = out.iloc[warmup:].reset_index(drop=True)
    out[FEATURE_COLS] = out[FEATURE_COLS].fillna(0.0).astype(np.float64)
    return out


def forward_returns(features, horizon=1):
    """按 features 的 close 构造未来 horizon 日收益率（最后 horizon 行为 NaN）。"""
    close = features["close"].astype(float).to_numpy()
    fwd = np.full(len(close), np.nan, dtype=np.float64)
    if len(close) > horizon:
        fwd[:-horizon] = close[horizon:] / close[:-horizon] - 1
    return fwd
