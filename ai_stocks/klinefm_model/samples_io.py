"""日线 bars CSV/Parquet 读取与 dtype 规范化（对齐 klinefm_data.BARS_SCHEMA）。

只做 I/O 与类型归一，不修补数据语义：缺失列、缺失值或重复键都保持原样，
交给数据层 ``leakage_audit`` / ``generate_samples`` 显式失败，避免静默造数。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "trade_date", "symbol", "delisted_date",
    "open", "high", "low", "close", "volume", "amount",
    "adj_factor", "is_suspended", "limit_up", "limit_down",
    "industry_code", "bench_close",
)
FLOAT_COLUMNS: tuple[str, ...] = (
    "open", "high", "low", "close", "volume", "amount", "adj_factor", "bench_close",
)
BOOL_COLUMNS: tuple[str, ...] = ("is_suspended", "limit_up", "limit_down")
DATETIME_COLUMNS: tuple[str, ...] = ("trade_date", "delisted_date")
STRING_COLUMNS: tuple[str, ...] = ("symbol", "industry_code")

_TRUE_TEXTS = {"true", "1", "1.0", "yes", "y", "t"}
_FALSE_TEXTS = {"false", "0", "0.0", "no", "n", "f"}


def _coerce_bool(series: pd.Series, name: str) -> pd.Series:
    if series.isna().any():
        raise ValueError(f"布尔列 {name} 存在缺失值，禁止静默填充")
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        values = series.astype("Float64")
        invalid = sorted({str(v) for v in values[~values.isin([0, 1])].unique()})
        if invalid:
            raise ValueError(f"布尔列 {name} 只允许 0/1，存在非法数值：{invalid[:5]}")
        return values.astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    unknown = sorted(set(normalized.unique()) - _TRUE_TEXTS - _FALSE_TEXTS)
    if unknown:
        raise ValueError(f"布尔列 {name} 存在无法识别的取值：{unknown[:5]}")
    return normalized.isin(_TRUE_TEXTS).astype(bool)


def normalize_bars_frame(df: pd.DataFrame) -> pd.DataFrame:
    """规范列类型与行顺序，不改动取值与行数。"""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"bars 缺少必需列：{missing}")
    frame = df.copy()
    for col in DATETIME_COLUMNS:
        frame[col] = pd.to_datetime(frame[col], errors="raise").astype("datetime64[ns]")
    for col in FLOAT_COLUMNS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
    for col in BOOL_COLUMNS:
        frame[col] = _coerce_bool(frame[col], col)
    for col in STRING_COLUMNS:
        frame[col] = frame[col].astype("string").fillna("").astype(str).str.strip()
    extra = [c for c in frame.columns if c not in REQUIRED_COLUMNS]
    ordered = list(REQUIRED_COLUMNS) + extra
    frame = frame[ordered]
    return frame.sort_values(["symbol", "trade_date"], kind="mergesort").reset_index(drop=True)


def load_bars_frame(
    path: str | Path,
    *,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """读取日线 bars（CSV/Parquet）并规范化；可选闭区间日期过滤 [start, end]。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"bars 文件不存在：{path}")
    if path.suffix.lower() in (".parquet", ".pq"):
        raw: Any = pd.read_parquet(path)
    else:
        raw = pd.read_csv(path)
    frame = normalize_bars_frame(raw)
    if start is not None:
        frame = frame[frame["trade_date"] >= pd.Timestamp(start)]
    if end is not None:
        frame = frame[frame["trade_date"] <= pd.Timestamp(end)]
    return frame.reset_index(drop=True)
