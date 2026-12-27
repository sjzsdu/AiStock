"""KLineFM daily_bars 数据源适配器：本地 TongStock SQLite / 回补缓存 / 外部抽样核对。

输出严格对齐 ``klinefm_data.BARS_SCHEMA``（含 delisted_date），并通过
``klinefm_data.leakage_audit``。SQLite 以只读方式打开，绝不原地改写。

口径说明（已用 Sina / Tencent 原始行情抽样核对）：
- TongStock ``kline`` 的 volume 单位是「手」、amount 单位是「百元」，
  本适配器转换为 schema 要求的「股」与「元」（均 ×100）。
- ``adj_factor`` 为 PIT 复权因子：只使用 trade_date 当日及之前已公告的除权除息事件。
  本地 SQLite 的 adjustment_factor / xdxr_event 目前为空时，落为 1.0（无复权恒等因子），
  并在 source_report 中明确标注缺口，绝不伪造复权价格。
- ``industry_code`` 只从 PIT 行业表读取；stockinfo.industry 是静态快照，禁止当作 PIT 使用。
- 停牌/涨跌停：默认用当日 bar 与同股上一根 bar 因果推导涨跌停；
  停牌只能由 PIT 状态表提供，未观测的交易日不凭空补 bar。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ai_stocks.klinefm import BARS_SCHEMA, DataConfig, leakage_audit

DAILY_BARS_COLUMNS: Tuple[str, ...] = tuple(BARS_SCHEMA.keys())

DEFAULT_SQLITE_PATH = Path.home() / ".tongstock" / "cache" / "tongstock.db"
DEFAULT_AUX_DIR = Path("klinefm_cache")

_OHLCV = ("open", "high", "low", "close", "volume", "amount")
_NUMERIC = _OHLCV + ("adj_factor", "bench_close")

# 辅助文件：文件名 -> (日期列候选, 值列候选)
_AUX_FILES = {
    "bench_close.csv": (("trade_date", "date"), ("bench_close", "close")),
    "delisted.csv": (("delisted_date", "delist_date", "date"), ("symbol", "code")),
    "adj_factor.csv": (("trade_date", "date"), ("adj_factor", "factor")),
    "industry_pit.csv": (("trade_date", "date"), ("industry_code", "industry")),
    "security_status.csv": (("trade_date", "date"), ("is_suspended", "status")),
}


def _normalize_symbol(code: str, exchange: str = "") -> str:
    """6 位代码 -> XXXXXX.SZ/SH/BJ；已是带后缀代码则原样返回。"""
    s = str(code).strip()
    if "." in s:
        base, suffix = s.split(".", 1)
        return f"{base.zfill(6)}.{suffix.upper()}"
    base = s.zfill(6)
    ex = exchange.strip().upper()
    if ex in ("SZ", "SH", "BJ"):
        return f"{base}.{ex}"
    if base[0] in ("6", "9"):
        return f"{base}.SH"
    if base[0] in ("4", "8"):
        return f"{base}.BJ"
    return f"{base}.SZ"


def _parse_date(value: Union[str, pd.Timestamp, None]) -> Optional[pd.Timestamp]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return pd.Timestamp(value)


def _resolve_source(source: Union[str, Path, pd.DataFrame]) -> Union[Path, pd.DataFrame, str]:
    if isinstance(source, pd.DataFrame):
        return source
    text = str(source)
    if text in ("tongstock_sqlite", "sqlite", "tongstock"):
        return DEFAULT_SQLITE_PATH
    if text in ("cache", "parquet", "csv"):
        return text
    path = Path(text).expanduser()
    if path.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
        return path
    if text in ("akshare", "tdx"):
        return text
    return path


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    """只读打开 SQLite；immutable=1 避免 WAL/shm 写入，失败时退回 query_only。"""
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite 数据源不存在: {db_path}")
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True, timeout=10)
    except sqlite3.OperationalError:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
        con.execute("PRAGMA query_only=ON")
    return con


def _load_aux(aux_dir: Optional[Path], filename: str) -> Optional[pd.DataFrame]:
    if aux_dir is None:
        return None
    path = Path(aux_dir).expanduser() / filename
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    date_cols, _ = _AUX_FILES[filename]
    for col in date_cols:
        if col in df.columns:
            df["trade_date"] = pd.to_datetime(df[col].astype(str), format="mixed").astype("datetime64[ns]")
            break
    if "trade_date" not in df.columns:
        raise ValueError(f"{path} 缺少日期列（允许: {date_cols}）")
    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].map(lambda c: _normalize_symbol(str(c)))
    elif "code" in df.columns:
        df["symbol"] = df["code"].map(lambda c: _normalize_symbol(str(c)))
    return df


def _symbol_list(symbols: Optional[Iterable[str]]) -> Optional[list[str]]:
    if symbols is None:
        return None
    return [_normalize_symbol(s) for s in symbols]


def _read_sqlite_bars(
    con: sqlite3.Connection,
    start: Optional[pd.Timestamp],
    end: Optional[pd.Timestamp],
    symbols: Optional[Sequence[str]],
) -> pd.DataFrame:
    if symbols and len(symbols) > 800:
        return pd.concat(
            [
                _read_sqlite_bars(con, start, end, symbols[i:i + 800])
                for i in range(0, len(symbols), 800)
            ],
            ignore_index=True,
        )
    start_s = start.strftime("%Y%m%d") if start is not None else "00000000"
    end_s = end.strftime("%Y%m%d") if end is not None else "99999999"
    clauses = ["ktype = 9", "date >= ?", "date <= ?"]
    params: list[Any] = [start_s, end_s]
    if symbols:
        codes = sorted({s.split(".")[0] for s in symbols})
        clauses.append(f"code IN ({','.join('?' * len(codes))})")
        params.extend(codes)
    sql = (
        "SELECT code, date, open, high, low, close, volume, amount "
        f"FROM kline WHERE {' AND '.join(clauses)}"
    )
    df = pd.read_sql_query(sql, con, params=params)
    if df.empty:
        return df
    stockinfo = pd.read_sql_query("SELECT code, exchange, delist_date FROM stockinfo", con)
    ex_map = dict(zip(stockinfo["code"], stockinfo["exchange"]))
    df["symbol"] = [
        _normalize_symbol(code, ex_map.get(code, "")) for code in df["code"]
    ]
    df["trade_date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d").astype("datetime64[ns]")
    # TongStock: volume=手, amount=百元 -> schema: 股, 元
    for col in _OHLCV:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["volume"] *= 100.0
    df["amount"] *= 100.0
    if symbols:
        allowed = set(symbols)
        df = df[df["symbol"].isin(allowed)]
    return df.drop(columns=["code", "date"])


def _read_sqlite_pit_factors(con: sqlite3.Connection) -> Optional[pd.DataFrame]:
    """优先使用 adjustment_factor 表的 PIT 累计后复权因子。"""
    try:
        cnt = con.execute("SELECT count(*) FROM adjustment_factor").fetchone()[0]
    except sqlite3.OperationalError:
        return None
    if not cnt:
        return None
    df = pd.read_sql_query(
        "SELECT code, date, cum_backward FROM adjustment_factor", con
    )
    if df.empty:
        return None
    df["symbol"] = df["code"].map(lambda c: _normalize_symbol(str(c)))
    df["trade_date"] = pd.to_datetime(df["date"].astype(str), format="mixed")
    df["adj_factor"] = pd.to_numeric(df["cum_backward"], errors="coerce")
    return df[["symbol", "trade_date", "adj_factor"]]


def _read_sqlite_trade_status(con: sqlite3.Connection) -> Optional[pd.DataFrame]:
    """若 security_status_history 有数据，按生效区间展开为 PIT 停牌/ST 状态。"""
    try:
        cnt = con.execute("SELECT count(*) FROM security_status_history").fetchone()[0]
    except sqlite3.OperationalError:
        return None
    if not cnt:
        return None
    rows = pd.read_sql_query(
        "SELECT code, effective_from, effective_to, status FROM security_status_history", con
    )
    # 展开区间到逐日会在长历史下过大；仅在明确调用时使用，默认仍以 aux 状态表为准
    return rows


def _derive_limit_flags(df: pd.DataFrame, st_symbols: Optional[set[str]] = None) -> pd.DataFrame:
    """因果推导涨跌停：仅使用同一标的上一根已观测 bar 的收盘价。"""
    df = df.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    prev_close = df.groupby("symbol", sort=False)["close"].shift(1)
    prev_date = df.groupby("symbol", sort=False)["trade_date"].shift(1)
    # 跨 >10 个自然日的缺口不推断涨跌停（可能停牌复牌或数据缺失）
    valid_prev = (prev_date.notna()) & ((df["trade_date"] - prev_date).dt.days <= 10)
    prefix = df["symbol"].str.slice(0, 6)
    suffix = df["symbol"].str.slice(7)
    ratio = np.full(len(df), 0.10, dtype="float64")
    ratio[(prefix.str.startswith(("688", "689")) & (suffix == "SH"))
          | (prefix.str.startswith(("300", "301")) & (suffix == "SZ"))] = 0.20
    ratio[(suffix == "BJ") | prefix.str.startswith(("4", "8"))] = 0.30
    if st_symbols:
        st_mask = df["symbol"].isin(st_symbols)
        ratio[st_mask & (ratio <= 0.10)] = 0.05
    raw_up = np.round(prev_close.to_numpy() * (1.0 + ratio), 2)
    raw_dn = np.round(prev_close.to_numpy() * (1.0 - ratio), 2)
    close = df["close"].to_numpy()
    tol = 0.005
    df["limit_up"] = valid_prev.to_numpy() & (np.abs(close - raw_up) <= tol)
    df["limit_down"] = valid_prev.to_numpy() & (np.abs(close - raw_dn) <= tol)
    return df


def _asof_join(
    bars: pd.DataFrame, aux: Optional[pd.DataFrame], value_col: str, *, by_symbol: bool
) -> Tuple[pd.Series, float]:
    """按 trade_date（及可选 symbol）做 as-of 左连接，只取 <= 当日的最新记录。"""
    if aux is None or aux.empty or value_col not in aux.columns:
        return pd.Series(np.nan, index=bars.index, dtype="float64"), 0.0
    keys = ["symbol", "trade_date"] if by_symbol else ["trade_date"]
    right = aux[keys + [value_col]].dropna(subset=[value_col]).copy()
    right = right.sort_values("trade_date")
    if by_symbol:
        left = bars[keys].sort_values("trade_date")
        aligned = pd.merge_asof(
            left, right, on="trade_date", by="symbol", direction="backward"
        ).set_index(left.index)
        values = aligned[value_col].reindex(bars.index)
    else:
        left = bars[["trade_date"]].sort_values("trade_date")
        aligned = pd.merge_asof(
            left, right, on="trade_date", direction="backward"
        ).set_index(left.index)
        values = aligned[value_col].reindex(bars.index)
    covered = float(values.notna().mean()) if len(values) else 0.0
    return values, covered


def _finalize(df: pd.DataFrame, provenance: Dict[str, Any]) -> pd.DataFrame:
    for col in _NUMERIC:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in ("is_suspended", "limit_up", "limit_down"):
        if col not in df.columns:
            df[col] = False
        df[col] = df[col].fillna(False).astype(bool)
    for col in ("symbol", "industry_code"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    if "delisted_date" not in df.columns:
        df["delisted_date"] = pd.NaT
    df["delisted_date"] = pd.to_datetime(df["delisted_date"], errors="coerce").astype("datetime64[ns]")
    df["trade_date"] = pd.to_datetime(df["trade_date"]).astype("datetime64[ns]")
    out = df[list(DAILY_BARS_COLUMNS)].sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    out.attrs["provenance"] = provenance
    out.attrs["source_report"] = coverage_report(out, source=provenance.get("source", "unknown"))
    return out


def coverage_report(
    bars: pd.DataFrame,
    *,
    source: str = "unknown",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """数据覆盖与来源报告：行数、代码数、日期区间、字段覆盖与缺口。"""
    missing_columns = [c for c in DAILY_BARS_COLUMNS if c not in bars.columns]
    non_null = {
        c: (float(bars[c].notna().mean()) if len(bars) else 0.0)
        for c in DAILY_BARS_COLUMNS
        if c in bars.columns
    }
    non_default = {}
    for c in DAILY_BARS_COLUMNS:
        if c not in bars.columns:
            continue
        s = bars[c]
        if c == "adj_factor":
            non_default[c] = float((s.fillna(1.0) != 1.0).mean()) if len(s) else 0.0
        elif c == "industry_code":
            non_default[c] = float((s.fillna("") != "").mean()) if len(s) else 0.0
        elif c in ("is_suspended", "limit_up", "limit_down"):
            non_default[c] = float(s.astype(bool).mean()) if len(s) else 0.0
        elif c == "delisted_date":
            non_default[c] = float(s.notna().mean()) if len(s) else 0.0
        else:
            non_default[c] = non_null[c]
    provenance = dict(bars.attrs.get("provenance", {}))
    gaps = provenance.get("gaps", {})
    missing_fields = list(missing_columns) + [
        col for col, note in gaps.items() if "missing" in str(note).lower() or "identity" in str(note).lower()
    ]
    report: Dict[str, Any] = {
        "source": source,
        "rows": int(len(bars)),
        "symbols": int(bars["symbol"].nunique()) if "symbol" in bars.columns else 0,
        "date_start": str(bars["trade_date"].min().date()) if len(bars) else None,
        "date_end": str(bars["trade_date"].max().date()) if len(bars) else None,
        "columns": list(bars.columns),
        "missing_columns": missing_columns,
        "missing_fields": sorted(set(missing_fields)),
        "non_null_ratio": non_null,
        "non_default_ratio": non_default,
        "provenance": provenance,
        "leakage_audit": leakage_audit(bars, DataConfig()) if not missing_columns else {},
    }
    if extra:
        report.update(extra)
    return report


def _normalize_external(df: pd.DataFrame) -> pd.DataFrame:
    """把 akshare Sina/Tencent 原始日线转为 daily_bars 子集用于核对。"""
    out = pd.DataFrame()
    date_col = "date" if "date" in df.columns else "trade_date"
    out["trade_date"] = pd.to_datetime(df[date_col].astype(str)).astype("datetime64[ns]")
    out["open"] = pd.to_numeric(df["open"]).astype("float64")
    out["high"] = pd.to_numeric(df["high"]).astype("float64")
    out["low"] = pd.to_numeric(df["low"]).astype("float64")
    out["close"] = pd.to_numeric(df["close"]).astype("float64")
    out["volume"] = pd.to_numeric(df["volume"]).astype("float64")
    out["amount"] = pd.to_numeric(df["amount"]).astype("float64")
    return out


def cross_check_bars(
    local: pd.DataFrame,
    external: pd.DataFrame,
    *,
    symbol: Optional[str] = None,
    price_tol: float = 0.02,
    volume_rel_tol: float = 0.01,
    amount_rel_tol: float = 0.01,
) -> Dict[str, Any]:
    """抽样核对本地与 akshare/TDX 原始行情的价量口径。"""
    left = local.copy()
    right = _normalize_external(external)
    if symbol is not None:
        sym = _normalize_symbol(symbol)
        left = left[left["symbol"] == sym]
        right = right.assign(symbol=sym)
    merged = pd.merge(
        left[["trade_date", "symbol"] + list(_OHLCV)],
        right[["trade_date"] + list(_OHLCV)],
        on="trade_date",
        suffixes=("_local", "_ext"),
        how="inner",
    )
    if merged.empty:
        return {"passed": False, "rows_checked": 0, "error": "无重叠交易日"}
    result: Dict[str, Any] = {
        "passed": True,
        "rows_checked": int(len(merged)),
        "symbol": symbol,
        "price_max_abs_diff": {},
        "volume_max_rel_diff": None,
        "amount_max_rel_diff": None,
    }
    for col in ("open", "high", "low", "close"):
        diff = float((merged[f"{col}_local"] - merged[f"{col}_ext"]).abs().max())
        result["price_max_abs_diff"][col] = diff
        if diff > price_tol:
            result["passed"] = False
    vol_rel = float(
        ((merged["volume_local"] - merged["volume_ext"]).abs()
         / merged["volume_ext"].clip(lower=1.0)).max()
    )
    amt_rel = float(
        ((merged["amount_local"] - merged["amount_ext"]).abs()
         / merged["amount_ext"].clip(lower=1.0)).max()
    )
    result["volume_max_rel_diff"] = vol_rel
    result["amount_max_rel_diff"] = amt_rel
    if vol_rel > volume_rel_tol or amt_rel > amount_rel_tol:
        result["passed"] = False
    return result


def verify_with_akshare(
    local: pd.DataFrame,
    symbol: str,
    start: Union[str, pd.Timestamp],
    end: Union[str, pd.Timestamp],
) -> Dict[str, Any]:
    """用 akshare Sina 原始行情（未复权）抽样核对价格与复权口径。"""
    import akshare as ak  # 惰性导入：离线测试与核心适配器不依赖 akshare

    sym = _normalize_symbol(symbol)
    prefix = "sh" if sym.endswith(".SH") else "sz" if sym.endswith(".SZ") else "bj"
    sina_symbol = f"{prefix}{sym.split('.')[0]}"
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    ext = ak.stock_zh_a_hist_sina(
        symbol=sina_symbol, start_date=s.strftime("%Y%m%d"), end_date=e.strftime("%Y%m%d")
    )
    result = cross_check_bars(local, ext, symbol=sym)
    result["external_source"] = "akshare.stock_zh_a_hist_sina(未复权原始价)"
    return result


def load_daily_bars(
    source: Union[str, Path, pd.DataFrame] = "tongstock_sqlite",
    start: Union[str, pd.Timestamp, None] = None,
    end: Union[str, pd.Timestamp, None] = None,
    *,
    symbols: Optional[Iterable[str]] = None,
    aux_dir: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """加载并标准化日线 bars。

    Args:
        source: "tongstock_sqlite" / SQLite 路径 / "cache" / DataFrame。
        start, end: 闭区间交易日（YYYY-MM-DD 或 YYYYMMDD）。
        symbols: 可选代码白名单（6 位或 XXXXXX.SZ）。
        aux_dir: 回补辅助数据目录（bench_close / adj_factor / delisted / industry_pit / security_status CSV）。
    """
    resolved = _resolve_source(source)
    s, e = _parse_date(start), _parse_date(end)
    syms = _symbol_list(symbols)
    aux = Path(aux_dir).expanduser() if aux_dir is not None else None
    provenance: Dict[str, Any] = {
        "source": str(source),
        "gaps": {},
        "aux_dir": str(aux) if aux else None,
    }

    if isinstance(resolved, pd.DataFrame):
        df = resolved.copy()
        if s is not None or e is not None:
            dates = pd.to_datetime(df["trade_date"])
            mask = pd.Series(True, index=df.index)
            if s is not None:
                mask &= dates >= s
            if e is not None:
                mask &= dates <= e
            df = df[mask]
        if syms:
            df = df[df["symbol"].isin(set(syms))]
        provenance["gaps"]["pit_factor_source"] = "caller_provided"
    elif resolved in ("akshare", "tdx"):
        raise ValueError(
            f"load_daily_bars 不直接联网拉取 {resolved}；请用 klinefm_backfill 回补到 cache 后以 source='cache' 加载"
        )
    elif resolved == "cache":
        if aux is None:
            raise ValueError("source='cache' 必须提供 aux_dir")
        bar_dir = aux / "bars"
        files = sorted(bar_dir.glob("*.csv")) + sorted(bar_dir.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"回补缓存为空: {bar_dir}")
        frames = [pd.read_csv(f) if f.suffix == ".csv" else pd.read_parquet(f) for f in files]
        df = pd.concat(frames, ignore_index=True)
        if s is not None or e is not None:
            dates = pd.to_datetime(df["trade_date"])
            mask = pd.Series(True, index=df.index)
            if s is not None:
                mask &= dates >= s
            if e is not None:
                mask &= dates <= e
            df = df[mask]
        if syms:
            df = df[df["symbol"].isin(set(syms))]
        provenance["gaps"]["pit_factor_source"] = "cache"
    else:
        con = _connect_readonly(resolved)
        try:
            df = _read_sqlite_bars(con, s, e, syms)
            pit_factors = _read_sqlite_pit_factors(con)
            stockinfo = pd.read_sql_query(
                "SELECT code, delist_date FROM stockinfo WHERE delist_date != ''", con
            )
        finally:
            con.close()
        provenance["sqlite_path"] = str(resolved)
        provenance["gaps"]["sqlite_revisions"] = (
            "kline 为最新快照；严格 PIT 逐日修订需版本化 kline_revision asof 过滤"
        )
        if df.empty:
            return _finalize(df, provenance)
        db_delist = {
            _normalize_symbol(str(c)): pd.Timestamp(d)
            for c, d in zip(stockinfo["code"], stockinfo["delist_date"])
        }
        if db_delist:
            df["delisted_date"] = df["symbol"].map(db_delist)
        else:
            provenance["gaps"]["delisted_date"] = "missing (stockinfo.delist_date 全为空)"
        if pit_factors is not None:
            df = df.drop(columns=["adj_factor"], errors="ignore")
            df = pd.merge(df, pit_factors, on=["symbol", "trade_date"], how="left")
            df["adj_factor"] = df.groupby("symbol", sort=False)["adj_factor"].ffill().fillna(1.0)
            provenance["gaps"]["pit_factor_source"] = "sqlite.adjustment_factor.cum_backward"
        else:
            df["adj_factor"] = 1.0
            provenance["gaps"]["adj_factor"] = "missing (adjustment_factor/xdxr_event 均为 0 行)，使用恒等因子 1.0"

    if df.empty:
        return _finalize(df, provenance)
    df["trade_date"] = pd.to_datetime(df["trade_date"]).astype("datetime64[ns]")

    # 外部 PIT 复权因子覆盖（优先级高于恒等因子）
    adj_aux = _load_aux(aux, "adj_factor.csv")
    if adj_aux is not None and "adj_factor" in adj_aux.columns:
        df = df.drop(columns=["adj_factor"], errors="ignore")
        df["adj_factor"], ratio = _asof_join(df, adj_aux, "adj_factor", by_symbol=True)
        df["adj_factor"] = df.groupby("symbol", sort=False)["adj_factor"].ffill().fillna(1.0)
        provenance["gaps"]["pit_factor_source"] = "aux.adj_factor.csv"
        provenance["pit_factor_coverage"] = ratio
        provenance["gaps"].pop("adj_factor", None)

    # 基准指数收盘（asof 对齐；当日收盘价在 EOD 可知，无未来信息）
    bench_aux = _load_aux(aux, "bench_close.csv")
    df["bench_close"], bench_ratio = _asof_join(df, bench_aux, "bench_close", by_symbol=False)
    if bench_aux is None:
        provenance["gaps"]["bench_close"] = "missing (需回补基准指数，例如 sh000001)"
    else:
        provenance["bench_close_coverage"] = bench_ratio

    # 退市日期（仅用于 universe / 幸存者偏差审计，不作为特征）
    delist_aux = _load_aux(aux, "delisted.csv")
    if delist_aux is not None and "delisted_date" in delist_aux.columns:
        dmap = dict(zip(delist_aux["symbol"], pd.to_datetime(delist_aux["delisted_date"], errors="coerce")))
        if "delisted_date" not in df.columns:
            df["delisted_date"] = pd.NaT
        existing = df["delisted_date"]
        df["delisted_date"] = existing.fillna(df["symbol"].map(dmap))
        provenance["gaps"].pop("delisted_date", None)
        provenance["delisted_symbols_in_aux"] = int(len(dmap))

    # PIT 行业分类：静态 stockinfo.industry 严禁使用，只接受带日期的 PIT 表
    ind_aux = _load_aux(aux, "industry_pit.csv")
    df["industry_code"], ind_ratio = _asof_join(df, ind_aux, "industry_code", by_symbol=True)
    if ind_aux is None:
        df["industry_code"] = ""
        provenance["gaps"]["industry_code"] = "missing (stockinfo.industry 为静态快照，不作 PIT)"
    else:
        df["industry_code"] = df["industry_code"].fillna("").astype(str)
        provenance["industry_coverage"] = ind_ratio

    # PIT 停牌/ST 状态（来自 security_status.csv）
    status_aux = _load_aux(aux, "security_status.csv")
    st_symbols: set[str] = set()
    if status_aux is not None:
        if "is_suspended" in status_aux.columns:
            susp, susp_ratio = _asof_join(df, status_aux, "is_suspended", by_symbol=True)
            df["is_suspended"] = susp.fillna(0).astype(float) > 0.5
            provenance["suspended_flag_coverage"] = susp_ratio
        if "status" in status_aux.columns:
            st_rows = status_aux[status_aux["status"].astype(str).str.contains("st", case=False, na=False)]
            st_symbols = set(st_rows["symbol"].unique())
    if "is_suspended" not in df.columns:
        df["is_suspended"] = False
    if status_aux is None:
        provenance["gaps"]["is_suspended"] = (
            "missing PIT 状态表；仅对已观测 bar 置 False，停牌日需 security_status_history 回补"
        )

    df = _derive_limit_flags(df, st_symbols or None)
    provenance["gaps"]["limit_flags"] = "causal_derived_from_prev_close_and_board_rule"
    return _finalize(df, provenance)


def summarize_sources(
    db_path: Union[str, Path] = DEFAULT_SQLITE_PATH,
    aux_dir: Optional[Union[str, Path]] = None,
    *,
    start: Union[str, pd.Timestamp, None] = None,
    end: Union[str, pd.Timestamp, None] = None,
) -> Dict[str, Any]:
    """用 SQL 聚合输出全量覆盖概览，避免为统计报告物化千万行 DataFrame。"""
    path = Path(db_path).expanduser()
    aux = Path(aux_dir).expanduser() if aux_dir is not None else None
    s, e = _parse_date(start), _parse_date(end)
    clauses, params = ["ktype = 9"], []
    if s is not None:
        clauses.append("date >= ?")
        params.append(s.strftime("%Y%m%d"))
    if e is not None:
        clauses.append("date <= ?")
        params.append(e.strftime("%Y%m%d"))
    where = " AND ".join(clauses)
    con = _connect_readonly(path)
    try:
        if s is None and e is None:
            # 全量概览用同步状态表，避免对千万行 kline 做 count(distinct code) 全索引扫描
            kline = con.execute(
                "SELECT sum(row_count), count(DISTINCT code), min(first_date), max(last_date) "
                "FROM kline_sync_state WHERE ktype = 9 AND status = 'ok'"
            ).fetchone()
        else:
            kline = con.execute(
                f"SELECT count(*), count(DISTINCT code), min(date), max(date) FROM kline WHERE {where}",
                params,
            ).fetchone()
        tables = {}
        for name in (
            "adjustment_factor", "xdxr_event", "security_status_history",
            "stockinfo", "workday", "kline_sync_state", "kline_revision",
        ):
            try:
                tables[name] = int(con.execute(f"SELECT count(*) FROM {name}").fetchone()[0])
            except sqlite3.OperationalError:
                tables[name] = -1
        delisted_in_db = int(con.execute("SELECT count(*) FROM stockinfo WHERE delist_date != ''").fetchone()[0])
    finally:
        con.close()
    aux_rows = {}
    if aux is not None:
        for name in _AUX_FILES:
            f = aux / name
            if f.is_file():
                aux_rows[name] = max(int(sum(1 for _ in f.open(encoding="utf-8"))) - 1, 0)
    return {
        "source": str(path),
        "rows": int(kline[0]),
        "symbols": int(kline[1]),
        "date_start": str(pd.Timestamp(kline[2]).date()) if kline[2] else None,
        "date_end": str(pd.Timestamp(kline[3]).date()) if kline[3] else None,
        "sqlite_table_counts": tables,
        "stockinfo_delisted_rows": delisted_in_db,
        "aux_file_rows": aux_rows,
        "volume_unit": "hands_in_sqlite -> shares_in_daily_bars (x100)",
        "amount_unit": "hundred_yuan_in_sqlite -> yuan_in_daily_bars (x100)",
    }


def write_coverage_report(bars: pd.DataFrame, path: Union[str, Path]) -> Dict[str, Any]:
    import json

    report = coverage_report(bars, source=bars.attrs.get("provenance", {}).get("source", "unknown"))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(out)
    return report
