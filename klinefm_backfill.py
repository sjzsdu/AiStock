"""KLineFM 全市场回补入口：基准指数、退市清单、PIT 复权因子、缺失标的日线与 TDX 探测。

设计原则：
- 明确入口：``python -m klinefm_backfill backfill|report|probe-tdx|verify-factors|export``。
- 断点续传：每个步骤按 key（代码/日期）在 ``<aux_dir>/checkpoints/<step>.json`` 落盘，
  重跑自动跳过已完成项；单个文件采用临时文件 + os.replace 原子写入。
- 不伪造数据：网络失败/缺事件时写入 ``<aux_dir>/blockers.json``，不填充臆造值。
- PIT 约束：复权因子只用「已公告且除权日 <= t」的事件，价格基准只用除权日前一交易日收盘价。

数据源覆盖与缺口（见 report 的 source_matrix）：
- TongStock SQLite：只读原始日线种子；本机快照可能只含少量代码，训练真相源是回补后的
  ``klinefm_cache``（bars + adj_factor + bench_close + delisted）。
- akshare Sina：原始日线（volume 股 / amount 元）、分红送转与配股事件、沪深退市清单。
- akshare Tencent：基准指数 sh000001 全历史收盘点位。
- TDX：理想来源（日线 + xdxr 复权因子），公网握手可能不可达，探测结果如实记录。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ai_stocks.klinefm import DataConfig, leakage_audit
from klinefm_sources import (
    DAILY_BARS_COLUMNS,
    DEFAULT_AUX_DIR,
    DEFAULT_SQLITE_PATH,
    _connect_readonly,
    _normalize_symbol,
    coverage_report,
    filter_trainable_bars,
    load_daily_bars,
    summarize_sources,
)

TDX_HOSTS = (
    ("119.147.212.81", 7709),
    ("123.125.108.90", 7709),
    ("124.71.186.223", 7709),
    ("180.153.18.170", 7709),
    ("101.227.73.20", 7709),
)

DEFAULT_FACTOR_START = "2010-01-01"
TRAIN_WINDOW_START = "2011-01-01"
TRAIN_WINDOW_END = "2026-01-01"
FACTOR_COVERAGE_TARGET = 0.99

SOURCE_MATRIX: Dict[str, Dict[str, Any]] = {
    "tongstock_sqlite": {
        "covers": "沪深 A 股原始日线 OHLCV（volume 手 / amount 百元）、workday 交易日历、stockinfo 代码表",
        "gaps": "无北交所；无退市股与退市日期；adjustment_factor/xdxr_event/security_status_history 为 0 行；kline 为最新快照非逐日修订；本机快照仅 27 只，不是全市场",
    },
    "akshare_sina": {
        "covers": "原始未复权日线（股/元）、分红送转与配股事件（可推导 PIT 累计复权因子）、沪深终止上市清单；含退市标的历史",
        "gaps": "逐股请求，全市场回补耗时较长且受限流影响；不含 PIT 行业与逐日停牌状态",
    },
    "akshare_tx": {
        "covers": "sh000001 上证综指全历史收盘点位（基准 bench_close）",
        "gaps": "仅单一基准指数；如需沪深300等基准需扩展",
    },
    "tdx": {
        "covers": "原始日线 + xdxr 除权除息事件（PIT 复权因子的权威来源）",
        "gaps": "依赖公网 TDX 服务器握手；不可达时记录阻塞点，不伪造数据",
    },
    "canonical_cache": {
        "covers": "回补后的 klinefm_cache：bars/ 全市场原始日线 + adj_factor.csv + bench_close.csv + delisted.csv",
        "gaps": "industry_code(PIT) 与 is_suspended(PIT) 短期不可得，load_daily_bars 会显式告警并列入 degraded_fields，禁止当真实 PIT 特征使用",
    },
}

_EVENT_COLUMNS = [
    "announce_date", "ex_date", "cash_div", "bonus_share", "peigu_price", "peigu_share",
]
_BAR_CACHE_COLUMNS = [
    "trade_date", "symbol", "open", "high", "low", "close", "volume", "amount",
]


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n")


def _checkpoint_path(aux_dir: Path, step: str) -> Path:
    return aux_dir / "checkpoints" / f"{step}.json"


def _load_checkpoint(aux_dir: Path, step: str) -> Dict[str, Any]:
    cp = _read_json(_checkpoint_path(aux_dir, step), {"completed": [], "errors": {}})
    if not isinstance(cp, dict):
        return {"completed": [], "errors": {}}
    cp.setdefault("completed", [])
    cp.setdefault("errors", {})
    return cp


def _save_checkpoint(aux_dir: Path, step: str, data: Dict[str, Any]) -> None:
    data = dict(data)
    data["updated_at"] = _now()
    _atomic_write_json(_checkpoint_path(aux_dir, step), data)


def _record_blocker(aux_dir: Path, step: str, key: str, error: str) -> None:
    path = aux_dir / "blockers.json"
    blockers = _read_json(path, [])
    if not isinstance(blockers, list):
        blockers = []
    entry = {"step": step, "key": str(key), "error": str(error)[:400], "at": _now()}
    blockers = [b for b in blockers if not (b.get("step") == step and b.get("key") == str(key))]
    blockers.append(entry)
    _atomic_write_json(path, blockers)


def _clear_blocker(aux_dir: Path, step: str, key: str) -> None:
    path = aux_dir / "blockers.json"
    blockers = _read_json(path, [])
    if not isinstance(blockers, list):
        return
    kept = [b for b in blockers if not (b.get("step") == step and b.get("key") == str(key))]
    if len(kept) != len(blockers):
        _atomic_write_json(path, kept)


def _df_to_csv(df: pd.DataFrame, path: Path) -> None:
    _atomic_write_text(path, df.to_csv(index=False))


def _num(row: Any, key: str) -> float:
    val = row.get(key, 0.0) if hasattr(row, "get") else 0.0
    try:
        out = float(val)
    except (TypeError, ValueError):
        return 0.0
    return out if np.isfinite(out) else 0.0


def compute_pit_factors(
    symbol: str,
    events: pd.DataFrame,
    closes: pd.Series,
    *,
    price_tol: float = 0.0,
) -> pd.DataFrame:
    """由除权除息事件与历史收盘价推导逐交易日 PIT 累计后复权因子。

    events 需含列：ex_date, announce_date, cash_div(每股), bonus_share(每股),
    peigu_price, peigu_share(每股)；closes 索引为 pd.Timestamp，值为未复权收盘价。
    仅使用 announce_date <= ex_date 且 ex_date <= t 的事件，绝不引入未来信息。
    """
    dates = pd.DatetimeIndex(pd.to_datetime(closes.index)).sort_values()
    closes = pd.Series(np.asarray(closes, dtype="float64"), index=dates).sort_index()
    closes = closes[~closes.index.duplicated(keep="last")]
    factor_by_date: Dict[pd.Timestamp, float] = {}
    skipped: List[Dict[str, Any]] = []

    if events is None or len(events) == 0:
        events = pd.DataFrame(columns=_EVENT_COLUMNS)
    for _, row in events.iterrows():
        ex_raw = row.get("ex_date")
        if pd.isna(ex_raw):
            skipped.append({"ex_date": None, "reason": "missing_ex_date"})
            continue
        ex_date = pd.Timestamp(ex_raw)
        announce_raw = row.get("announce_date")
        announce = pd.Timestamp(announce_raw) if pd.notna(announce_raw) else ex_date
        if announce > ex_date:
            skipped.append({"ex_date": str(ex_date.date()), "reason": "announce_after_ex_date"})
            continue
        prev = closes[closes.index < ex_date]
        if prev.empty:
            skipped.append({"ex_date": str(ex_date.date()), "reason": "no_prev_close"})
            continue
        p_prev = float(prev.iloc[-1])
        cash = _num(row, "cash_div")
        bonus = _num(row, "bonus_share")
        pg_price = _num(row, "peigu_price")
        pg_share = _num(row, "peigu_share")
        p_theo = (p_prev - cash + pg_price * pg_share) / (1.0 + bonus + pg_share)
        if p_theo <= 0:
            skipped.append({"ex_date": str(ex_date.date()), "reason": "nonpositive_theoretical_price"})
            continue
        ratio = p_prev / p_theo
        if ratio <= 0 or not np.isfinite(ratio):
            skipped.append({"ex_date": str(ex_date.date()), "reason": "invalid_ratio"})
            continue
        factor_by_date[ex_date] = factor_by_date.get(ex_date, 1.0) * ratio

    eff_dates = sorted(factor_by_date)
    if eff_dates:
        cumulative = np.cumprod([factor_by_date[d] for d in eff_dates])
        eff = np.asarray(eff_dates, dtype="datetime64[ns]")
        idx = np.searchsorted(eff, dates.to_numpy(), side="right")
        values = np.where(idx > 0, cumulative[np.clip(idx - 1, 0, len(cumulative) - 1)], 1.0)
    else:
        values = np.ones(len(dates), dtype="float64")
    out = pd.DataFrame(
        {"symbol": _normalize_symbol(symbol), "trade_date": dates, "adj_factor": values}
    )
    out.attrs["skipped_events"] = skipped
    out.attrs["event_count"] = len(eff_dates)
    return out


def _empty_events() -> pd.DataFrame:
    return pd.DataFrame(columns=_EVENT_COLUMNS)


def _numeric_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype("float64")
    return pd.Series(0.0, index=df.index, dtype="float64")


def _parse_ak_dividend_events(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Sina stock_history_dividend_detail(分红) -> compute_pit_factors 事件表。"""
    if df is None or df.empty:
        return _empty_events()
    out = pd.DataFrame(index=df.index)
    out["announce_date"] = (
        pd.to_datetime(df["公告日期"], errors="coerce") if "公告日期" in df.columns else pd.NaT
    )
    out["ex_date"] = (
        pd.to_datetime(df["除权除息日"], errors="coerce") if "除权除息日" in df.columns else pd.NaT
    )
    out["cash_div"] = _numeric_col(df, "派息") / 10.0
    out["bonus_share"] = (_numeric_col(df, "送股") + _numeric_col(df, "转增")) / 10.0
    out["peigu_price"] = 0.0
    out["peigu_share"] = 0.0
    if "进度" in df.columns:
        progress = df["进度"].astype(str).str.contains("实施", na=False)
    else:
        progress = pd.Series(True, index=df.index)
    out = out[out["ex_date"].notna() & progress]
    return out.sort_values("ex_date").reset_index(drop=True)


def _parse_ak_peigu_events(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Sina stock_history_dividend_detail(配股) -> compute_pit_factors 事件表。

    akshare 配股列名为：公告日期 / 配股方案（每 10 股配股数）/ 配股价格 / 除权日。
    兼容旧列名 配股比例 / 配股价 / 除权除息日。
    """
    if df is None or df.empty:
        return _empty_events()
    out = pd.DataFrame(index=df.index)
    out["announce_date"] = (
        pd.to_datetime(df["公告日期"], errors="coerce") if "公告日期" in df.columns else pd.NaT
    )
    date_col = next((c for c in ("除权日", "除权除息日", "股权登记日") if c in df.columns), None)
    out["ex_date"] = pd.to_datetime(df[date_col], errors="coerce") if date_col else pd.NaT
    price_col = next((c for c in ("配股价格", "配股价") if c in df.columns), None)
    out["cash_div"] = 0.0
    out["bonus_share"] = 0.0
    out["peigu_price"] = _numeric_col(df, price_col) if price_col else 0.0
    share_col = next((c for c in ("配股方案", "配股比例") if c in df.columns), None)
    out["peigu_share"] = (_numeric_col(df, share_col) / 10.0) if share_col else 0.0
    out = out[out["ex_date"].notna()]
    return out.sort_values("ex_date").reset_index(drop=True)


def _sqlite_closes(db_path: Path, symbol: str) -> pd.Series:
    if not Path(db_path).expanduser().is_file():
        return pd.Series(dtype="float64")
    try:
        con = _connect_readonly(Path(db_path).expanduser())
    except FileNotFoundError:
        return pd.Series(dtype="float64")
    try:
        rows = con.execute(
            "SELECT date, close FROM kline WHERE ktype = 9 AND code = ? ORDER BY date",
            (symbol.split(".")[0],),
        ).fetchall()
    finally:
        con.close()
    if not rows:
        return pd.Series(dtype="float64")
    idx = pd.to_datetime([r[0] for r in rows], format="%Y%m%d")
    return pd.Series([float(r[1]) for r in rows], index=idx).sort_index()


def _sina_symbol(sym: str) -> str:
    if sym.endswith(".SH"):
        return "sh" + sym.split(".")[0]
    if sym.endswith(".SZ"):
        return "sz" + sym.split(".")[0]
    return "bj" + sym.split(".")[0]


def _sina_bars_to_frame(raw: pd.DataFrame, sym: str) -> pd.DataFrame:
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=_BAR_CACHE_COLUMNS)
    df = pd.DataFrame(index=raw.index)
    df["trade_date"] = pd.to_datetime(raw["date"], errors="coerce").astype("datetime64[ns]")
    df["symbol"] = _normalize_symbol(sym)
    for col in ("open", "high", "low", "close", "volume", "amount"):
        df[col] = pd.to_numeric(raw[col], errors="coerce").astype("float64")
    df = df.dropna(subset=["trade_date", "open", "high", "low", "close"])
    df = df.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last")
    return df[_BAR_CACHE_COLUMNS].reset_index(drop=True)


def _fetch_sina_bars(ak: Any, sym: str) -> pd.DataFrame:
    fetch = getattr(ak, "stock_zh_a_hist_sina")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        try:
            raw = fetch(symbol=_sina_symbol(sym), start_date="19900101", end_date="21000118")
        except TypeError:
            raw = fetch(symbol=_sina_symbol(sym))
    return _sina_bars_to_frame(raw, sym)


def _read_bars_cache(aux_dir: Path, sym: str) -> Optional[pd.DataFrame]:
    path = Path(aux_dir) / "bars" / f"{sym}.csv"
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if df.empty or "trade_date" not in df.columns or "close" not in df.columns:
        return None
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce").astype("datetime64[ns]")
    df["close"] = pd.to_numeric(df["close"], errors="coerce").astype("float64")
    return df.dropna(subset=["trade_date", "close"]).sort_values("trade_date").reset_index(drop=True)


def _closes_from_bars(df: pd.DataFrame) -> pd.Series:
    idx = pd.to_datetime(df["trade_date"])
    s = pd.Series(df["close"].astype("float64").to_numpy(), index=idx).sort_index()
    return s[~s.index.duplicated(keep="last")]


def _fetch_events_ak(ak: Any, sym: str) -> pd.DataFrame:
    code = sym.split(".")[0]
    frames: List[pd.DataFrame] = []
    detail = getattr(ak, "stock_history_dividend_detail")
    div = detail(symbol=code, indicator="分红")
    parsed = _parse_ak_dividend_events(div)
    if not parsed.empty:
        frames.append(parsed)
    pg = detail(symbol=code, indicator="配股")
    parsed_pg = _parse_ak_peigu_events(pg)
    if not parsed_pg.empty:
        frames.append(parsed_pg)
    if not frames:
        return _empty_events()
    return pd.concat(frames, ignore_index=True).sort_values("ex_date").reset_index(drop=True)


def _tdx_available(aux_dir: Path) -> Optional[Tuple[str, int]]:
    probe = _read_json(Path(aux_dir) / "tdx_probe.json", {})
    if probe.get("status") != "ok":
        return None
    for item in probe.get("results", []):
        if item.get("handshake"):
            return str(item["host"]), int(item["port"])
    return None


def _fetch_tdx_events(host: str, port: int, sym: str) -> Optional[pd.DataFrame]:
    """若 pytdx 可用且 TDX 握手可达，优先使用 xdxr 事件；否则返回 None 退回 akshare。"""
    try:
        from pytdx.hq import TdxHq_API  # type: ignore
    except Exception:
        return None
    market = 1 if sym.endswith(".SH") else 0
    api = TdxHq_API(heartbeat=False)
    try:
        if not api.connect(host, port, time_out=3):
            return None
        rows = api.get_xdxr_info(market, sym.split(".")[0]) or []
    except Exception:
        return None
    finally:
        try:
            api.disconnect()
        except Exception:
            pass
    frames = []
    for row in rows:
        cat = int(row.get("category", 0) or 0)
        if cat not in (1, 2):  # 1=除权除息，2=送配股上市
            continue
        try:
            ex = pd.Timestamp(
                year=int(row["year"]), month=int(row["month"]), day=int(row["day"])
            )
        except Exception:
            continue
        peigu = float(row.get("peigu", 0) or 0) / 10.0
        cash = float(row.get("fenhong", 0) or 0) / 10.0
        bonus = float(row.get("songzhuangu", 0) or 0) / 10.0
        peigu_price = float(row.get("peigujia", 0) or 0)
        if cash == 0 and bonus == 0 and peigu == 0:
            continue
        frames.append(
            {
                "announce_date": ex,
                "ex_date": ex,
                "cash_div": cash,
                "bonus_share": bonus,
                "peigu_price": peigu_price,
                "peigu_share": peigu,
            }
        )
    if not frames:
        return _empty_events()
    return pd.DataFrame(frames, columns=_EVENT_COLUMNS).sort_values("ex_date").reset_index(drop=True)


def enumerate_market_symbols(aux_dir: Optional[Path] = None, db_path: Path = DEFAULT_SQLITE_PATH) -> List[str]:
    """枚举全市场代码：SQLite stockinfo（在市）+ delisted.csv（退市）+ 已回补缓存。"""
    symbols: set[str] = set()
    path = Path(db_path).expanduser()
    if path.is_file():
        try:
            con = _connect_readonly(path)
            try:
                rows = con.execute("SELECT code, exchange FROM stockinfo").fetchall()
            finally:
                con.close()
            for code, exchange in rows:
                symbols.add(_normalize_symbol(str(code), str(exchange or "")))
        except Exception:
            pass
    if aux_dir is not None:
        aux = Path(aux_dir).expanduser()
        delist_path = aux / "delisted.csv"
        if delist_path.is_file():
            try:
                df = pd.read_csv(delist_path)
                if "symbol" in df.columns:
                    symbols.update(_normalize_symbol(str(c)) for c in df["symbol"].dropna())
            except Exception:
                pass
    return sorted(symbols)


def backfill_bench(aux_dir: Path, *, force: bool = False) -> Dict[str, Any]:
    """回补基准指数 sh000001 的 bench_close。"""
    step = "bench"
    cp = _load_checkpoint(aux_dir, step)
    if "sh000001" in cp["completed"] and not force:
        return {"status": "skipped", "checkpoint": "sh000001"}
    try:
        import akshare as ak
    except ImportError as exc:
        _record_blocker(aux_dir, step, "sh000001", f"akshare 未安装: {exc}")
        return {"status": "blocked", "error": str(exc)}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            raw = ak.index_zh_daily_tx(symbol="sh000001")
        df = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(raw["date"]).astype("datetime64[ns]"),
                "bench_close": pd.to_numeric(raw["close"], errors="coerce"),
            }
        ).dropna().sort_values("trade_date")
        _df_to_csv(df, aux_dir / "bench_close.csv")
        cp["completed"] = sorted(set(cp["completed"]) | {"sh000001"})
        _save_checkpoint(aux_dir, step, cp)
        return {"status": "ok", "rows": int(len(df))}
    except Exception as exc:
        _record_blocker(aux_dir, step, "sh000001", str(exc))
        return {"status": "blocked", "error": str(exc)[:300]}


def backfill_delisted(aux_dir: Path, *, force: bool = False) -> Dict[str, Any]:
    """回补沪深退市/暂停上市清单，用于 universe 与幸存者偏差审计。"""
    step = "delist"
    cp = _load_checkpoint(aux_dir, step)
    frames: List[pd.DataFrame] = []
    for market in ("sz", "sh"):
        if market in cp["completed"] and not force:
            continue
        try:
            import akshare as ak

            if market == "sz":
                raw = ak.stock_info_sz_delist(symbol="终止上市公司")
                code_col, date_col = "证券代码", "终止上市日期"
            else:
                raw = ak.stock_info_sh_delist()
                code_col, date_col = "公司代码", "暂停上市日期"
            part = pd.DataFrame(
                {
                    "symbol": raw[code_col].map(lambda c: _normalize_symbol(str(c))),
                    "delisted_date": pd.to_datetime(raw[date_col], errors="coerce"),
                    "source": f"akshare.stock_info_{market}_delist",
                }
            ).dropna(subset=["delisted_date"])
            frames.append(part)
            cp["completed"] = sorted(set(cp["completed"]) | {market})
        except Exception as exc:
            _record_blocker(aux_dir, step, market, str(exc))
    if frames:
        existing = aux_dir / "delisted.csv"
        if existing.is_file() and not force:
            frames.insert(0, pd.read_csv(existing))
        merged = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["symbol"])
        merged = merged.sort_values("symbol")
        _df_to_csv(merged, existing)
    _save_checkpoint(aux_dir, step, cp)
    return {
        "status": "ok" if not cp["errors"] else "partial",
        "completed": cp["completed"],
        "rows": int(len(pd.read_csv(aux_dir / "delisted.csv"))) if (aux_dir / "delisted.csv").is_file() else 0,
    }


def backfill_pit_factors(
    aux_dir: Path,
    *,
    symbols: Optional[Sequence[str]] = None,
    db_path: Path = DEFAULT_SQLITE_PATH,
    force: bool = False,
    sleep: float = 0.1,
    workers: int = 1,
    factor_start: Optional[str] = DEFAULT_FACTOR_START,
    cache_bars: bool = True,
    flush_every: int = 20,
) -> Dict[str, Any]:
    """逐股回补 PIT 累计复权因子；按 symbol 断点续传，可并发。

    - symbols=None 时枚举全市场（SQLite stockinfo + delisted.csv）。
    - cache_bars=True 时通过 Sina 拉取原始日线并落盘到 ``<aux_dir>/bars/``，使
      ``klinefm_cache`` 成为自洽的全市场训练真相源；保底回退到 SQLite 收盘价。
    - 每只标的成功/失败写入 ``factors_manifest.json``，供覆盖报告统计训练窗口覆盖率。
    """
    aux_dir = Path(aux_dir).expanduser()
    aux_dir.mkdir(parents=True, exist_ok=True)
    step = "factors"
    cp = _load_checkpoint(aux_dir, step)
    completed = set(str(s) for s in cp["completed"])
    parts_dir = aux_dir / "adj_factor_parts"
    bars_dir = aux_dir / "bars"
    parts_dir.mkdir(parents=True, exist_ok=True)
    if cache_bars:
        bars_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = aux_dir / "factors_manifest.json"
    # 子集 --force 只应覆盖被重跑的标的，不能清空其余标的的覆盖统计
    manifest = _read_json(manifest_path, {})
    if not isinstance(manifest, dict):
        manifest = {}
    if symbols is None:
        symbols = enumerate_market_symbols(aux_dir, db_path)
    symbol_list = list(dict.fromkeys(_normalize_symbol(s) for s in symbols))
    try:
        import akshare as ak
    except ImportError as exc:
        _record_blocker(aux_dir, step, "akshare", f"akshare 未安装: {exc}")
        return {"status": "blocked", "error": str(exc)}

    tdx_endpoint = _tdx_available(aux_dir)
    factor_start_ts = pd.Timestamp(factor_start) if factor_start else None
    train_start = pd.Timestamp(TRAIN_WINDOW_START)
    train_end = pd.Timestamp(TRAIN_WINDOW_END)
    lock = threading.Lock()
    counts = {"written": 0, "skipped": 0, "blocked": 0}
    progress = {"done": 0}

    def flush_locked() -> None:
        cp["completed"] = sorted(completed)
        _save_checkpoint(aux_dir, step, cp)
        _atomic_write_json(manifest_path, manifest)

    def process_symbol(sym: str) -> Dict[str, Any]:
        closes = pd.Series(dtype="float64")
        bars_source = "cache"
        cached_bars = _read_bars_cache(aux_dir, sym)
        if cached_bars is not None and not cached_bars.empty:
            closes = _closes_from_bars(cached_bars)
        fetch_error: Optional[Exception] = None
        if closes.empty and cache_bars:
            try:
                bars_df = _fetch_sina_bars(ak, sym)
                if not bars_df.empty:
                    _df_to_csv(bars_df, bars_dir / f"{sym}.csv")
                    closes = _closes_from_bars(bars_df)
                    bars_source = "sina"
            except Exception as exc:  # 网络/接口异常：有 SQLite 收盘价则回退
                fetch_error = exc
        if closes.empty:
            closes = _sqlite_closes(db_path, sym)
            if not closes.empty:
                bars_source = "sqlite"
        if closes.empty and not cache_bars:
            try:
                bars_df = _fetch_sina_bars(ak, sym)
                if not bars_df.empty:
                    closes = _closes_from_bars(bars_df)
                    bars_source = "sina"
            except Exception as exc:
                fetch_error = exc
        if closes.empty:
            raise RuntimeError(f"无法获取收盘价: {fetch_error or 'no data'}")

        events_source = "akshare_sina_dividend_detail+peigu"
        events: Optional[pd.DataFrame] = None
        if tdx_endpoint is not None:
            events = _fetch_tdx_events(tdx_endpoint[0], tdx_endpoint[1], sym)
            if events is not None:
                events_source = "tdx_xdxr"
        if events is None:
            events = _fetch_events_ak(ak, sym)
        factors = compute_pit_factors(sym, events, closes)
        event_count = int(factors.attrs.get("event_count", 0))
        skipped_events = len(factors.attrs.get("skipped_events", []))
        if factor_start_ts is not None:
            factors = factors[factors["trade_date"] >= factor_start_ts].reset_index(drop=True)
        _df_to_csv(factors, parts_dir / f"{sym}.csv")
        closes_in_train = closes[(closes.index >= train_start) & (closes.index <= train_end)]
        factor_in_train = factors[
            (factors["trade_date"] >= train_start) & (factors["trade_date"] <= train_end)
        ]
        factor_min = float(factors["adj_factor"].min()) if len(factors) else None
        factor_max = float(factors["adj_factor"].max()) if len(factors) else None
        return {
            "status": "ok",
            "bars_source": bars_source,
            "events_source": events_source,
            "events_applied": event_count,
            "events_skipped": skipped_events,
            "factor_rows": int(len(factors)),
            "rows_train": int(len(closes_in_train)),
            "factor_rows_train": int(len(factor_in_train)),
            "factor_min": factor_min,
            "factor_max": factor_max,
            "first_factor_date": str(factors["trade_date"].min().date()) if len(factors) else None,
            "last_factor_date": str(factors["trade_date"].max().date()) if len(factors) else None,
            "updated_at": _now(),
        }

    def run_one(sym: str) -> Tuple[str, str, Optional[str]]:
        try:
            info = process_symbol(sym)
            if sleep > 0:
                time.sleep(sleep)
            with lock:
                completed.add(sym)
                manifest[sym] = info
                _clear_blocker(aux_dir, step, sym)
                counts["written"] += 1
                progress["done"] += 1
                if progress["done"] % max(1, flush_every) == 0:
                    flush_locked()
            return "ok", sym, None
        except Exception as exc:
            with lock:
                manifest[sym] = {"status": "blocked", "error": str(exc)[:400], "updated_at": _now()}
                _record_blocker(aux_dir, step, sym, str(exc))
                counts["blocked"] += 1
                progress["done"] += 1
                if progress["done"] % max(1, flush_every) == 0:
                    flush_locked()
            return "blocked", sym, str(exc)

    pending: List[str] = []
    for raw_sym in symbol_list:
        sym = _normalize_symbol(raw_sym)
        if sym in completed and not force:
            counts["skipped"] += 1
            continue
        pending.append(sym)
    if pending:
        if workers <= 1:
            for sym in pending:
                run_one(sym)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as pool:
                futures = [pool.submit(run_one, sym) for sym in pending]
                for fut in concurrent.futures.as_completed(futures):
                    fut.result()
    with lock:
        flush_locked()
    combined_rows = combine_factor_parts(aux_dir)
    return {
        "status": "ok" if counts["blocked"] == 0 else "partial",
        "written": counts["written"],
        "skipped": counts["skipped"],
        "blocked": counts["blocked"],
        "symbols_total": len(symbol_list),
        "factor_rows": combined_rows,
        "workers": int(workers),
        "factor_start": factor_start,
        "bars_cached": cache_bars,
    }


def combine_factor_parts(aux_dir: Path) -> int:
    """按 symbol 分片流式合并为单一 adj_factor.csv（低内存、原子替换）。"""
    parts = sorted((Path(aux_dir) / "adj_factor_parts").glob("*.csv"))
    if not parts:
        return 0
    out_path = Path(aux_dir) / "adj_factor.csv"
    tmp = out_path.with_suffix(".csv.tmp")
    rows = 0
    wrote_header = False
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        for part in parts:
            try:
                df = pd.read_csv(part)
            except pd.errors.EmptyDataError:
                continue
            if df.empty:
                continue
            if "trade_date" in df.columns:
                df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
            if not wrote_header:
                df.iloc[:0].to_csv(fh, index=False)
                wrote_header = True
            df.to_csv(fh, index=False, header=False)
            rows += len(df)
        if not wrote_header:
            fh.write("symbol,trade_date,adj_factor\n")
    os.replace(tmp, out_path)
    return int(rows)


def backfill_missing_bars(
    aux_dir: Path,
    *,
    symbols: Optional[Sequence[str]] = None,
    start: str = "2010-01-01",
    end: str = "2026-12-31",
    db_path: Path = DEFAULT_SQLITE_PATH,
    force: bool = False,
    sleep: float = 0.2,
) -> Dict[str, Any]:
    """补齐缓存缺失标的的原始日线，按 symbol 断点续传。"""
    aux_dir = Path(aux_dir).expanduser()
    aux_dir.mkdir(parents=True, exist_ok=True)
    step = "bars"
    cp = _load_checkpoint(aux_dir, step)
    bars_dir = aux_dir / "bars"
    bars_dir.mkdir(parents=True, exist_ok=True)
    try:
        import akshare as ak
    except ImportError as exc:
        _record_blocker(aux_dir, step, "akshare", f"akshare 未安装: {exc}")
        return {"status": "blocked", "error": str(exc)}
    if symbols is None:
        symbols = enumerate_market_symbols(aux_dir, db_path)
    ok, skipped, blocked = 0, 0, 0
    for raw_sym in symbols:
        sym = _normalize_symbol(raw_sym)
        if sym in cp["completed"] and not force:
            skipped += 1
            continue
        existing = bars_dir / f"{sym}.csv"
        if existing.is_file() and not force:
            cp["completed"] = sorted(set(cp["completed"]) | {sym})
            _save_checkpoint(aux_dir, step, cp)
            skipped += 1
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                raw = ak.stock_zh_a_hist_sina(
                    symbol=_sina_symbol(sym),
                    start_date=pd.Timestamp(start).strftime("%Y%m%d"),
                    end_date=pd.Timestamp(end).strftime("%Y%m%d"),
                )
            df = _sina_bars_to_frame(raw, sym)
            if df.empty:
                raise ValueError("Sina 无该标的日线")
            _df_to_csv(df, existing)
            cp["completed"] = sorted(set(cp["completed"]) | {sym})
            _save_checkpoint(aux_dir, step, cp)
            ok += 1
            if sleep > 0:
                time.sleep(sleep)
        except Exception as exc:
            _record_blocker(aux_dir, step, sym, str(exc))
            blocked += 1
    return {"status": "ok" if blocked == 0 else "partial", "written": ok, "skipped": skipped, "blocked": blocked}


def probe_tdx(aux_dir: Path, *, timeout: float = 3.0) -> Dict[str, Any]:
    """只读探测 TDX 行情服务器握手；不可达则写入阻塞点。"""
    import socket

    results = []
    for host, port in TDX_HOSTS:
        try:
            s = socket.create_connection((host, port), timeout=timeout)
            s.settimeout(timeout)
            s.sendall(bytes.fromhex("0c01000000640000000100000000000000"))
            data = s.recv(64)
            s.close()
            ok = len(data) > 0
            results.append({"host": host, "port": port, "handshake": ok, "bytes": len(data)})
            if ok:
                _atomic_write_json(aux_dir / "tdx_probe.json", {"status": "ok", "results": results, "at": _now()})
                return {"status": "ok", "host": host, "results": results}
        except Exception as exc:
            results.append({"host": host, "port": port, "handshake": False, "error": f"{type(exc).__name__}: {exc}"})
    blockers = _read_json(aux_dir / "blockers.json", [])
    blockers.append(
        {
            "step": "tdx_probe",
            "key": "public_tdx_servers",
            "error": "TDX 握手全部超时或空响应，无法经 TDX 拉取日线与 xdxr；已改用 akshare Sina/Tencent",
            "detail": results,
            "at": _now(),
        }
    )
    _atomic_write_json(aux_dir / "blockers.json", blockers)
    _atomic_write_json(aux_dir / "tdx_probe.json", {"status": "blocked", "results": results, "at": _now()})
    return {"status": "blocked", "results": results}


def _factor_coverage_from_manifest(
    aux_dir: Path, train_start: str, train_end: str
) -> Dict[str, Any]:
    manifest = _read_json(Path(aux_dir) / "factors_manifest.json", {})
    if not isinstance(manifest, dict):
        manifest = {}
    ok_with_data = [
        sym for sym, info in manifest.items()
        if info.get("status") == "ok" and int(info.get("rows_train") or 0) > 0
    ]
    partial = [
        sym for sym, info in manifest.items()
        if info.get("status") == "ok"
        and int(info.get("rows_train") or 0) > 0
        and int(info.get("factor_rows_train") or 0) < int(info.get("rows_train") or 0)
    ]
    blocked = sorted(
        set(
            sym for sym, info in manifest.items()
            if info.get("status") != "ok"
        )
        | set(partial)
    )
    total_days = sum(
        int(info.get("rows_train") or 0)
        for info in manifest.values()
        if info.get("status") == "ok" or int(info.get("rows_train") or 0) > 0
    )
    # 阻断标的若仍有 bars，必须计入分母，避免覆盖率因缺少统计而虚高
    blocked_bar_days = 0
    blocked_with_bars = []
    for sym in blocked:
        bar_path = Path(aux_dir) / "bars" / f"{sym}.csv"
        if not bar_path.is_file():
            continue
        try:
            dates = pd.to_datetime(pd.read_csv(bar_path, usecols=["trade_date"])["trade_date"], errors="coerce")
        except (KeyError, OSError, ValueError):
            continue
        in_window = int(((dates >= train_start) & (dates <= train_end)).sum())
        blocked_bar_days += in_window
        if in_window:
            blocked_with_bars.append(sym)
    total_days += blocked_bar_days
    covered_days = sum(
        int(info.get("factor_rows_train") or 0)
        for info in manifest.values()
        if info.get("status") == "ok"
    )
    coverage = float(covered_days / total_days) if total_days else 0.0
    return {
        "window": [train_start, train_end],
        "manifest_symbols": len(manifest),
        "symbols_with_bars_in_window": len(ok_with_data) + len(blocked_with_bars),
        "symbols_covered": len(ok_with_data) - len(partial),
        "symbols_blocked": len(blocked),
        "blocked_symbols": blocked,
        "symbol_days_total": int(total_days),
        "symbol_days_covered": int(covered_days),
        "coverage": coverage,
        "target": FACTOR_COVERAGE_TARGET,
        "passed": bool(total_days > 0 and coverage >= FACTOR_COVERAGE_TARGET),
        "event_stocks": int(sum(1 for info in manifest.values() if int(info.get("events_applied") or 0) > 0)),
        "by_bars_source": {
            src: int(sum(1 for info in manifest.values() if info.get("bars_source") == src))
            for src in ("sina", "cache", "sqlite")
        },
        "by_events_source": {
            src: int(sum(1 for info in manifest.values() if info.get("events_source") == src))
            for src in ("akshare_sina_dividend_detail+peigu", "tdx_xdxr")
        },
    }


def generate_report(
    aux_dir: Path,
    *,
    db_path: Path = DEFAULT_SQLITE_PATH,
    start: Optional[str] = None,
    end: Optional[str] = None,
    output: Optional[Path] = None,
    train_start: str = TRAIN_WINDOW_START,
    train_end: str = TRAIN_WINDOW_END,
) -> Dict[str, Any]:
    """汇总覆盖率报告：行数、代码数、日期区间、PIT 因子覆盖率、缺失字段、阻塞点。"""
    aux_dir = Path(aux_dir).expanduser()
    db_path = Path(db_path).expanduser()
    summary = summarize_sources(db_path, aux_dir)
    if start is None and end is None and summary["date_end"]:
        # 默认抽样最近 31 个自然日，避免报告生成本身物化全量千万行
        end = summary["date_end"]
        start = str(pd.Timestamp(end) - pd.Timedelta(days=31))
    bars_dir = aux_dir / "bars"
    cache_available = bars_dir.is_dir() and any(bars_dir.glob("*.csv"))
    source_used = "cache" if cache_available else str(db_path)
    try:
        bars = load_daily_bars(source_used, start=start, end=end, aux_dir=aux_dir)
    except FileNotFoundError:
        source_used = "cache"
        bars = load_daily_bars("cache", start=start, end=end, aux_dir=aux_dir)
    report = coverage_report(bars, source=source_used)
    report["sqlite_full_summary"] = summary
    report["loaded_window"] = {"start": start, "end": end, "source": source_used}
    report["factor_coverage_training"] = _factor_coverage_from_manifest(aux_dir, train_start, train_end)
    verification = _read_json(aux_dir / "factor_verification.json", None)
    if verification is not None:
        report["factor_verification"] = verification
    report["canonical"] = {
        "single_truth_source": str(aux_dir.resolve()),
        "kind": "klinefm_cache (bars + PIT adj_factor + bench_close + delisted)",
        "sqlite_role": "read-only raw seed；本机快照可能不完整，不作为训练真相源",
        "bars_cache_files": len(list(bars_dir.glob("*.csv"))) if bars_dir.is_dir() else 0,
        "aux_files": sorted(p.name for p in aux_dir.iterdir() if p.is_file()) if aux_dir.is_dir() else [],
        "load_command": f"load_daily_bars('cache', aux_dir='{aux_dir}')",
        "export_command": f"python -m klinefm_backfill export --aux-dir {aux_dir} --output {aux_dir}/daily_bars.csv",
    }
    report["blockers"] = _read_json(aux_dir / "blockers.json", [])
    report["source_matrix"] = SOURCE_MATRIX
    report["checkpoints"] = {
        p.stem: _load_checkpoint(aux_dir, p.stem).get("completed", [])
        for p in sorted((aux_dir / "checkpoints").glob("*.json"))
    } if (aux_dir / "checkpoints").is_dir() else {}
    if output is not None:
        _atomic_write_json(Path(output), report)
    return report


def verify_factor_samples(
    aux_dir: Path,
    *,
    symbols: Optional[Sequence[str]] = None,
    db_path: Path = DEFAULT_SQLITE_PATH,
    start: str = TRAIN_WINDOW_START,
    end: str = TRAIN_WINDOW_END,
    limit: int = 10,
    sleep: float = 0.0,
) -> Dict[str, Any]:
    """抽样核对 PIT 因子跳变与除权除息事件一致（公告日 <= 除权日，跳变幅度=理论除权比）。"""
    aux_dir = Path(aux_dir).expanduser()
    try:
        import akshare as ak
    except ImportError as exc:
        return {"status": "blocked", "error": str(exc)}
    manifest = _read_json(aux_dir / "factors_manifest.json", {})
    if symbols is None:
        ranked = sorted(
            (
                (sym, info) for sym, info in manifest.items()
                if info.get("status") == "ok" and int(info.get("events_applied") or 0) > 0
            ),
            key=lambda item: (-int(item[1].get("events_applied") or 0), item[0]),
        )
        candidates = [sym for sym, _ in ranked[: max(limit * 3, limit)]]
    else:
        candidates = [_normalize_symbol(s) for s in symbols]
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    results: List[Dict[str, Any]] = []
    for sym in candidates:
        if len(results) >= limit:
            break
        cached = _read_bars_cache(aux_dir, sym)
        closes = _closes_from_bars(cached) if cached is not None and not cached.empty else _sqlite_closes(db_path, sym)
        if closes.empty:
            try:
                closes = _closes_from_bars(_fetch_sina_bars(ak, sym))
            except Exception:
                closes = pd.Series(dtype="float64")
        if closes.empty:
            continue
        try:
            events = _fetch_events_ak(ak, sym)
        except Exception as exc:
            results.append({"symbol": sym, "error": str(exc)[:200], "matched": False, "checks": []})
            continue
        factors = compute_pit_factors(sym, events, closes)
        factor_series = factors.set_index("trade_date")["adj_factor"]
        trade_dates = factor_series.index
        checks: List[Dict[str, Any]] = []
        for _, row in events.iterrows():
            ex = pd.Timestamp(row["ex_date"])
            if ex < start_ts or ex > end_ts:
                continue
            announce = pd.Timestamp(row["announce_date"]) if pd.notna(row["announce_date"]) else ex
            pos = int(np.searchsorted(trade_dates.to_numpy(), np.datetime64(ex), side="left"))
            if pos >= len(trade_dates):
                continue
            eff_date = trade_dates[pos]
            prev_dates = trade_dates[trade_dates < ex]
            if len(prev_dates) == 0:
                continue
            prev_date = prev_dates[-1]
            p_prev = float(closes[closes.index <= prev_date].iloc[-1])
            cash = _num(row, "cash_div")
            bonus = _num(row, "bonus_share")
            pg_price = _num(row, "peigu_price")
            pg_share = _num(row, "peigu_share")
            p_theo = (p_prev - cash + pg_price * pg_share) / (1.0 + bonus + pg_share)
            if p_theo <= 0 or announce > ex:
                continue
            expected_ratio = p_prev / p_theo
            actual_ratio = float(factor_series.loc[eff_date] / factor_series.loc[prev_date])
            checks.append(
                {
                    "announce_date": str(announce.date()),
                    "ex_date": str(ex.date()),
                    "effective_trade_date": str(eff_date.date()),
                    "cash_div": cash,
                    "bonus_share": bonus,
                    "peigu_price": pg_price,
                    "peigu_share": pg_share,
                    "prev_close": round(p_prev, 6),
                    "theoretical_price": round(p_theo, 6),
                    "expected_ratio": round(expected_ratio, 8),
                    "actual_factor_ratio": round(actual_ratio, 8),
                    "announce_le_ex": bool(announce <= ex),
                    "matched": bool(abs(actual_ratio - expected_ratio) <= 1e-6 * max(1.0, expected_ratio)),
                }
            )
        if not checks:
            continue
        results.append(
            {
                "symbol": sym,
                "events_skipped_by_pit": factors.attrs.get("skipped_events", []),
                "checks": checks[:5],
                "check_count_in_window": len(checks),
                "all_matched": all(c["matched"] and c["announce_le_ex"] for c in checks),
                "factor_min": float(factors["adj_factor"].min()),
                "factor_max": float(factors["adj_factor"].max()),
            }
        )
        if sleep > 0:
            time.sleep(sleep)
    verified = [r for r in results if r.get("checks")]
    payload = {
        "status": "ok" if verified and all(r.get("all_matched") for r in verified) else "failed",
        "window": [start, end],
        "verified_symbols": len(verified),
        "all_matched": bool(verified and all(r.get("all_matched") for r in verified)),
        "results": results,
        "generated_at": _now(),
    }
    _atomic_write_json(aux_dir / "factor_verification.json", payload)
    return payload


def export_daily_bars(
    aux_dir: Path,
    output: Path,
    *,
    db_path: Path = DEFAULT_SQLITE_PATH,
    source: str = "auto",
    start: str = TRAIN_WINDOW_START,
    end: str = TRAIN_WINDOW_END,
    symbols: Optional[Sequence[str]] = None,
    allow_blocked: bool = False,
) -> Dict[str, Any]:
    """从统一 canonical cache 导出 daily_bars CSV（评估层 --bars 与模型层共用同一份数据）。

    默认剔除 PIT 因子未覆盖的 blocked_symbols，避免下游把回退的 1.0 当真实复权因子。
    """
    aux_dir = Path(aux_dir).expanduser()
    if source == "auto":
        bars_dir = aux_dir / "bars"
        use_cache = bars_dir.is_dir() and any(bars_dir.glob("*.csv"))
        src: Any = "cache" if use_cache else str(Path(db_path).expanduser())
    elif source == "cache":
        src = "cache"
    else:
        src = str(Path(db_path).expanduser())
    bars = load_daily_bars(src, start=start, end=end, symbols=symbols, aux_dir=aux_dir)
    blocked = list(bars.attrs.get("source_report", {}).get("blocked_symbols", []))
    excluded: List[str] = []
    if blocked and not allow_blocked:
        excluded = blocked
        bars = filter_trainable_bars(bars)
        if bars.empty:
            raise ValueError(f"剔除 {len(excluded)} 只 PIT 因子未覆盖标的后无可导出数据")
    audit = leakage_audit(bars, DataConfig())
    if len(bars) and not all(audit.values()):
        failed = [k for k, v in audit.items() if not v]
        raise ValueError(f"leakage_audit 未全绿，禁止导出训练数据: {failed}")
    out = bars.copy()
    for col in ("trade_date", "delisted_date"):
        dt = pd.to_datetime(out[col], errors="coerce")
        out[col] = dt.dt.strftime("%Y-%m-%d")
    _df_to_csv(out, Path(output))
    warnings_list = list(bars.attrs.get("source_report", {}).get("warnings", []))
    if excluded:
        warnings_list.append(
            f"[klinefm][export] 已剔除 {len(excluded)} 只 PIT 因子未覆盖标的（如 {', '.join(excluded[:5])}），"
            "禁止将其回退因子 1.0 当作真实 PIT 因子"
        )
    return {
        "status": "ok",
        "output": str(output),
        "source": src,
        "rows": int(len(bars)),
        "symbols": int(bars["symbol"].nunique()),
        "window": [start, end],
        "leakage_audit": audit,
        "warnings": warnings_list,
        "blocked_symbols": [s for s in blocked if s in set(bars["symbol"].unique())],
        "excluded_blocked_symbols": excluded,
        "allow_blocked": bool(allow_blocked),
    }


def _cli_symbols(values: Optional[Sequence[str]], symbols_file: Optional[str]) -> List[str]:
    out = list(values or [])
    if symbols_file:
        out.extend(
            line.strip() for line in Path(symbols_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="KLineFM 全市场数据回补与覆盖报告")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("backfill", help="按步骤回补（支持断点续传）")
    p.add_argument("--aux-dir", default=str(DEFAULT_AUX_DIR))
    p.add_argument("--sqlite", default=str(DEFAULT_SQLITE_PATH))
    p.add_argument("--steps", default="bench,delist,tdx_probe")
    p.add_argument("--symbols", nargs="*", default=[])
    p.add_argument("--symbols-file", default=None)
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default="2026-12-31")
    p.add_argument("--limit", type=int, default=0, help="因子/日线回补的最大标的数（0=全市场）")
    p.add_argument("--workers", type=int, default=1, help="factors 并发 worker 数")
    p.add_argument("--factor-start", default=DEFAULT_FACTOR_START, help="因子分片输出起始日期（空串=全历史）")
    p.add_argument("--no-cache-bars", action="store_true", help="factors 时不落盘 bars/ 缓存")
    p.add_argument("--force", action="store_true")
    p.add_argument("--sleep", type=float, default=0.1)

    r = sub.add_parser("report", help="生成数据覆盖与来源报告")
    r.add_argument("--aux-dir", default=str(DEFAULT_AUX_DIR))
    r.add_argument("--sqlite", default=str(DEFAULT_SQLITE_PATH))
    r.add_argument("--start", default=None)
    r.add_argument("--end", default=None)
    r.add_argument("--train-start", default=TRAIN_WINDOW_START)
    r.add_argument("--train-end", default=TRAIN_WINDOW_END)
    r.add_argument("--output", default=None)

    t = sub.add_parser("probe-tdx", help="单独探测 TDX 行情服务器")
    t.add_argument("--aux-dir", default=str(DEFAULT_AUX_DIR))

    v = sub.add_parser("verify-factors", help="抽样核对 PIT 因子跳变与除权除息事件")
    v.add_argument("--aux-dir", default=str(DEFAULT_AUX_DIR))
    v.add_argument("--sqlite", default=str(DEFAULT_SQLITE_PATH))
    v.add_argument("--symbols", nargs="*", default=None)
    v.add_argument("--start", default=TRAIN_WINDOW_START)
    v.add_argument("--end", default=TRAIN_WINDOW_END)
    v.add_argument("--limit", type=int, default=10)

    e = sub.add_parser("export", help="从 canonical cache 导出 daily_bars CSV 供评估/模型共用")
    e.add_argument("--aux-dir", default=str(DEFAULT_AUX_DIR))
    e.add_argument("--sqlite", default=str(DEFAULT_SQLITE_PATH))
    e.add_argument("--output", required=True)
    e.add_argument("--source", default="auto", choices=["auto", "cache", "sqlite"])
    e.add_argument("--start", default=TRAIN_WINDOW_START)
    e.add_argument("--end", default=TRAIN_WINDOW_END)
    e.add_argument("--symbols", nargs="*", default=None)
    e.add_argument("--allow-blocked", action="store_true", help="保留 PIT 因子未覆盖标的（默认剔除，仅限诊断）")

    args = parser.parse_args(argv)
    aux_dir = Path(args.aux_dir).expanduser()
    aux_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "probe-tdx":
        print(json.dumps(probe_tdx(aux_dir), ensure_ascii=False, indent=2))
        return 0
    if args.command == "report":
        report = generate_report(
            aux_dir,
            db_path=Path(args.sqlite).expanduser(),
            start=args.start,
            end=args.end,
            output=Path(args.output).expanduser() if args.output else None,
            train_start=args.train_start,
            train_end=args.train_end,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        return 0
    if args.command == "verify-factors":
        result = verify_factor_samples(
            aux_dir,
            symbols=args.symbols,
            db_path=Path(args.sqlite).expanduser(),
            start=args.start,
            end=args.end,
            limit=args.limit,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    if args.command == "export":
        result = export_daily_bars(
            aux_dir,
            Path(args.output).expanduser(),
            db_path=Path(args.sqlite).expanduser(),
            source=args.source,
            start=args.start,
            end=args.end,
            symbols=args.symbols,
            allow_blocked=args.allow_blocked,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    syms = _cli_symbols(args.symbols, args.symbols_file)
    if not syms and any(step in ("factors", "bars") for step in steps):
        syms = enumerate_market_symbols(aux_dir, Path(args.sqlite).expanduser())
    if args.limit > 0:
        syms = syms[:args.limit]
    summary: Dict[str, Any] = {}
    factor_start = args.factor_start or None
    for step in steps:
        if step == "bench":
            summary[step] = backfill_bench(aux_dir, force=args.force)
        elif step == "delist":
            summary[step] = backfill_delisted(aux_dir, force=args.force)
        elif step == "tdx_probe":
            summary[step] = probe_tdx(aux_dir)
        elif step == "factors":
            summary[step] = backfill_pit_factors(
                aux_dir, symbols=syms, db_path=Path(args.sqlite).expanduser(),
                force=args.force, sleep=args.sleep, workers=args.workers,
                factor_start=factor_start, cache_bars=not args.no_cache_bars,
            )
        elif step == "bars":
            summary[step] = backfill_missing_bars(
                aux_dir, symbols=syms, start=args.start, end=args.end,
                db_path=Path(args.sqlite).expanduser(), force=args.force, sleep=args.sleep,
            )
        else:
            parser.error(f"未知步骤: {step}（可选 bench,delist,tdx_probe,factors,bars）")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
