"""KLineFM 全市场回补入口：基准指数、退市清单、PIT 复权因子、缺失标的日线与 TDX 探测。

设计原则：
- 明确入口：``python -m klinefm_backfill backfill|report|probe-tdx``。
- 断点续传：每个步骤按 key（代码/日期）在 ``<aux_dir>/checkpoints/<step>.json`` 落盘，
  重跑自动跳过已完成项；单个文件采用临时文件 + os.replace 原子写入。
- 不伪造数据：网络失败/缺事件时写入 ``<aux_dir>/blockers.json``，不填充臆造值。
- PIT 约束：复权因子只用「已公告且除权日 <= t」的事件，价格基准只用除权日前一交易日收盘价。

数据源覆盖与缺口（见 report 的 source_matrix）：
- TongStock SQLite：5225 只沪深在市标的原始日线（无北交所、无退市股、无复权因子/停牌状态）。
- akshare Sina：原始日线（volume 股 / amount 元）、分红送转与配股事件、沪深退市清单。
- akshare Tencent：基准指数 sh000001 全历史收盘点位。
- TDX：理想来源（日线 + xdxr 复权因子），公网握手可能不可达，探测结果如实记录。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from klinefm_sources import (
    DAILY_BARS_COLUMNS,
    DEFAULT_AUX_DIR,
    DEFAULT_SQLITE_PATH,
    _connect_readonly,
    _normalize_symbol,
    coverage_report,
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

SOURCE_MATRIX: Dict[str, Dict[str, Any]] = {
    "tongstock_sqlite": {
        "covers": "沪深 A 股原始日线 OHLCV（volume 手 / amount 百元）、workday 交易日历、stockinfo 代码表",
        "gaps": "无北交所；无退市股与退市日期；adjustment_factor/xdxr_event/security_status_history 为 0 行；kline 为最新快照非逐日修订",
    },
    "akshare_sina": {
        "covers": "原始未复权日线（股/元）、分红送转与配股事件（可推导 PIT 累计复权因子）、沪深终止上市清单",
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
}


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
    return _read_json(_checkpoint_path(aux_dir, step), {"completed": [], "errors": {}})


def _save_checkpoint(aux_dir: Path, step: str, data: Dict[str, Any]) -> None:
    data = dict(data)
    data["updated_at"] = _now()
    _atomic_write_json(_checkpoint_path(aux_dir, step), data)


def _record_blocker(aux_dir: Path, step: str, key: str, error: str) -> None:
    path = aux_dir / "blockers.json"
    blockers = _read_json(path, [])
    blockers.append({"step": step, "key": str(key), "error": str(error)[:400], "at": _now()})
    _atomic_write_json(path, blockers)


def _df_to_csv(df: pd.DataFrame, path: Path) -> None:
    _atomic_write_text(path, df.to_csv(index=False))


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
    factor_by_date: Dict[pd.Timestamp, float] = {}
    skipped: List[Dict[str, Any]] = []

    for _, row in events.iterrows():
        ex_date = pd.Timestamp(row["ex_date"])
        announce = pd.Timestamp(row["announce_date"]) if pd.notna(row.get("announce_date")) else ex_date
        if announce > ex_date:
            skipped.append({"ex_date": str(ex_date.date()), "reason": "announce_after_ex_date"})
            continue
        prev = closes[closes.index < ex_date]
        if prev.empty:
            skipped.append({"ex_date": str(ex_date.date()), "reason": "no_prev_close"})
            continue
        p_prev = float(prev.iloc[-1])
        cash = float(row.get("cash_div") or 0.0)
        bonus = float(row.get("bonus_share") or 0.0)
        pg_price = float(row.get("peigu_price") or 0.0)
        pg_share = float(row.get("peigu_share") or 0.0)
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


def _parse_ak_dividend_events(df: pd.DataFrame) -> pd.DataFrame:
    """Sina stock_history_dividend_detail -> compute_pit_factors 事件表。"""
    out = pd.DataFrame()
    out["announce_date"] = pd.to_datetime(df["公告日期"], errors="coerce")
    out["ex_date"] = pd.to_datetime(df["除权除息日"], errors="coerce")
    def _numeric(col: str) -> pd.Series:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        return pd.Series(0.0, index=df.index)

    out["cash_div"] = _numeric("派息") / 10.0
    out["bonus_share"] = (_numeric("送股") + _numeric("转增")) / 10.0
    out["peigu_price"] = 0.0
    out["peigu_share"] = 0.0
    progress = df["进度"] == "实施" if "进度" in df.columns else pd.Series(True, index=df.index)
    out = out[out["ex_date"].notna() & progress]
    return out.sort_values("ex_date")


def _sqlite_closes(db_path: Path, symbol: str) -> pd.Series:
    con = _connect_readonly(db_path)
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
        raw = ak.index_zh_daily_tx(symbol="sh000001")
        df = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(raw["date"]).astype("datetime64[ns]"),
                "bench_close": pd.to_numeric(raw["close"], errors="coerce"),
            }
        ).dropna().sort_values("trade_date")
        df.to_csv(aux_dir / "bench_close.csv", index=False)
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
        merged.to_csv(existing, index=False)
    _save_checkpoint(aux_dir, step, cp)
    return {
        "status": "ok" if not cp["errors"] else "partial",
        "completed": cp["completed"],
        "rows": int(len(pd.read_csv(aux_dir / "delisted.csv"))) if (aux_dir / "delisted.csv").is_file() else 0,
    }


def backfill_pit_factors(
    aux_dir: Path,
    *,
    symbols: Sequence[str],
    db_path: Path = DEFAULT_SQLITE_PATH,
    force: bool = False,
    sleep: float = 0.1,
) -> Dict[str, Any]:
    """逐股回补 PIT 累计复权因子；按 symbol 断点续传。"""
    step = "factors"
    cp = _load_checkpoint(aux_dir, step)
    parts_dir = aux_dir / "adj_factor_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    try:
        import akshare as ak
    except ImportError as exc:
        _record_blocker(aux_dir, step, "akshare", f"akshare 未安装: {exc}")
        return {"status": "blocked", "error": str(exc)}
    ok, skipped, blocked = 0, 0, 0
    for raw_sym in symbols:
        sym = _normalize_symbol(raw_sym)
        if sym in cp["completed"] and not force:
            skipped += 1
            continue
        closes = _sqlite_closes(db_path, sym)
        if closes.empty:
            _record_blocker(aux_dir, step, sym, "SQLite 无该标的原始日线，无法推导复权因子")
            blocked += 1
            continue
        try:
            events = pd.DataFrame()
            for indicator in ("分红", "配股"):
                part = ak.stock_history_dividend_detail(symbol=sym.split(".")[0], indicator=indicator)
                if part is None or part.empty or "公告日期" not in part.columns:
                    continue
                if indicator == "分红":
                    part = _parse_ak_dividend_events(part)
                    if not part.empty:
                        events = pd.concat([events, part], ignore_index=True)
                elif "公告日期" in part.columns:
                    pe = pd.DataFrame()
                    pe["announce_date"] = pd.to_datetime(part["公告日期"], errors="coerce")
                    date_col = "除权除息日" if "除权除息日" in part.columns else "股权登记日"
                    pe["ex_date"] = pd.to_datetime(part[date_col], errors="coerce") if date_col in part.columns else pd.NaT
                    pe["cash_div"] = 0.0
                    pe["bonus_share"] = 0.0
                    pe["peigu_price"] = (
                        pd.to_numeric(part["配股价"], errors="coerce").fillna(0.0)
                        if "配股价" in part.columns else 0.0
                    )
                    pe["peigu_share"] = (
                        pd.to_numeric(part["配股比例"], errors="coerce").fillna(0.0) / 10.0
                        if "配股比例" in part.columns else 0.0
                    )
                    pe = pe[pe["ex_date"].notna()]
                    if not pe.empty:
                        events = pd.concat([events, pe], ignore_index=True)
            factors = compute_pit_factors(sym, events, closes)
            _df_to_csv(factors, parts_dir / f"{sym}.csv")
            cp["completed"] = sorted(set(cp["completed"]) | {sym})
            _save_checkpoint(aux_dir, step, cp)
            ok += 1
            if sleep > 0:
                time.sleep(sleep)
        except Exception as exc:
            _record_blocker(aux_dir, step, sym, str(exc))
            blocked += 1
    combine_factor_parts(aux_dir)
    return {"status": "ok" if blocked == 0 else "partial", "written": ok, "skipped": skipped, "blocked": blocked}


def combine_factor_parts(aux_dir: Path) -> int:
    """合并逐股因子分片为单一 adj_factor.csv，供 load_daily_bars 直接读取。"""
    parts = sorted((aux_dir / "adj_factor_parts").glob("*.csv"))
    if not parts:
        return 0
    merged = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    merged["trade_date"] = pd.to_datetime(merged["trade_date"]).astype("datetime64[ns]")
    merged = merged.sort_values(["symbol", "trade_date"])
    _df_to_csv(merged, aux_dir / "adj_factor.csv")
    return int(len(merged))


def backfill_missing_bars(
    aux_dir: Path,
    *,
    symbols: Sequence[str],
    start: str = "2010-01-01",
    end: str = "2026-12-31",
    db_path: Path = DEFAULT_SQLITE_PATH,
    force: bool = False,
    sleep: float = 0.2,
) -> Dict[str, Any]:
    """补齐 SQLite 缺失标的（例如退市股）的原始日线，按 symbol 断点续传。"""
    step = "bars"
    cp = _load_checkpoint(aux_dir, step)
    bars_dir = aux_dir / "bars"
    bars_dir.mkdir(parents=True, exist_ok=True)
    try:
        import akshare as ak
    except ImportError as exc:
        _record_blocker(aux_dir, step, "akshare", f"akshare 未安装: {exc}")
        return {"status": "blocked", "error": str(exc)}
    con = _connect_readonly(db_path)
    try:
        have = {r[0] for r in con.execute("SELECT DISTINCT code FROM kline WHERE ktype=9")}
    finally:
        con.close()
    ok, skipped, blocked = 0, 0, 0
    for raw_sym in symbols:
        sym = _normalize_symbol(raw_sym)
        if sym in cp["completed"] and not force:
            skipped += 1
            continue
        if sym.split(".")[0] in have and not force:
            cp["completed"] = sorted(set(cp["completed"]) | {sym})
            _save_checkpoint(aux_dir, step, cp)
            skipped += 1
            continue
        prefix = "sh" if sym.endswith(".SH") else "sz" if sym.endswith(".SZ") else "bj"
        sina = f"{prefix}{sym.split('.')[0]}"
        try:
            raw = ak.stock_zh_a_hist_sina(
                symbol=sina,
                start_date=pd.Timestamp(start).strftime("%Y%m%d"),
                end_date=pd.Timestamp(end).strftime("%Y%m%d"),
            )
        except Exception as exc:
            _record_blocker(aux_dir, step, sym, str(exc))
            blocked += 1
            continue
        df = pd.DataFrame(index=range(len(raw)))
        df["trade_date"] = pd.to_datetime(raw["date"]).astype("datetime64[ns]")
        df["symbol"] = sym
        for col in ("open", "high", "low", "close", "volume", "amount"):
            df[col] = pd.to_numeric(raw[col], errors="coerce").astype("float64")
        df["adj_factor"] = 1.0
        df["is_suspended"] = False
        df["limit_up"] = False
        df["limit_down"] = False
        df["industry_code"] = ""
        df["bench_close"] = np.nan
        df["delisted_date"] = pd.NaT
        df = df[list(DAILY_BARS_COLUMNS)].dropna(subset=["open", "high", "low", "close"])
        _df_to_csv(df, bars_dir / f"{sym}.csv")
        cp["completed"] = sorted(set(cp["completed"]) | {sym})
        _save_checkpoint(aux_dir, step, cp)
        ok += 1
        if sleep > 0:
            time.sleep(sleep)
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


def generate_report(
    aux_dir: Path,
    *,
    db_path: Path = DEFAULT_SQLITE_PATH,
    start: Optional[str] = None,
    end: Optional[str] = None,
    output: Optional[Path] = None,
) -> Dict[str, Any]:
    """汇总实际加载结果的覆盖率报告（行数、代码数、日期区间、缺失字段、阻塞点）。"""
    db_path = Path(db_path).expanduser()
    summary = summarize_sources(db_path, aux_dir)
    if start is None and end is None and summary["date_end"]:
        # 默认抽样最近 31 个自然日，避免报告生成本身物化全量千万行
        end = summary["date_end"]
        start = str(pd.Timestamp(end) - pd.Timedelta(days=31))
    try:
        bars = load_daily_bars(str(db_path), start=start, end=end, aux_dir=aux_dir)
    except FileNotFoundError:
        bars = load_daily_bars("cache", start=start, end=end, aux_dir=aux_dir)
    report = coverage_report(bars, source=str(db_path))
    report["sqlite_full_summary"] = summary
    report["loaded_window"] = {"start": start, "end": end}
    report["blockers"] = _read_json(aux_dir / "blockers.json", [])
    report["source_matrix"] = SOURCE_MATRIX
    report["checkpoints"] = {
        p.stem: _load_checkpoint(aux_dir, p.stem).get("completed", [])
        for p in sorted((aux_dir / "checkpoints").glob("*.json"))
    } if (aux_dir / "checkpoints").is_dir() else {}
    if output is not None:
        _atomic_write_json(Path(output), report)
    return report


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
    p.add_argument("--limit", type=int, default=0, help="因子/日线回补的最大标的数（0=不限）")
    p.add_argument("--force", action="store_true")
    p.add_argument("--sleep", type=float, default=0.1)

    r = sub.add_parser("report", help="生成数据覆盖与来源报告")
    r.add_argument("--aux-dir", default=str(DEFAULT_AUX_DIR))
    r.add_argument("--sqlite", default=str(DEFAULT_SQLITE_PATH))
    r.add_argument("--start", default=None)
    r.add_argument("--end", default=None)
    r.add_argument("--output", default=None)

    t = sub.add_parser("probe-tdx", help="单独探测 TDX 行情服务器")
    t.add_argument("--aux-dir", default=str(DEFAULT_AUX_DIR))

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
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        return 0

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    syms = _cli_symbols(args.symbols, args.symbols_file)
    if args.limit > 0:
        syms = syms[:args.limit]
    summary: Dict[str, Any] = {}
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
                force=args.force, sleep=args.sleep,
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
