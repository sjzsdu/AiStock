"""KLineFM 数据源适配器、PIT 复权与回补断点续传测试（离线为主）。"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from klinefm_backfill import (
    _clear_blocker,
    _factor_coverage_from_manifest,
    _parse_ak_peigu_events,
    _record_blocker,
    backfill_bench,
    backfill_pit_factors,
    compute_pit_factors,
    enumerate_market_symbols,
    export_daily_bars,
    generate_report,
    probe_tdx,
    verify_factor_samples,
)
from ai_stocks.klinefm import DataConfig, generate_samples, leakage_audit
from klinefm_sources import (
    DAILY_BARS_COLUMNS,
    coverage_report,
    cross_check_bars,
    load_daily_bars,
    summarize_sources,
    verify_with_akshare,
)


def make_sqlite_fixture(db_path: Path, *, with_tables: bool = True) -> None:
    """构造最小 TongStock SQLite fixture：2 只股票 × 6 个交易日。"""
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE kline (
            code TEXT, ktype INTEGER, date TEXT, open REAL, high REAL,
            low REAL, close REAL, volume REAL, amount REAL,
            PRIMARY KEY (code, ktype, date)
        );
        CREATE TABLE stockinfo (
            code TEXT PRIMARY KEY, name TEXT, exchange TEXT, delist_date TEXT DEFAULT ''
        );
        CREATE TABLE workday (unix INTEGER PRIMARY KEY, date TEXT);
        CREATE TABLE adjustment_factor (
            code TEXT NOT NULL, date TEXT NOT NULL, cum_backward REAL NOT NULL DEFAULT 1,
            PRIMARY KEY (code, date)
        );
        CREATE TABLE security_status_history (
            code TEXT, effective_from TEXT, effective_to TEXT, status TEXT
        );
        CREATE TABLE kline_sync_state (
            code TEXT, ktype INTEGER, first_date TEXT, last_date TEXT,
            row_count INTEGER, status TEXT, PRIMARY KEY (code, ktype)
        );
        """
    )
    con.executemany(
        "INSERT INTO stockinfo (code, name, exchange, delist_date) VALUES (?, ?, ?, ?)",
        [("000001", "平安银行", "sz", ""), ("600519", "贵州茅台", "sh", "")],
    )
    dates = ["20250102", "20250103", "20250106", "20250107", "20250108", "20250109"]
    con.executemany("INSERT INTO workday (unix, date) VALUES (?, ?)",
                    [(i, d) for i, d in enumerate(dates)])
    rows = []
    for code, base in (("000001", 10.0), ("600519", 1500.0)):
        prev = base
        for i, d in enumerate(dates):
            # 第 2 天涨停、第 3 天跌停，随后平盘，用于因果涨跌停推导测试
            close = round(prev * 1.1, 2) if i == 1 else round(prev * 0.9, 2) if i == 2 else prev
            rows.append((code, 9, d, close, close + 0.5, close - 0.5, close, 1000.0, 12345.0))
            prev = close
    con.executemany("INSERT INTO kline VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    con.executemany(
        "INSERT INTO kline_sync_state VALUES (?, ?, ?, ?, ?, ?)",
        [("000001", 9, dates[0], dates[-1], len(dates), "ok"),
         ("600519", 9, dates[0], dates[-1], len(dates), "ok")],
    )
    if with_tables:
        con.execute(
            "INSERT INTO adjustment_factor (code, date, cum_backward) VALUES ('600519', '20250106', 1.02)"
        )
    con.commit()
    con.close()


def test_schema_dtypes_units_and_leakage_audit(tmp_path: Path):
    db = tmp_path / "fixture.db"
    make_sqlite_fixture(db)
    df = load_daily_bars(db, start="2025-01-02", end="2025-01-09")

    assert tuple(df.columns) == DAILY_BARS_COLUMNS
    assert str(df["trade_date"].dtype) == "datetime64[ns]"
    assert str(df["delisted_date"].dtype) == "datetime64[ns]"
    assert df["symbol"].dtype == "str"
    assert all(str(df[c].dtype) == "float64" for c in
               ("open", "high", "low", "close", "volume", "amount", "adj_factor", "bench_close"))
    assert all(df[c].dtype == bool for c in ("is_suspended", "limit_up", "limit_down"))
    audit = leakage_audit(df, DataConfig())
    assert audit["schema_complete"] and audit["ohlcv_valid"] and audit["unique_symbol_date"]
    assert audit["pit_adj_factor_present"] and audit["trade_flags_present"]
    assert len(df) == 12
    assert df["symbol"].nunique() == 2
    assert set(df["symbol"]) == {"000001.SZ", "600519.SH"}
    # volume: 手 -> 股, amount: 百元 -> 元
    assert float(df["volume"].iloc[0]) == 100_000.0
    assert float(df["amount"].iloc[0]) == 1_234_500.0
    # SQLite adjustment_factor.cum_backward 生效（asof 2025-01-06 起）
    m = df[df["symbol"] == "600519.SH"].set_index("trade_date")["adj_factor"]
    assert m.loc["2025-01-03"] == 1.0
    assert m.loc["2025-01-06"] == pytest.approx(1.02)
    assert m.loc["2025-01-08"] == pytest.approx(1.02)
    # 因果涨跌停推导：第 2 天涨停、第 3 天跌停
    s = df[df["symbol"] == "000001.SZ"].sort_values("trade_date")
    assert list(s["limit_up"]) == [False, True, False, False, False, False]
    assert list(s["limit_down"]) == [False, False, True, False, False, False]
    rep = coverage_report(df, source=str(db))
    assert rep["rows"] == 12 and rep["symbols"] == 2
    assert rep["date_start"] == "2025-01-02" and rep["date_end"] == "2025-01-09"
    assert "missing_fields" in rep and rep["leakage_audit"] == leakage_audit(df, DataConfig())


def test_readonly_sqlite_not_modified(tmp_path: Path):
    db = tmp_path / "fixture.db"
    make_sqlite_fixture(db)
    before = db.read_bytes()
    load_daily_bars(db)
    assert db.read_bytes() == before


def test_aux_asof_pit_alignment_and_no_future_leak(tmp_path: Path):
    db = tmp_path / "fixture.db"
    make_sqlite_fixture(db, with_tables=False)
    aux = tmp_path / "aux"
    aux.mkdir()
    pd.DataFrame(
        {"trade_date": ["2025-01-02", "2025-01-07"], "bench_close": [3000.0, 3100.0]}
    ).to_csv(aux / "bench_close.csv", index=False)
    pd.DataFrame(
        {
            "trade_date": ["2025-01-03", "2025-01-08"],
            "symbol": ["600519.SH", "600519.SH"],
            "adj_factor": [1.1, 1.3],
        }
    ).to_csv(aux / "adj_factor.csv", index=False)
    pd.DataFrame(
        {"symbol": ["000001.SZ"], "delisted_date": ["2026-06-01"]}
    ).to_csv(aux / "delisted.csv", index=False)
    pd.DataFrame(
        {"trade_date": ["2025-01-06"], "symbol": ["000001.SZ"], "industry_code": ["J66"]}
    ).to_csv(aux / "industry_pit.csv", index=False)
    pd.DataFrame(
        {"trade_date": ["2025-01-07"], "symbol": ["000001.SZ"], "is_suspended": [True]}
    ).to_csv(aux / "security_status.csv", index=False)

    df = load_daily_bars(db, aux_dir=aux)
    m = df.set_index(["symbol", "trade_date"])
    # bench_close asof: 01-02~01-06 -> 3000; 01-07~ -> 3100
    assert m.loc[("000001.SZ", "2025-01-06"), "bench_close"] == 3000.0
    assert m.loc[("000001.SZ", "2025-01-07"), "bench_close"] == 3100.0
    # PIT factor asof: 01-03 的 1.1 不影响 01-02；01-08 的 1.3 不影响 01-07
    assert m.loc[("600519.SH", "2025-01-02"), "adj_factor"] == 1.0
    assert m.loc[("600519.SH", "2025-01-03"), "adj_factor"] == pytest.approx(1.1)
    assert m.loc[("600519.SH", "2025-01-07"), "adj_factor"] == pytest.approx(1.1)
    assert m.loc[("600519.SH", "2025-01-08"), "adj_factor"] == pytest.approx(1.3)
    # PIT 行业与停牌状态
    assert m.loc[("000001.SZ", "2025-01-06"), "industry_code"] == "J66"
    assert m.loc[("000001.SZ", "2025-01-02"), "industry_code"] == ""
    assert bool(m.loc[("000001.SZ", "2025-01-08"), "is_suspended"]) is True
    assert m.loc[("000001.SZ", "2025-01-08"), "delisted_date"].date().isoformat() == "2026-06-01"

    # 补齐退市标的（较早停止交易）后，适配器输出可通过完整 canonical leakage_audit
    full = pd.concat([
        df,
        df[(df["symbol"] == "000001.SZ") & (df["trade_date"] <= "2025-01-06")].assign(
            symbol="000003.SZ", delisted_date=pd.Timestamp("2025-01-08")
        ),
    ], ignore_index=True)
    assert all(leakage_audit(full, DataConfig()).values())


def test_compute_pit_factors_is_causal():
    dates = pd.bdate_range("2024-01-02", periods=10)
    closes = pd.Series(100.0, index=dates)
    events = pd.DataFrame(
        [
            {"ex_date": pd.Timestamp("2024-01-05"), "announce_date": pd.Timestamp("2024-01-04"),
             "cash_div": 2.0, "bonus_share": 0.0, "peigu_price": 0.0, "peigu_share": 0.0},
            {"ex_date": pd.Timestamp("2024-01-10"), "announce_date": pd.Timestamp("2024-01-15"),
             "cash_div": 5.0, "bonus_share": 0.0, "peigu_price": 0.0, "peigu_share": 0.0},
        ]
    )
    f = compute_pit_factors("600519.SH", events, closes)
    series = f.set_index("trade_date")["adj_factor"]
    assert series.loc["2024-01-04"] == 1.0
    assert series.loc["2024-01-05"] == pytest.approx(100.0 / 98.0)
    # 第二条事件公告晚于除权日，被跳过（不可在除权日获知）
    assert series.loc["2024-01-10"] == pytest.approx(100.0 / 98.0)
    assert f.attrs["skipped_events"][0]["reason"] == "announce_after_ex_date"
    # 后见之明检查：追加一个更晚事件不改变更早交易日的 factor
    events2 = pd.concat([events, pd.DataFrame([{
        "ex_date": pd.Timestamp("2024-01-12"), "announce_date": pd.Timestamp("2024-01-11"),
        "cash_div": 1.0, "bonus_share": 0.0, "peigu_price": 0.0, "peigu_share": 0.0,
    }])], ignore_index=True)
    f2 = compute_pit_factors("600519.SH", events2, closes).set_index("trade_date")["adj_factor"]
    assert np.allclose(f2.loc[dates[:7]].to_numpy(), series.loc[dates[:7]].to_numpy())
    assert f2.loc["2024-01-12"] > series.loc["2024-01-12"]


def test_dataframe_source_and_cross_check():
    raw = pd.DataFrame({
        "trade_date": pd.to_datetime(["2025-01-02", "2025-01-03"]),
        "symbol": ["000001.SZ", "000001.SZ"],
        "open": [10.0, 10.1], "high": [10.5, 10.6], "low": [9.9, 10.0], "close": [10.2, 10.3],
        "volume": [1e6, 1.1e6], "amount": [1e7, 1.12e7],
    })
    bars = load_daily_bars(raw)
    assert tuple(bars.columns) == DAILY_BARS_COLUMNS
    assert leakage_audit(bars, DataConfig())["schema_complete"]
    check = cross_check_bars(bars, raw, symbol="000001.SZ")
    assert check["passed"] is True and check["rows_checked"] == 2
    bad = raw.copy()
    bad["close"] += 1.0
    assert cross_check_bars(bars, bad, symbol="000001.SZ")["passed"] is False


def test_adapter_output_feeds_klinefm_pipeline(tmp_path: Path):
    """适配器输出（含退市股与基准）可直接进入 canonical generate_samples。"""
    dates = pd.bdate_range("2020-01-01", periods=160)
    close = 10 + np.sin(np.arange(len(dates)) / 10.0)
    base = pd.DataFrame({
        "trade_date": dates,
        "symbol": "000001.SZ",
        "open": close, "high": close + 0.2, "low": close - 0.2, "close": close,
        "volume": 1e6, "amount": 1e7, "adj_factor": 1.0,
        "is_suspended": False, "limit_up": False, "limit_down": False,
        "industry_code": "", "bench_close": 3000.0,
        "delisted_date": pd.NaT,
    })
    ceased = base.iloc[:130].copy()
    ceased["symbol"] = "000003.SZ"
    ceased["delisted_date"] = pd.Timestamp("2020-07-01")
    aux = tmp_path / "aux"
    aux.mkdir()
    pd.DataFrame({"trade_date": dates.strftime("%Y-%m-%d"), "bench_close": 3000.0}).to_csv(
        aux / "bench_close.csv", index=False
    )
    frame = load_daily_bars(pd.concat([base, ceased], ignore_index=True), aux_dir=aux)
    assert all(leakage_audit(frame, DataConfig(
        train_end="2021-01-01", val_end="2022-01-01", test_end="2023-01-01"
    )).values())
    cfg = DataConfig(window_len=120, train_end="2021-01-01", val_end="2022-01-01", test_end="2023-01-01")
    X, y, meta, spec = generate_samples(frame, cfg, "train")
    assert X.shape[0] > 0 and X.shape[1:] == (120, 10)
    assert set(y) == {"excess", "max_dd", "future_vol"}
    assert len(meta) == len(X) and bool(spec.quantiles)


def test_backfill_checkpoint_resume_and_blocker(tmp_path: Path, monkeypatch):
    """网络失败写入 blockers；重跑跳过已完成 checkpoint。"""
    calls = {"n": 0}

    class FlakyAk:
        @staticmethod
        def index_zh_daily_tx(symbol):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionError("network down")
            return pd.DataFrame({"date": ["2025-01-02", "2025-01-03"], "close": [3000.0, 3010.0]})

    monkeypatch.setitem(__import__("sys").modules, "akshare", FlakyAk)
    aux = tmp_path / "aux"
    first = backfill_bench(aux)
    assert first["status"] == "blocked"
    blockers = json.loads((aux / "blockers.json").read_text())
    assert blockers[-1]["step"] == "bench" and "network down" in blockers[-1]["error"]
    second = backfill_bench(aux)
    assert second["status"] == "ok" and second["rows"] == 2
    third = backfill_bench(aux)
    assert third["status"] == "skipped"
    assert (aux / "bench_close.csv").is_file()

    # 因子步骤检查点：同一批 symbol 重跑时不再调用 akshare
    db = tmp_path / "fixture.db"
    make_sqlite_fixture(db, with_tables=False)
    factor_calls = {"n": 0}

    class DivAk:
        @staticmethod
        def stock_history_dividend_detail(symbol, indicator):
            if indicator == "分红":
                factor_calls["n"] += 1
                return pd.DataFrame({
                    "公告日期": ["2024-12-30"], "送股": [0], "转增": [0], "派息": [10.0],
                    "进度": ["实施"], "除权除息日": ["2025-01-06"],
                })
            return pd.DataFrame()

    monkeypatch.setitem(__import__("sys").modules, "akshare", DivAk)
    r1 = backfill_pit_factors(aux, symbols=["000001"], db_path=db, sleep=0)
    assert r1["written"] == 1 and r1["blocked"] == 0
    r2 = backfill_pit_factors(aux, symbols=["000001"], db_path=db, sleep=0)
    assert r2["skipped"] == 1 and factor_calls["n"] == 1
    f = pd.read_csv(aux / "adj_factor.csv")
    assert f.loc[f["symbol"] == "000001.SZ", "adj_factor"].max() > 1.0


def test_report_and_tdx_probe_blocker(tmp_path: Path, monkeypatch):
    db = tmp_path / "fixture.db"
    make_sqlite_fixture(db, with_tables=False)
    aux = tmp_path / "aux"
    monkeypatch.setattr("socket.create_connection", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("blocked")))
    assert probe_tdx(aux)["status"] == "blocked"
    rep = generate_report(aux, db_path=db)
    assert rep["sqlite_full_summary"]["rows"] == 12
    assert rep["sqlite_full_summary"]["symbols"] == 2
    assert rep["leakage_audit"]["schema_complete"] and rep["leakage_audit"]["ohlcv_valid"]
    assert any(b["step"] == "tdx_probe" for b in rep["blockers"])
    assert summarize_sources(db)["date_start"] == "2025-01-02"


@pytest.mark.skipif(
    not (Path.home() / ".tongstock" / "cache" / "tongstock.db").is_file(),
    reason="本机无 TongStock SQLite",
)
def test_local_sqlite_integration_and_akshare_crosscheck():
    """真实本地 SQLite：schema、leakage_audit 与 akshare 抽样核对（兼容全量/精简快照）。"""
    db = Path.home() / ".tongstock" / "cache" / "tongstock.db"
    aux = Path("klinefm_cache")
    has_aux = (aux / "bench_close.csv").is_file() and (aux / "delisted.csv").is_file()
    summary = summarize_sources(db)
    df = load_daily_bars(db, start="2025-12-01", end="2025-12-31", aux_dir=aux if has_aux else None)
    assert tuple(df.columns) == DAILY_BARS_COLUMNS
    audit = leakage_audit(df, DataConfig())
    assert audit["schema_complete"] and audit["ohlcv_valid"] and audit["unique_symbol_date"]
    assert len(df) > 0
    if summary["symbols"] > 1000:
        # 全量快照（agent 侧 16.8M 行 / 5000+ 代码）
        assert len(df) > 100_000 and df["symbol"].nunique() > 5000
        if has_aux:
            assert all(audit.values())
    else:
        # 精简快照（本机 27 只）不伪造成全市场，只核对结构与抽样口径
        assert df["symbol"].nunique() <= summary["symbols"]
    pytest.importorskip("akshare")
    sym = "000001.SZ" if "000001.SZ" in set(df["symbol"]) else str(df["symbol"].iloc[0])
    try:
        check = verify_with_akshare(df, sym, "2025-12-01", "2025-12-31")
    except Exception as exc:  # 网络不可达时跳过，不作为离线测试失败
        pytest.skip(f"akshare 网络不可达: {exc}")
    assert check["passed"] is True
    assert check["rows_checked"] >= 5
    assert check["price_max_abs_diff"]["close"] < 0.02


def test_empty_window_returns_full_schema(tmp_path: Path):
    """WAN-495 复审 #1：空窗口必须返回带完整 schema/dtype 的空 DataFrame。"""
    db = tmp_path / "fixture.db"
    make_sqlite_fixture(db)
    df = load_daily_bars(db, start="2030-01-01", end="2030-01-31")
    assert len(df) == 0
    assert tuple(df.columns) == DAILY_BARS_COLUMNS
    assert str(df["trade_date"].dtype) == "datetime64[ns]"
    assert str(df["delisted_date"].dtype) == "datetime64[ns]"
    assert all(str(df[c].dtype) == "float64" for c in
               ("open", "high", "low", "close", "volume", "amount", "adj_factor", "bench_close"))
    assert all(df[c].dtype == bool for c in ("is_suspended", "limit_up", "limit_down"))
    assert df["symbol"].dtype == "str"
    rep = coverage_report(df)
    assert rep["rows"] == 0 and rep["symbols"] == 0 and rep["missing_columns"] == []
    assert rep["date_start"] is None and rep["date_end"] is None
    assert rep["trainable"] is False
    assert leakage_audit(df, DataConfig())["schema_complete"] is True

    raw = pd.DataFrame({
        "trade_date": pd.to_datetime(["2025-01-02"]),
        "symbol": ["000001.SZ"],
        "open": [10.0], "high": [10.5], "low": [9.5], "close": [10.2],
        "volume": [1e6], "amount": [1e7],
    })
    empty = load_daily_bars(raw, start="2030-01-01", end="2030-01-31")
    assert len(empty) == 0 and tuple(empty.columns) == DAILY_BARS_COLUMNS
    assert str(empty["trade_date"].dtype) == "datetime64[ns]"


def test_partial_pit_factor_coverage_warns_and_lists_blocked(tmp_path: Path):
    """WAN-495 复审 #2：pit_factor_coverage < 1 时必须显式告警并列出不可得标的。"""
    db = tmp_path / "fixture.db"
    make_sqlite_fixture(db, with_tables=False)
    aux = tmp_path / "aux"
    aux.mkdir()
    dates = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09"]
    pd.DataFrame({"trade_date": dates, "bench_close": 3000.0}).to_csv(
        aux / "bench_close.csv", index=False
    )
    # 只给 600519 提供因子，000001 完全缺失 -> 覆盖率 0.5
    pd.DataFrame({
        "trade_date": dates,
        "symbol": ["600519.SH"] * len(dates),
        "adj_factor": [1.0] * len(dates),
    }).to_csv(aux / "adj_factor.csv", index=False)

    with pytest.warns(RuntimeWarning) as record:
        df = load_daily_bars(db, aux_dir=aux)
    prov = df.attrs["provenance"]
    assert prov["pit_factor_coverage"] == pytest.approx(0.5)
    assert "000001.SZ" in prov["pit_factor_uncovered_symbols"]
    assert "600519.SH" not in prov["pit_factor_uncovered_symbols"]
    assert prov["degraded_fields"]["adj_factor"]["status"] == "partial"
    assert any("adj_factor" in str(w.message) and "partial" in str(w.message) for w in record)
    # 缺失部分虽回退 1.0 但被显式标记，不能伪装成真实 PIT 因子
    assert df[df["symbol"] == "000001.SZ"]["adj_factor"].eq(1.0).all()
    rep = coverage_report(df)
    assert rep["pit_factor_coverage"] == pytest.approx(0.5)
    assert rep["blocked_symbols"] == ["000001.SZ"]
    assert "adj_factor" in rep["missing_fields"]
    assert rep["trainable"] is False
    assert any("adj_factor" in w for w in rep["warnings"])


def test_sqlite_partial_adjustment_factor_warns(tmp_path: Path):
    db = tmp_path / "fixture.db"
    make_sqlite_fixture(db, with_tables=True)
    with pytest.warns(RuntimeWarning, match="adj_factor"):
        df = load_daily_bars(db, start="2025-01-02", end="2025-01-09")
    prov = df.attrs["provenance"]
    assert prov["pit_factor_coverage"] == pytest.approx(4.0 / 12.0)
    assert "000001.SZ" in prov["pit_factor_uncovered_symbols"]
    m = df[df["symbol"] == "600519.SH"].set_index("trade_date")["adj_factor"]
    assert m.loc["2025-01-03"] == 1.0
    assert m.loc["2025-01-06"] == pytest.approx(1.02)


def test_missing_industry_and_suspended_are_marked_degraded(tmp_path: Path):
    db = tmp_path / "fixture.db"
    make_sqlite_fixture(db, with_tables=False)
    aux = tmp_path / "aux"
    aux.mkdir()
    pd.DataFrame({"trade_date": ["2025-01-02"], "bench_close": [3000.0]}).to_csv(
        aux / "bench_close.csv", index=False
    )
    pd.DataFrame({"symbol": ["000001.SZ"], "delisted_date": ["2026-01-01"]}).to_csv(
        aux / "delisted.csv", index=False
    )
    dates = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09"]
    pd.DataFrame({
        "trade_date": dates + dates,
        "symbol": ["000001.SZ"] * 6 + ["600519.SH"] * 6,
        "adj_factor": [1.0] * 12,
    }).to_csv(aux / "adj_factor.csv", index=False)
    with pytest.warns(RuntimeWarning):
        df = load_daily_bars(db, aux_dir=aux)
    degraded = df.attrs["provenance"]["degraded_fields"]
    assert degraded["industry_code"]["status"] == "missing"
    assert degraded["is_suspended"]["status"] == "missing"
    assert degraded["limit_flags"]["status"] == "derived"
    rep = coverage_report(df)
    assert "limit_flags" in rep["missing_fields"]
    assert "industry_code" in rep["missing_fields"]
    assert "is_suspended" in rep["missing_fields"]
    assert "industry_code" in rep["warnings"][0] or any("industry_code" in w for w in rep["warnings"])


def test_peigu_events_parsed_and_applied():
    raw = pd.DataFrame({
        "公告日期": ["2000-10-23"],
        "配股方案": [3],
        "配股价格": [8],
        "除权日": ["2000-11-06"],
        "股权登记日": ["2000-11-03"],
    })
    events = _parse_ak_peigu_events(raw)
    assert len(events) == 1
    assert events.iloc[0]["peigu_share"] == pytest.approx(0.3)
    assert events.iloc[0]["peigu_price"] == pytest.approx(8.0)
    assert str(events.iloc[0]["ex_date"].date()) == "2000-11-06"
    dates = pd.bdate_range("2000-10-30", periods=10)
    closes = pd.Series(10.0, index=dates)
    f = compute_pit_factors("000001.SZ", events, closes).set_index("trade_date")["adj_factor"]
    theo = (10.0 + 8.0 * 0.3) / 1.3
    assert f.loc["2000-11-03"] == 1.0
    assert f.loc["2000-11-06"] == pytest.approx(10.0 / theo)


def _fake_full_akshare():
    class FullAk:
        @staticmethod
        def stock_zh_a_hist_sina(symbol, start_date=None, end_date=None):
            dates = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09"]
            closes = [10.0, 10.0, 9.0, 9.0, 9.0, 9.0]
            return pd.DataFrame({
                "date": dates,
                "open": closes,
                "high": [c + 0.2 for c in closes],
                "low": [c - 0.2 for c in closes],
                "close": closes,
                "volume": [1_000_000.0] * 6,
                "amount": [10_000_000.0] * 6,
            })

        @staticmethod
        def stock_history_dividend_detail(symbol, indicator):
            if indicator == "分红":
                return pd.DataFrame()
            return pd.DataFrame({
                "公告日期": ["2024-12-30"],
                "配股方案": [3],
                "配股价格": [5],
                "除权日": ["2025-01-06"],
                "股权登记日": ["2025-01-03"],
            })

    return FullAk


def test_factor_backfill_caches_bars_and_handles_peigu(tmp_path: Path, monkeypatch):
    db = tmp_path / "fixture.db"
    make_sqlite_fixture(db, with_tables=False)
    monkeypatch.setitem(sys.modules, "akshare", _fake_full_akshare())
    aux = tmp_path / "aux"
    res = backfill_pit_factors(aux, symbols=["000001"], db_path=db, sleep=0)
    assert res["written"] == 1 and res["blocked"] == 0
    assert (aux / "bars" / "000001.SZ.csv").is_file()
    assert (aux / "adj_factor.csv").is_file()
    part = pd.read_csv(aux / "adj_factor_parts" / "000001.SZ.csv", parse_dates=["trade_date"])
    m = part.set_index("trade_date")["adj_factor"]
    theo = (10.0 + 5.0 * 0.3) / 1.3
    assert m.loc["2025-01-03"] == 1.0
    assert m.loc["2025-01-06"] == pytest.approx(10.0 / theo)
    manifest = json.loads((aux / "factors_manifest.json").read_text())
    assert manifest["000001.SZ"]["events_applied"] == 1
    assert manifest["000001.SZ"]["events_source"].startswith("akshare")

    # 子集 --force 不得清空其它标的的覆盖记录
    manifest["600000.SH"] = {"status": "ok", "rows_train": 1, "factor_rows_train": 1}
    (aux / "factors_manifest.json").write_text(json.dumps(manifest))
    backfill_pit_factors(aux, symbols=["000001.SZ"], db_path=db, sleep=0, force=True)
    kept = json.loads((aux / "factors_manifest.json").read_text())
    assert "600000.SH" in kept and "000001.SZ" in kept

    # 抽样核对：公告日 <= 除权日且跳变幅度等于理论除权比
    verify = verify_factor_samples(aux, symbols=["000001.SZ"], limit=1)
    assert verify["all_matched"] is True
    check = verify["results"][0]["checks"][0]
    assert check["announce_date"] == "2024-12-30"
    assert check["ex_date"] == "2025-01-06"
    assert check["matched"] is True


def test_enumerate_symbols_and_export_daily_bars(tmp_path: Path):
    db = tmp_path / "fixture.db"
    make_sqlite_fixture(db, with_tables=False)
    aux = tmp_path / "aux"
    (aux / "bars").mkdir(parents=True)
    dates = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09"]
    for sym, ds in (("000001.SZ", dates), ("000003.SZ", dates[:3])):
        pd.DataFrame({
            "trade_date": ds,
            "symbol": [sym] * len(ds),
            "open": [10.0] * len(ds), "high": [10.2] * len(ds),
            "low": [9.8] * len(ds), "close": [10.0] * len(ds),
            "volume": [1e6] * len(ds), "amount": [1e7] * len(ds),
        }).to_csv(aux / "bars" / f"{sym}.csv", index=False)
    pd.DataFrame({"trade_date": dates, "bench_close": [3000.0] * len(dates)}).to_csv(
        aux / "bench_close.csv", index=False
    )
    pd.DataFrame({
        "symbol": ["000001.SZ"] * 6 + ["000003.SZ"] * 3,
        "trade_date": dates + dates[:3],
        "adj_factor": [1.0] * 9,
    }).to_csv(aux / "adj_factor.csv", index=False)
    pd.DataFrame({"symbol": ["000003.SZ"], "delisted_date": ["2025-01-08"]}).to_csv(
        aux / "delisted.csv", index=False
    )
    assert {"000001.SZ", "600519.SH", "000003.SZ"} <= set(enumerate_market_symbols(aux, db))

    out = aux / "daily_bars.csv"
    with pytest.warns(RuntimeWarning):
        result = export_daily_bars(aux, out, source="cache", start="2025-01-01", end="2025-01-31")
    assert result["status"] == "ok"
    assert result["rows"] == 9 and result["symbols"] == 2
    assert all(result["leakage_audit"].values())
    exported = pd.read_csv(out)
    assert set(DAILY_BARS_COLUMNS).issubset(exported.columns)
    assert exported["trade_date"].iloc[0] == "2025-01-02"


def test_blocker_upsert_and_clear(tmp_path: Path):
    _record_blocker(tmp_path, "factors", "000001.SZ", "timeout")
    _record_blocker(tmp_path, "factors", "000001.SZ", "parse error")
    blockers = json.loads((tmp_path / "blockers.json").read_text())
    assert len(blockers) == 1 and blockers[0]["error"] == "parse error"
    _clear_blocker(tmp_path, "factors", "000001.SZ")
    assert json.loads((tmp_path / "blockers.json").read_text()) == []


def test_factor_coverage_counts_blocked_symbol_bars(tmp_path: Path):
    (tmp_path / "bars").mkdir()
    pd.DataFrame({"trade_date": ["2020-01-02", "2020-01-03"]}).to_csv(
        tmp_path / "bars" / "000001.SZ.csv", index=False
    )
    pd.DataFrame({"trade_date": ["2020-01-02", "2020-01-03", "2020-01-06"]}).to_csv(
        tmp_path / "bars" / "000002.SZ.csv", index=False
    )
    manifest = {
        "000001.SZ": {"status": "ok", "rows_train": 2, "factor_rows_train": 2},
        "000002.SZ": {"status": "blocked", "error": "parse error"},
    }
    (tmp_path / "factors_manifest.json").write_text(json.dumps(manifest))
    cov = _factor_coverage_from_manifest(tmp_path, "2011-01-01", "2026-01-01")
    assert cov["symbol_days_total"] == 5
    assert cov["symbol_days_covered"] == 2
    assert cov["coverage"] == pytest.approx(0.4)
    assert cov["blocked_symbols"] == ["000002.SZ"]
    assert not cov["passed"]


def test_unordered_input_does_not_leak_future_pit_factor(tmp_path: Path):
    """乱序行不得把除权日之后的因子回填到除权日之前（未来函数泄漏回归）。"""
    aux = tmp_path / "aux"
    aux.mkdir()
    dates = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"]
    pd.DataFrame({"trade_date": dates, "bench_close": [3000.0] * 4}).to_csv(
        aux / "bench_close.csv", index=False
    )
    pd.DataFrame({
        "trade_date": ["2025-01-06"],
        "symbol": ["000001.SZ"],
        "adj_factor": [2.0],
    }).to_csv(aux / "adj_factor.csv", index=False)
    raw = pd.DataFrame({
        "trade_date": pd.to_datetime(["2025-01-06", "2025-01-02", "2025-01-03", "2025-01-07"]),
        "symbol": ["000001.SZ"] * 4,
        "open": [10.0] * 4, "high": [10.5] * 4, "low": [9.5] * 4, "close": [10.2] * 4,
        "volume": [1e6] * 4, "amount": [1e7] * 4,
    })
    with pytest.warns(RuntimeWarning):
        df = load_daily_bars(raw, aux_dir=aux)
    by_date = df.set_index("trade_date")["adj_factor"]
    assert by_date.loc["2025-01-02"] == 1.0
    assert by_date.loc["2025-01-03"] == 1.0
    assert by_date.loc["2025-01-06"] == pytest.approx(2.0)
    assert by_date.loc["2025-01-07"] == pytest.approx(2.0)
    prov = df.attrs["provenance"]
    assert prov["pit_factor_coverage"] == pytest.approx(0.5)
    assert "000001.SZ" in prov["pit_factor_uncovered_symbols"]
    rep = coverage_report(df)
    assert rep["blocked_symbols"] == ["000001.SZ"]
    assert rep["trainable"] is False


def test_export_excludes_pit_factor_blocked_symbols(tmp_path: Path):
    """部分覆盖导出默认剔除被阻断标的，避免下游把回退 1.0 当成真实 PIT 因子。"""
    db = tmp_path / "fixture.db"
    make_sqlite_fixture(db, with_tables=False)
    with sqlite3.connect(db) as con:
        con.execute("INSERT INTO stockinfo VALUES ('000002', '万科A', 'sz', '')")
        raw_dates = ["20250102", "20250103", "20250106", "20250107", "20250108"]
        con.executemany(
            "INSERT INTO kline VALUES (?, 9, ?, ?, ?, ?, ?, ?, ?)",
            [("000002", d, 10.0, 10.5, 9.5, 10.0, 1000.0, 12345.0) for d in raw_dates],
        )
    aux = tmp_path / "aux"
    aux.mkdir()
    dates = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09"]
    pd.DataFrame({"trade_date": dates, "bench_close": 3000.0}).to_csv(
        aux / "bench_close.csv", index=False
    )
    pd.DataFrame({"symbol": ["000002.SZ"], "delisted_date": ["2025-01-09"]}).to_csv(
        aux / "delisted.csv", index=False
    )
    # 仅给 600519.SH / 000002.SZ 因子，000001.SZ 为 blocked
    pd.DataFrame({
        "trade_date": dates + dates[:5],
        "symbol": ["600519.SH"] * 6 + ["000002.SZ"] * 5,
        "adj_factor": [1.0] * 11,
    }).to_csv(aux / "adj_factor.csv", index=False)

    out = aux / "daily_bars.csv"
    with pytest.warns(RuntimeWarning):
        result = export_daily_bars(aux, out, source="sqlite", db_path=db, start="2025-01-01", end="2025-01-31")
    assert result["excluded_blocked_symbols"] == ["000001.SZ"]
    assert result["blocked_symbols"] == []
    assert all(result["leakage_audit"].values())
    exported = pd.read_csv(out)
    assert set(exported["symbol"].unique()) == {"600519.SH", "000002.SZ"}
    assert len(exported) == 11
    assert any("已剔除" in w for w in result["warnings"])

    with pytest.warns(RuntimeWarning):
        allowed = export_daily_bars(
            aux, out, source="sqlite", db_path=db, start="2025-01-01", end="2025-01-31", allow_blocked=True
        )
    assert allowed["allow_blocked"] is True
    assert allowed["blocked_symbols"] == ["000001.SZ"]
    assert set(pd.read_csv(out)["symbol"].unique()) == {"000001.SZ", "600519.SH", "000002.SZ"}


def test_trainable_true_with_full_pit_coverage_despite_advisory_degradations(tmp_path: Path):
    """全覆盖且无 blocked 时 trainable 为 True，同时保留降级提示。"""
    db = tmp_path / "fixture.db"
    make_sqlite_fixture(db, with_tables=False)
    with sqlite3.connect(db) as con:
        con.execute("DELETE FROM kline WHERE code='000001' AND date='20250109'")
    aux = tmp_path / "aux"
    aux.mkdir()
    dates = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09"]
    pd.DataFrame({"trade_date": dates, "bench_close": 3000.0}).to_csv(
        aux / "bench_close.csv", index=False
    )
    pd.DataFrame({"symbol": ["000001.SZ"], "delisted_date": ["2025-01-09"]}).to_csv(
        aux / "delisted.csv", index=False
    )
    pd.DataFrame({
        "trade_date": dates + dates,
        "symbol": ["000001.SZ"] * 6 + ["600519.SH"] * 6,
        "adj_factor": [1.0] * 12,
    }).to_csv(aux / "adj_factor.csv", index=False)
    with pytest.warns(RuntimeWarning):
        df = load_daily_bars(db, aux_dir=aux)
    rep = coverage_report(df)
    assert rep["pit_factor_coverage"] == 1.0
    assert rep["blocked_symbols"] == []
    assert rep["trainable"] is True
    assert all(rep["leakage_audit"].values())
    assert any("limit_flags" in w for w in rep["warnings"])
    assert any("industry_code" in w for w in rep["warnings"])
    assert any("is_suspended" in w for w in rep["warnings"])
