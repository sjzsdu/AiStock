"""KLineFM 评估框架测试：消费生产数据层 ai_stocks.klinefm.data、指标口径、T+1 回测、可复现性。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai_stocks.klinefm.data import DataConfig
from ai_stocks.klinefm.synthetic import make_synthetic_bars
from ai_stocks.klinefm_eval import (
    BacktestConfig,
    BaselineSignalStrategy,
    LeakageAuditError,
    SampleSet,
    daily_rank_ic,
    evaluate_baselines,
    load_klinefm_data_module,
    quantile_label_metrics,
    rank_ic_summary,
    run_backtest,
    run_leakage_audit,
    signal_metrics,
    to_jsonable,
)
from ai_stocks.klinefm_eval.__main__ import main as cli_main
from ai_stocks.klinefm_eval.backtest import buy_and_hold_backtest
from ai_stocks.klinefm_eval.baselines import (
    moving_average_cross,
    momentum_20d,
    reversal_5d,
)
from ai_stocks.klinefm_eval.walk_forward import (
    _fold_cfg,
    plan_walk_forward_folds,
)


@pytest.fixture(scope="module")
def klinefm_module():
    return load_klinefm_data_module()


@pytest.fixture(scope="module")
def synthetic_bars():
    return make_synthetic_bars(n_symbols=6, n_days=560, seed=42, start="2019-01-01")


def _toy_bars(price_overrides: dict[tuple[str, int], dict[str, float]] | None = None) -> pd.DataFrame:
    """4 只股票、4 个交易日的简易行情，便于手算 T+1 与成本。"""
    dates = pd.bdate_range("2020-01-01", periods=4)
    symbols = ["A", "B", "C", "D"]
    base = {0: 10.0, 1: 10.0, 2: 10.0, 3: 10.0}
    rows = []
    for symbol in symbols:
        for i, date in enumerate(dates):
            px = base.get(i, 10.0)
            row = {
                "trade_date": date, "symbol": symbol, "open": px, "high": px,
                "low": px, "close": px, "volume": 1e5, "adj_factor": 1.0,
                "is_suspended": False, "limit_up": False, "limit_down": False,
                "bench_close": 100.0, "delisted_date": pd.NaT,
            }
            if price_overrides and (symbol, i) in price_overrides:
                row.update(price_overrides[(symbol, i)])
            rows.append(row)
    df = pd.DataFrame(rows)
    df["amount"] = df["volume"] * df["close"]
    df["industry_code"] = "测试"
    return df


def test_data_adapter_discovers_production_module_and_path_override(klinefm_module):
    assert klinefm_module.__name__ == "ai_stocks.klinefm.data"
    assert hasattr(klinefm_module, "DataConfig")
    assert hasattr(klinefm_module, "generate_samples")
    assert hasattr(klinefm_module, "leakage_audit")

    by_path = load_klinefm_data_module(Path(klinefm_module.__file__))
    assert hasattr(by_path, "DataConfig")
    with pytest.raises(FileNotFoundError):
        load_klinefm_data_module(Path("does_not_exist_klinefm_data.py"))


def test_data_adapter_consumes_klinefm_outputs(klinefm_module, synthetic_bars):
    cfg = klinefm_module.DataConfig(
        window_len=25, horizons=(5,), train_end="2019-10-01",
        val_end="2020-01-01", test_end="2021-01-01", embargo_days=21,
    )
    audit = run_leakage_audit(synthetic_bars, cfg, klinefm_module)
    assert audit and all(audit.values())

    train_output = klinefm_module.generate_samples(synthetic_bars, cfg, "train")
    assert train_output[2].dtype.names == ("symbol", "trade_date")
    train = SampleSet.from_klinefm_output(train_output, horizons=cfg.horizons)
    test_output = klinefm_module.generate_samples(
        synthetic_bars, cfg, "test", label_spec=train.label_spec
    )
    test = SampleSet.from_klinefm_output(test_output, horizons=cfg.horizons)
    assert len(train) > 0 and len(test) > 0
    assert train.X.shape[1:] == (cfg.window_len, 10)
    assert test.excess.shape[1] == 1
    assert np.isfinite(test.labels_for(5)).all()

    raw_train = train_output[2]
    expected_meta = pd.DataFrame({
        "symbol": raw_train["symbol"].astype(str),
        "date": pd.DatetimeIndex(pd.to_datetime(raw_train["trade_date"])).normalize(),
    }).sort_values(["date", "symbol"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(train.meta[["symbol", "date"]], expected_meta)
    assert not train.meta["date"].isna().any()
    assert train.meta["date"].min() >= pd.Timestamp("2019-01-01")
    assert test.meta["date"].min() >= pd.Timestamp("2020-01-01")
    assert test.meta["date"].max() < pd.Timestamp("2021-01-01")

    strategy = BaselineSignalStrategy("momentum_20d").fit(train)
    scores = strategy.score(test)
    assert scores.shape == (len(test),) and np.isfinite(scores).all()

    metrics = signal_metrics(
        test.meta["date"], scores, test.labels_for(5),
        symbols=test.meta["symbol"], n_quantiles=3,
    )
    assert np.isfinite(metrics["rank_ic_mean"])
    assert np.isfinite(metrics["rank_ic_std"])
    assert np.isfinite(metrics["icir"])
    assert len(metrics["label_quantile_means"]) == 3
    assert np.isfinite(metrics["label_monotonicity"])

    backtest = run_backtest(
        test.frame(scores, horizon=5)[["date", "symbol", "score"]],
        synthetic_bars,
        BacktestConfig(cost_bps=10.0, holding_days=5, n_quantiles=3),
    )
    for key in (
        "annualized_excess_return", "max_drawdown", "turnover",
        "quantile_spread", "quantile_monotonicity", "long_short_annualized_return",
    ):
        assert key in backtest.metrics
    assert len(backtest.metrics["quantile_returns"]) == 3


def test_sample_set_parses_structured_and_dict_meta_and_rejects_nat():
    X = np.zeros((2, 3, 10), dtype=np.float32)
    excess = np.zeros((2, 1), dtype=np.float64)

    structured = np.array(
        [
            ("B", np.datetime64("2020-01-03T00:00:00.000000000")),
            ("A", np.datetime64("2020-01-02T00:00:00.000000000")),
        ],
        dtype=[("symbol", "O"), ("trade_date", "<M8[ns]")],
    )
    samples = SampleSet(X, excess, structured, (5,))
    assert list(samples.meta["symbol"]) == ["A", "B"]
    assert list(samples.meta["date"]) == [
        pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03"),
    ]

    as_dict = {
        "symbol": ["B", "A"],
        "trade_date": [pd.Timestamp("2020-01-03"), pd.Timestamp("2020-01-02")],
    }
    from_dict = SampleSet(X, excess, as_dict, (5,))
    assert list(from_dict.meta["symbol"]) == ["A", "B"]

    frame = pd.DataFrame({"symbol": ["B", "A"], "date": ["2020-01-03", "2020-01-02"]})
    from_frame = SampleSet.from_klinefm_output((X, {"excess": excess}, frame, object()), horizons=(5,))
    assert list(from_frame.meta["symbol"]) == ["A", "B"]

    bad_nat = np.array(
        [
            ("A", np.datetime64("NaT", "ns")),
            ("B", np.datetime64("NaT", "ns")),
        ],
        dtype=[("symbol", "O"), ("trade_date", "<M8[ns]")],
    )
    with pytest.raises(ValueError, match="NaT"):
        SampleSet(X, excess, bad_nat, (5,))
    with pytest.raises(ValueError, match="NaT"):
        SampleSet(
            X, excess,
            pd.DataFrame({"symbol": ["A", "B"], "date": ["2020-01-02", None]}),
            (5,),
        )
    with pytest.raises(ValueError, match="缺少必要字段"):
        SampleSet(X, excess, pd.DataFrame({"symbol": ["A", "B"]}), (5,))


def test_leakage_audit_blocks_when_required_column_missing(klinefm_module, synthetic_bars):
    cfg = klinefm_module.DataConfig(
        window_len=25, horizons=(5,), train_end="2019-10-01",
        val_end="2020-07-01", test_end="2021-01-01", embargo_days=21,
    )
    with pytest.raises(LeakageAuditError):
        run_leakage_audit(synthetic_bars.drop(columns=["delisted_date"]), cfg, klinefm_module)


def test_rank_ic_and_quantile_metrics_known_values():
    dates = ["2020-01-01"] * 5 + ["2020-01-02"] * 5
    symbols = ["A", "B", "C", "D", "E"] * 2
    scores = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    labels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.5, 0.4, 0.3, 0.2, 0.1]
    daily = daily_rank_ic(dates, scores, labels, symbols=symbols)
    assert list(daily.index) == list(pd.to_datetime(["2020-01-01", "2020-01-02"]))
    assert daily.iloc[0] == pytest.approx(1.0)
    assert daily.iloc[1] == pytest.approx(-1.0)
    summary = rank_ic_summary(daily)
    assert summary["rank_ic_mean"] == pytest.approx(0.0)
    assert summary["rank_ic_std"] == pytest.approx(np.sqrt(2.0), abs=1e-6)
    assert summary["ic_positive_ratio"] == pytest.approx(0.5)

    perfect = quantile_label_metrics(dates[:5], scores[:5], labels[:5], n_quantiles=5, symbols=symbols[:5])
    assert perfect["label_quantile_means"] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5])
    assert perfect["label_quantile_spread"] == pytest.approx(0.4)
    assert perfect["label_monotonicity"] == pytest.approx(1.0)
    assert perfect["label_monotonic_pairs_ratio"] == pytest.approx(1.0)


def test_baseline_signals_follow_window_formulas():
    # 窗口 L=25：log_close 通道线性上涨，20 日动量 > 0，5 日反转 < 0，均线多头
    X = np.zeros((1, 25, 10), dtype=np.float32)
    X[0, :, 3] = np.log(10.0 * (1.02 ** np.arange(25)))
    assert momentum_20d(X)[0] > 0
    assert reversal_5d(X)[0] < 0
    assert moving_average_cross(X)[0] > 0

    X_down = X.copy()
    X_down[0, :, 3] = X_down[0, :, 3][::-1]
    assert momentum_20d(X_down)[0] < 0
    assert reversal_5d(X_down)[0] > 0
    assert moving_average_cross(X_down)[0] < 0

    with pytest.raises(ValueError):
        momentum_20d(X[:, :10, :])


def test_backtest_t_plus_one_costs_and_limit_up():
    # 信号日 day0，T+1 在 day1 开盘成交；day1 开盘相对 day0 收盘的跳空不应被策略吃到
    overrides = {
        ("A", 1): {"open": 12.0, "close": 13.0, "high": 13.0, "low": 12.0},
        ("B", 1): {"open": 12.0, "close": 13.0, "high": 13.0, "low": 12.0},
        ("A", 2): {"open": 13.0, "close": 13.5, "high": 13.5, "low": 13.0},
        ("B", 2): {"open": 13.0, "close": 13.5, "high": 13.5, "low": 13.0},
    }
    bars = _toy_bars(overrides)
    signal_date = pd.Timestamp("2020-01-01")
    signals = pd.DataFrame({
        "date": [signal_date] * 4,
        "symbol": ["A", "B", "C", "D"],
        "score": [1.0, 1.0, 0.0, 0.0],
    })
    result = run_backtest(signals, bars, BacktestConfig(cost_bps=10.0, holding_days=1, n_quantiles=2))
    daily = result.daily.set_index("date")
    day1 = pd.Timestamp("2020-01-02")
    day2 = pd.Timestamp("2020-01-03")
    # day1 开盘成交，仅吃 open->close：13/12 - 1 = 8.333%，再扣入场成本 10bps
    expected_day1 = (1.0 - 10.0 / 10_000.0) * (13.0 / 12.0)
    assert daily.loc[day1, "nav"] == pytest.approx(expected_day1, rel=1e-9)
    assert daily.loc[day1, "nav"] < 1.20  # 未吃到 10 -> 12 的隔夜跳空
    assert daily.loc[day1, "turnover"] == pytest.approx(1.0)
    assert daily.loc[day2, "nav"] == pytest.approx(expected_day1 * (13.5 / 13.0), rel=1e-9)
    assert result.metrics["quantile_returns"][-1] > result.metrics["quantile_returns"][0]

    # 执行日涨停：最高分位不可买入，组合保持空仓
    blocked = _toy_bars()
    blocked.loc[
        (blocked["trade_date"] == day1) & (blocked["symbol"].isin(["A", "B"])), "limit_up"
    ] = True
    blocked_result = run_backtest(
        signals, blocked, BacktestConfig(cost_bps=10.0, holding_days=1, n_quantiles=2)
    )
    blocked_daily = blocked_result.daily.set_index("date")
    assert blocked_daily.loc[day1, "turnover"] == 0.0
    assert blocked_daily.loc[day1, "n_positions"] == 0
    assert blocked_daily.loc[day1, "nav"] == pytest.approx(1.0)


def test_buy_and_hold_baseline_metrics_are_finite():
    bars = _toy_bars()
    result = buy_and_hold_backtest(bars, start_signal_date="2020-01-01", cost_bps=0.0)
    assert result.metrics["annualized_return"] == pytest.approx(0.0, abs=1e-12)
    assert result.metrics["annualized_excess_return"] == pytest.approx(0.0, abs=1e-12)
    assert result.metrics["max_drawdown"] == pytest.approx(0.0, abs=1e-12)
    assert result.metrics["n_rebalances"] == 1

    charged = buy_and_hold_backtest(bars, start_signal_date="2020-01-01", cost_bps=10.0)
    assert charged.daily["nav"].iloc[-1] < 1.0
    assert charged.metrics["total_cost"] > 0


def test_walk_forward_folds_every_six_months():
    folds = plan_walk_forward_folds("2021-01-01", "2023-01-01", retrain_every_months=6, embargo_days=21)
    assert len(folds) == 4
    assert [f.eval_start.strftime("%Y-%m-%d") for f in folds] == [
        "2021-01-01", "2021-07-01", "2022-01-01", "2022-07-01",
    ]
    assert folds[-1].eval_end == pd.Timestamp("2023-01-01")
    for prev, nxt in zip(folds, folds[1:]):
        assert prev.eval_end == nxt.eval_start
    assert all(f.train_boundary == f.eval_start - pd.Timedelta(days=1) for f in folds)
    assert all(f.embargo_days == 21 for f in folds)
    with pytest.raises(ValueError):
        plan_walk_forward_folds("2022-01-01", "2021-01-01")


def test_fold_cfg_satisfies_production_data_config_constraints():
    cfg = DataConfig(window_len=25, horizons=(5,), embargo_days=21,
                     train_end="2019-10-01", val_end="2020-01-01", test_end="2021-01-01")
    fold = plan_walk_forward_folds("2020-07-01", "2020-12-01", embargo_days=cfg.embargo_days)[0]
    fold_cfg = _fold_cfg(cfg, fold)
    assert fold_cfg.train_end == "2020-06-30"
    assert fold_cfg.val_end == "2020-07-01"
    assert fold_cfg.test_end == "2020-12-01"
    assert pd.Timestamp(fold_cfg.train_end) < pd.Timestamp(fold_cfg.val_end) < pd.Timestamp(fold_cfg.test_end)


def test_baselines_reproducible_on_same_dataset(klinefm_module, synthetic_bars):
    cfg = DataConfig(
        window_len=25, horizons=(5,), train_end="2019-10-01",
        val_end="2020-07-01", test_end="2021-01-01", embargo_days=21,
    )
    kwargs = dict(
        module=klinefm_module,
        eval_start="2020-07-01",
        eval_end="2020-12-31",
        retrain_every_months=6,
        cost_bps=10.0,
        n_quantiles=3,
        horizon=5,
        seed=42,
    )
    first = evaluate_baselines(synthetic_bars, cfg, **kwargs)
    second = evaluate_baselines(synthetic_bars, cfg, **kwargs)
    assert json.dumps(to_jsonable(first), sort_keys=True) == json.dumps(
        to_jsonable(second), sort_keys=True
    )
    assert list(first["strategies"].keys()) == [
        "buy_and_hold", "momentum_20d", "reversal_5d", "moving_average_cross",
    ]
    assert first["meta"]["walk_forward"]["n_folds"] == 1
    fold = first["meta"]["walk_forward"]["folds"][0]
    assert fold["eval_start"] == "2020-07-01" and fold["eval_end"] == "2020-12-31"
    assert fold["n_train"] > 0 and fold["n_eval"] > 0
    assert fold["train_cutoff_before_embargo"] == "2020-06-30"
    assert fold["eval_sample_date_min"] == "2020-07-01"
    assert fold["eval_sample_date_max"] <= "2020-12-30"
    assert fold["train_date_max"] < fold["eval_sample_date_min"]

    trade_dates = pd.DatetimeIndex(sorted(synthetic_bars["trade_date"].unique())).normalize()
    positions = {date: i for i, date in enumerate(trade_dates)}
    gap = (
        positions[pd.Timestamp(fold["eval_sample_date_min"])]
        - positions[pd.Timestamp(fold["train_date_max"])]
    )
    assert gap >= cfg.embargo_days + 1

    for name in ("momentum_20d", "reversal_5d", "moving_average_cross"):
        metrics = first["strategies"][name]
        assert metrics["oos_sample_count"] > 0
        for key in (
            "rank_ic_mean", "icir", "quantile_monotonicity", "quantile_spread",
            "annualized_excess_return", "max_drawdown", "turnover",
            "long_short_annualized_return",
        ):
            assert np.isfinite(metrics[key]), f"{name}.{key} 应为有限值"
    assert first["strategies"]["buy_and_hold"]["turnover"] > 0
    assert "停牌/退市" in first["meta"]["backtest"]["untradable_handling"]


def test_cli_synthetic_report_is_reproducible(tmp_path):
    base_args = [
        "--synthetic",
        "--synthetic-symbols", "6", "--synthetic-days", "560",
        "--eval-start", "2020-07-01", "--eval-end", "2020-12-31",
        "--window-len", "25", "--horizons", "5", "--n-quantiles", "3",
        "--strategies", "all",
    ]
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    assert cli_main([*base_args, "--out-dir", str(out1)]) == 0
    assert cli_main([*base_args, "--out-dir", str(out2)]) == 0

    md1 = (out1 / "report.md").read_text(encoding="utf-8")
    json1 = (out1 / "report.json").read_text(encoding="utf-8")
    assert json1 == (out2 / "report.json").read_text(encoding="utf-8")
    assert md1 == (out2 / "report.md").read_text(encoding="utf-8")
    assert "## 3. 基线结果" in md1
    assert "停牌/退市" in md1

    payload = json.loads(json1)
    assert list(payload["strategies"].keys()) == [
        "buy_and_hold", "momentum_20d", "reversal_5d", "moving_average_cross",
    ]
    assert payload["meta"]["walk_forward"]["retrain_every_months"] == 6
    assert payload["meta"]["backtest"]["cost_bps"] == 10.0
    assert payload["meta"]["backtest"]["execution"] == "T+1 next_open"
    fold = payload["meta"]["walk_forward"]["folds"][0]
    assert fold["eval_start"] == "2020-07-01"
    assert fold["eval_sample_date_min"] == "2020-07-01"
    assert payload["strategies"]["momentum_20d"]["oos_sample_count"] > 0
