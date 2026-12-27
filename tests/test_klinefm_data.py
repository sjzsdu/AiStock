"""KLineFM PIT 数据层测试：未来函数、标签泄漏、幸存者偏差、归一化泄漏四类回归。"""

import json

import numpy as np
import pandas as pd
import pytest

from ai_stocks.klinefm.data import (
    BAR_FEATURES,
    BARS_SCHEMA,
    DataConfig,
    FittedLabelSpec,
    KLineWindowDataset,
    LeakageAuditError,
    build_klinefm_datasets,
    build_labels,
    encode_window,
    generate_samples,
    leakage_audit,
    main,
    pit_adjusted_close,
    require_leakage_audit,
    time_split,
)
from ai_stocks.klinefm.synthetic import make_synthetic_bars


def make_bars_and_cfg(n_symbols=6, n_days=700, seed=7):
    bars = make_synthetic_bars(n_symbols=n_symbols, n_days=n_days, seed=seed)
    dates = pd.DatetimeIndex(sorted(bars["trade_date"].unique()))
    cfg = DataConfig(
        train_end=str(dates[int(len(dates) * 0.55)].date()),
        val_end=str(dates[int(len(dates) * 0.75)].date()),
        test_end=str(dates[-1].date() + pd.Timedelta(days=1)),
    )
    return bars, cfg


def test_schema_config_and_label_spec():
    assert set(BARS_SCHEMA) == set(make_synthetic_bars(n_symbols=2, n_days=30).columns)
    assert len(BAR_FEATURES) == 10
    with pytest.raises(ValueError, match="embargo"):
        DataConfig(horizons=(1, 5, 20), embargo_days=19)
    with pytest.raises(ValueError, match="切分边界"):
        DataConfig(train_end="2021-01-01", val_end="2020-01-01")

    spec = FittedLabelSpec()
    spec.fit(np.array([-3.0, -1.0, 0.0, 1.0, 3.0]), 5, 3)
    np.testing.assert_allclose(spec.quantiles[5], [-2 / 3, 2 / 3])
    np.testing.assert_array_equal(spec.to_bucket(np.array([-2.0, 0.0, 2.0]), 5), [0, 1, 2])
    restored = FittedLabelSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    np.testing.assert_array_equal(restored.to_bucket(np.array([-2.0, 0.0, 2.0]), 5), [0, 1, 2])
    with pytest.raises(ValueError, match="尚未拟合"):
        spec.to_bucket(np.array([0.0]), 20)


def test_encode_window_shape_and_internal_relative_values():
    bars, cfg = make_bars_and_cfg()
    df = bars[bars["symbol"] == bars["symbol"].iloc[0]].reset_index(drop=True)
    win = df.iloc[:cfg.window_len].copy()
    win.attrs["expected_len"] = cfg.window_len
    X = encode_window(win)
    assert X.shape == (cfg.window_len, len(BAR_FEATURES))
    assert X.dtype == np.float32
    assert np.isfinite(X).all()

    ref = float(pit_adjusted_close(win.iloc[[0]]).iloc[0])
    adj = win["adj_factor"].to_numpy(dtype=np.float64) / ref
    expected_c = np.log(win["close"].to_numpy(dtype=np.float64) * adj)
    v = win["volume"].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(X[:, 3], expected_c, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(X[:, 4], np.log((v + 1.0) / (v.mean() + 1.0)), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        X[:, 6], np.exp(X[:, 1]) - np.exp(X[:, 2]), rtol=1e-4, atol=1e-5
    )

    with pytest.raises(ValueError, match="窗口长度"):
        encode_window(win.iloc[:-1], expected_len=cfg.window_len)


def test_future_function_regression():
    """修改 t 之后任意行情，不得改变 t 及之前的特征与 (t, t+H] 标签。"""
    bars, cfg = make_bars_and_cfg()
    dates = pd.DatetimeIndex(sorted(bars["trade_date"].unique()))
    cutoff = dates[int(len(dates) * 0.40)]
    max_h = max(cfg.horizons)
    label_cutoff = dates[int(np.searchsorted(dates, cutoff)) + max_h]

    columns = ["open", "high", "low", "close", "volume", "amount", "adj_factor", "bench_close"]
    feat_mutated = bars.copy()
    feat_mutated.loc[feat_mutated["trade_date"] > cutoff, columns] *= 3.0
    X0, y0, meta0, _ = generate_samples(bars, cfg, "train")
    X1, _, meta1, _ = generate_samples(feat_mutated, cfg, "train")
    mask0 = meta0["trade_date"] <= cutoff
    mask1 = meta1["trade_date"] <= cutoff
    assert mask0.any() and (mask0 == mask1).all()
    np.testing.assert_array_equal(meta0["symbol"][mask0], meta1["symbol"][mask1])
    np.testing.assert_allclose(X0[mask0], X1[mask1], atol=1e-6)

    label_mutated = bars.copy()
    label_mutated.loc[label_mutated["trade_date"] > label_cutoff, columns] *= 3.0
    _, y2, meta2, _ = generate_samples(label_mutated, cfg, "train")
    mask2 = meta2["trade_date"] <= cutoff
    assert mask2.any() and (mask0 == mask2).all()
    for key in y0:
        np.testing.assert_allclose(y0[key][mask0], y2[key][mask2], atol=1e-6)


def test_label_leakage_regression():
    """embargo 覆盖最长标签周期，且分档阈值只在训练集拟合后冻结。"""
    bars, cfg = make_bars_and_cfg()
    dates = pd.DatetimeIndex(sorted(bars["trade_date"].unique()))
    pos = {d: i for i, d in enumerate(dates)}
    split = time_split(bars["trade_date"], cfg)
    max_h = max(cfg.horizons)
    assert pos[split["train"][-1]] + max_h < pos[split["val"][0]]
    assert pos[split["val"][-1]] + max_h < pos[split["test"][0]]
    assert all(leakage_audit(bars, cfg).values())

    with pytest.raises(ValueError, match="label_spec"):
        generate_samples(bars, cfg, "val")
    with pytest.raises(ValueError, match="label_spec"):
        generate_samples(bars, cfg, "test")

    result = build_klinefm_datasets(bars, cfg)
    spec = result["label_spec"]
    train_quantiles = spec.to_dict()
    assert result["stats"]["val"]["label_spec_quantiles"] == train_quantiles
    assert result["stats"]["test"]["label_spec_quantiles"] == train_quantiles

    # 大幅改动验证/测试段行情，训练集拟合出的阈值必须完全不变
    val_start = split["val"][0]
    shifted = bars.copy()
    shifted.loc[shifted["trade_date"] >= val_start,
                ["open", "high", "low", "close", "bench_close"]] *= 10.0
    shifted.loc[shifted["trade_date"] >= val_start, "adj_factor"] *= 10.0
    _, _, _, spec2 = generate_samples(shifted, cfg, "train")
    assert spec2.to_dict() == train_quantiles


def test_survivorship_bias_regression():
    """universe 缺少退市股时 audit 失败并阻断训练。"""
    bars, cfg = make_bars_and_cfg()
    assert leakage_audit(bars, cfg)["includes_delisted_symbols"]
    delisted = bars.loc[bars["delisted_date"].notna(), "symbol"].unique()
    assert len(delisted) >= 1
    _, _, meta, _ = generate_samples(bars, cfg, "train")
    assert set(delisted) & set(meta["symbol"].tolist())

    no_delisted_col = bars.drop(columns=["delisted_date"])
    assert not leakage_audit(no_delisted_col, cfg)["includes_delisted_symbols"]
    with pytest.raises(LeakageAuditError, match="includes_delisted_symbols"):
        require_leakage_audit(no_delisted_col, cfg)
    with pytest.raises(LeakageAuditError):
        generate_samples(no_delisted_col, cfg, "train")

    all_active = bars.copy()
    all_active["delisted_date"] = pd.NaT
    all_active.loc[all_active["symbol"] == delisted[0], "trade_date"] = bars["trade_date"].max()
    assert not leakage_audit(all_active, cfg)["includes_delisted_symbols"]


def test_normalization_leakage_regression():
    """特征归一化只用窗口内部统计量，不受全局或其他切分数据影响。"""
    bars, cfg = make_bars_and_cfg()
    sym = bars["symbol"].iloc[0]
    L = cfg.window_len
    df = bars[bars["symbol"] == sym].reset_index(drop=True)
    start = cfg.window_len - 1
    win = df.iloc[start - L + 1:start + 1].copy()
    expected = encode_window(win)

    # 放大窗口外所有股票/日期的量纲，改变全局 mean/std
    contaminated = bars.copy()
    outside = (contaminated["symbol"] != sym) | ~contaminated["trade_date"].isin(win["trade_date"])
    contaminated.loc[outside, ["volume", "amount"]] *= 1000.0
    df2 = contaminated[contaminated["symbol"] == sym].reset_index(drop=True)
    np.testing.assert_allclose(encode_window(df2.iloc[start - L + 1:start + 1]), expected, atol=1e-6)

    # 同一标的整体价格与成交量等比放大后，窗口相对特征保持不变
    scaled = bars.copy()
    mask = scaled["symbol"] == sym
    for col in ("open", "high", "low", "close"):
        scaled.loc[mask, col] *= 1e6
    for col in ("volume", "amount"):
        scaled.loc[mask, col] *= 1e6
    df3 = scaled[scaled["symbol"] == sym].reset_index(drop=True)
    np.testing.assert_allclose(encode_window(df3.iloc[start - L + 1:start + 1]), expected, atol=1e-5)


def test_leakage_audit_blocks_each_failure():
    bars, cfg = make_bars_and_cfg()
    assert all(leakage_audit(bars, cfg).values())

    bad = bars.copy()
    bad["adj_close_forward"] = bad["close"]
    assert not leakage_audit(bad, cfg)["no_posthoc_forward_adjusted_price"]
    with pytest.raises(LeakageAuditError, match="no_posthoc_forward_adjusted_price"):
        require_leakage_audit(bad, cfg)

    bad = bars.copy()
    bad.loc[bad.index[0], "adj_factor"] = 0.0
    assert not leakage_audit(bad, cfg)["pit_adj_factor_present"]

    bad = bars.drop(columns=["bench_close"])
    assert not leakage_audit(bad, cfg)["bench_present"]
    assert not leakage_audit(bad, cfg)["schema_complete"]

    bad = bars.copy()
    bad["limit_up"] = bad["limit_up"].astype("int64")
    assert not leakage_audit(bad, cfg)["trade_flags_present"]

    bad = pd.concat([bars, bars.iloc[[0]]], ignore_index=True)
    assert not leakage_audit(bad, cfg)["unique_symbol_date"]


def test_cli_klinefm_stats(capsys, tmp_path):
    from ai_stocks.cli import run

    stats = run(["klinefm-stats", "--synthetic", "--seed", "3"])
    assert set(stats) == {"train", "val", "test"}
    assert all(stats[s]["n_samples"] > 0 for s in stats)
    assert json.loads(capsys.readouterr().out) == stats

    csv_path = tmp_path / "daily_bars.csv"
    make_synthetic_bars(n_symbols=4, n_days=400, seed=1).to_csv(csv_path, index=False)
    file_stats = run(["klinefm-stats", "--bars", str(csv_path)])
    assert set(file_stats) == {"train", "val", "test"}
    assert all(file_stats[s]["n_samples"] > 0 for s in file_stats)


def test_dataset_stats_and_dataset_interface(capsys):
    bars, cfg = make_bars_and_cfg()
    result = build_klinefm_datasets(bars, cfg)
    for split in ("train", "val", "test"):
        X, y, meta = result["datasets"][split]
        stats = result["stats"][split]
        assert stats["split"] == split
        assert stats["n_samples"] == len(X) == len(meta)
        assert stats["window_shape"] == list(X.shape)
        assert X.shape[1:] == (cfg.window_len, len(BAR_FEATURES))
        assert stats["n_symbols"] == len(set(meta["symbol"].tolist()))
        assert set(y) == {"excess", "max_dd", "future_vol"}
        for key in y:
            assert y[key].shape == (len(X), len(cfg.horizons))
        for h in cfg.horizons:
            d = stats["direction"][f"h{h}"]
            assert sum(d["counts"].values()) == len(X)
            assert sum(d["ratios"].values()) == pytest.approx(1.0, abs=1e-4)
            assert stats["max_dd"][f"h{h}"]["max"] <= 0.0
        assert json.loads(json.dumps(stats)) == stats

    X, y, _ = result["datasets"]["train"]
    dataset = KLineWindowDataset(X, y, result["label_spec"], cfg.horizons)
    assert len(dataset) == len(X)
    item = dataset[0]
    assert item["features"].shape == (cfg.window_len, len(BAR_FEATURES))
    assert item["excess"].shape == item["direction"].shape == (len(cfg.horizons),)
    assert ((item["direction"] >= 0) & (item["direction"] < cfg.n_buckets)).all()

    printed = main(["--synthetic"])
    assert set(printed) == {"train", "val", "test"}
    assert all(printed[s]["n_samples"] > 0 for s in printed)
    assert json.loads(capsys.readouterr().out) == printed


def test_build_labels_skips_untradable_and_short_history():
    bars, cfg = make_bars_and_cfg()
    df = bars[bars["symbol"] == bars["symbol"].iloc[0]].reset_index(drop=True)
    by_symbol = {bars["symbol"].iloc[0]: df}
    t = cfg.window_len + 10
    assert build_labels(by_symbol, bars["symbol"].iloc[0], t, cfg) is not None
    assert build_labels(by_symbol, bars["symbol"].iloc[0], cfg.min_history_days - 2, cfg) is None
    assert build_labels(by_symbol, bars["symbol"].iloc[0], len(df) - max(cfg.horizons), cfg) is None

    df.loc[t, "is_suspended"] = True
    assert build_labels(by_symbol, bars["symbol"].iloc[0], t, cfg) is None
    df.loc[t, "is_suspended"] = False
    df.loc[t, "limit_up"] = True
    assert build_labels(by_symbol, bars["symbol"].iloc[0], t, cfg) is None
