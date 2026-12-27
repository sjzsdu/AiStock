"""横截面面板数据层测试：因果性、日期对齐、切分与缩放无泄漏。"""

import numpy as np

from ai_stocks.datas.panel import FEATURE_COLS, PanelDataloader, build_panel
from ai_stocks.panel_data import SyntheticPanelProvider


def make_panel(n_symbols=8, n_days=160, horizon=5, seed=7):
    provider = SyntheticPanelProvider(n_symbols=n_symbols, n_days=n_days, seed=seed)
    return build_panel(provider.symbols, provider.symbol_frame, provider.benchmark_frame, horizon=horizon), provider


def test_panel_is_date_aligned_with_valid_rank_labels():
    panel, provider = make_panel()
    assert panel["symbol"].nunique() == 8
    assert panel["date"].nunique() == 160
    assert len(panel) == 8 * 160
    assert np.isfinite(panel[FEATURE_COLS].to_numpy()).all()
    assert panel["label"].dropna().between(0, 1).all()
    # 每个交易日的截面标签均值应接近 0.5（均匀分位）
    daily_mean = panel.groupby("date")["label"].mean()
    assert np.allclose(daily_mean.iloc[:-5], 0.5, atol=0.05)


def test_features_are_causal_and_labels_use_future_excess_return():
    panel, provider = make_panel(n_days=160, horizon=5)
    cut = 100
    for symbol in provider.symbols:
        mutated = provider.symbol_frame(symbol)
        mutated.loc[cut:, ["开盘", "收盘", "最高", "最低", "成交量"]] *= 2.0
        provider._frames[symbol] = mutated
    panel2 = build_panel(provider.symbols, provider.symbol_frame, provider.benchmark_frame, horizon=5)

    left = panel[panel["date"] < provider.dates[cut]].sort_values(["date", "symbol"]).reset_index(drop=True)
    right = panel2[panel2["date"] < provider.dates[cut]].sort_values(["date", "symbol"]).reset_index(drop=True)
    np.testing.assert_allclose(left[FEATURE_COLS].to_numpy(), right[FEATURE_COLS].to_numpy(), atol=1e-6)
    # 标签最远用到 t+horizon，因此 cut-horizon 之前的标签也不应变化
    early = panel[panel["date"] < provider.dates[cut - 5]].sort_values(["date", "symbol"]).reset_index(drop=True)
    early2 = panel2[panel2["date"] < provider.dates[cut - 5]].sort_values(["date", "symbol"]).reset_index(drop=True)
    np.testing.assert_allclose(early["label"].to_numpy(), early2["label"].to_numpy(), atol=1e-6)


def test_global_date_split_has_purge_gap_and_scaler_fits_train_only():
    panel, provider = make_panel()
    loader = PanelDataloader(panel, sequence_length=10, horizon=5, test_ratio=0.2)
    plan = loader.split_plan
    last_train_label_date = plan["train_end"] + 10 - 2
    first_test_feature_date = plan["split"]
    assert last_train_label_date < first_test_feature_date
    assert plan["purge_gap"] >= 10 + 5 - 1

    # 改动测试段特征不影响 scaler 参数
    mean_before = loader.scaler.mean_.copy()
    scale_before = loader.scaler.scale_.copy()
    shifted = panel.copy()
    test_dates = loader.dates[plan["split"]:]
    mask = shifted["date"].isin(test_dates)
    shifted.loc[mask, FEATURE_COLS] += 100.0
    loader2 = PanelDataloader(shifted, sequence_length=10, horizon=5, test_ratio=0.2)
    np.testing.assert_allclose(loader2.scaler.mean_, mean_before)
    np.testing.assert_allclose(loader2.scaler.scale_, scale_before)


def test_panel_loader_shapes_and_latest_features():
    panel, _ = make_panel()
    loader = PanelDataloader(panel, sequence_length=10, horizon=5, batch_size=16, test_ratio=0.2)
    X_train, X_test, Y_train, Y_test = loader.get_dataset()
    assert X_train.ndim == 3 and X_train.shape[1:] == (10, len(FEATURE_COLS))
    assert X_test.shape[1:] == X_train.shape[1:]
    assert len(X_train) == len(Y_train) and len(X_test) == len(Y_test)
    assert loader.latest_features().shape == (8, 10, len(FEATURE_COLS))
    assert loader.latest_date() == loader.dates[-1]


def test_cross_section_ic_is_finite():
    panel, _ = make_panel()
    loader = PanelDataloader(panel, sequence_length=10, horizon=5, test_ratio=0.2)
    scores = np.random.default_rng(0).normal(size=len(loader.get_test_loader().dataset))
    mean_ic, std_ic, pos_ratio = loader.cross_section_ic(scores)
    assert np.isfinite(mean_ic) and np.isfinite(std_ic)
    assert 0.0 <= pos_ratio <= 1.0
