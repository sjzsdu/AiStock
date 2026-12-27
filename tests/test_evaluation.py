import numpy as np
import pytest

from ai_stocks.datas.panel import build_panel
from ai_stocks.evaluation import (
    PanelSequence, binary_metrics, cross_section_metrics, verdict, walk_forward_evaluate,
)
from ai_stocks.panel_data import SyntheticPanelProvider


def test_binary_metrics_uses_majority_class_baseline():
    # 70% 为 0（下跌），恒定预测「上涨」的概率=1 准确率仅 30%，多数类基线为 70%
    label = np.array([0] * 70 + [1] * 30, dtype=float)
    prob = np.ones(100) * 0.9
    m = binary_metrics(prob, label)
    assert m["accuracy"] == pytest.approx(0.3, abs=1e-6)
    assert m["baseline_accuracy"] == pytest.approx(0.7, abs=1e-6)
    assert m["accuracy_gain_pp"] == pytest.approx(-40.0, abs=1e-6)
    assert m["brier"] == pytest.approx(np.mean((0.9 - label) ** 2), abs=1e-6)
    assert m["brier_skill"] < 0
    assert 0.0 <= m["auc"] <= 1.0
    assert len(m["calibration_bins"]) == 1


def test_binary_metrics_perfect_signal_beats_baseline():
    label = np.array([0, 1] * 50, dtype=float)
    prob = np.where(label == 1, 0.9, 0.1)
    m = binary_metrics(prob, label)
    assert m["accuracy"] == 1.0
    assert m["accuracy_gain_pp"] == 50.0
    assert m["brier"] == pytest.approx(0.01, abs=1e-6)
    assert m["brier_skill"] > 0.95
    assert m["auc"] == 1.0
    assert m["p_value"] < 0.001
    assert verdict(m)["verdict"] == "usable_edge"


def test_cross_section_metrics_detects_negative_ic():
    dates = np.repeat([0, 1, 2], 4)
    syms = np.tile(np.arange(4), 3)
    scores = np.tile([0.1, 0.2, 0.3, 0.4], 3)
    excess = np.tile([0.04, 0.03, 0.02, 0.01], 3)  # 与分数完全负相关
    m = cross_section_metrics(scores, excess, dates, syms, top_k=2)
    assert m["mean_rank_ic"] == pytest.approx(-1.0, abs=1e-6)
    assert m["icir"] == pytest.approx(0.0, abs=1e-6)
    assert m["positive_ic_ratio"] == 0.0
    assert m["top_bottom_spread"] == pytest.approx(-0.02, abs=1e-6)
    assert m["top_k_hit_rate"] == 1.0


def test_verdict_reports_failed_criteria():
    b = binary_metrics(np.ones(100) * 0.5, np.array([0, 1] * 50, dtype=float))
    v = verdict(b, {"mean_rank_ic": -0.1, "icir": -0.5, "ic_t_stat": -1.0})
    assert v["verdict"] == "no_edge"
    assert any("准确率提升" in r for r in v["reasons"])
    assert any("Rank IC" in r for r in v["reasons"])


def test_panel_sequence_scaler_does_not_leak_future():
    prov = SyntheticPanelProvider(10, 120, 42)
    panel = build_panel(prov.symbols, prov.symbol_frame, prov.benchmark_frame, horizon=5)
    seq = PanelSequence(panel, sequence_length=10, horizon=5)
    assert seq.n_seq > 80
    test_start = 60
    train_end = test_start - (10 + 5 - 1)  # purge_gap = sequence_length + horizon - 1
    X_tr, _, y_tr, _, _, _ = seq.sequences(0, train_end)
    assert X_tr.shape == (train_end * 10, 10, 9)
    assert np.isfinite(X_tr).all()
    # 修改测试起点之后的原始特征不得影响训练段标准化统计量
    from ai_stocks.datas.panel import StandardScaler
    scaler = StandardScaler().fit(seq.raw_features[:test_start].reshape(-1, 9))
    baseline = seq.sequences(0, train_end, scaler)[0].copy()
    seq.raw_features[test_start:] *= 100.0
    np.testing.assert_allclose(seq.sequences(0, train_end, scaler)[0], baseline)
    assert y_tr.shape == (train_end * 10,)


def test_walk_forward_evaluate_is_deterministic_and_reports_metrics():
    prov = SyntheticPanelProvider(10, 180, 42)
    panel = build_panel(prov.symbols, prov.symbol_frame, prov.benchmark_frame, horizon=5)
    kwargs = dict(sequence_length=10, horizon=5, initial_train=40, fold_dates=20,
                  epochs=3, head="linear", max_folds=2)
    r1 = walk_forward_evaluate(panel, **kwargs)
    r2 = walk_forward_evaluate(panel, **kwargs)
    assert r1["n_folds"] == 2
    assert r1["accuracy"] == r2["accuracy"]
    assert r1["mean_rank_ic"] == r2["mean_rank_ic"]
    assert set(["accuracy", "baseline_accuracy", "accuracy_gain_pp", "brier", "brier_skill",
                "auc", "p_value", "mean_rank_ic", "icir", "verdict", "verdict_reasons"]) <= set(r1)

