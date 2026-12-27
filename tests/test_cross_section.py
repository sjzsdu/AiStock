"""横截面预测器测试：共享模型、Rank IC、最新截面排序与 checkpoint 复用。"""

import numpy as np

from ai_stocks.datas.panel import PanelDataloader, build_panel
from ai_stocks.panel_data import SyntheticPanelProvider
from ai_stocks.predictions import CrossSectionPrediction


def make_prediction(tmp_path, epochs=2):
    provider = SyntheticPanelProvider(n_symbols=10, n_days=200, seed=11)
    panel = build_panel(provider.symbols, provider.symbol_frame, provider.benchmark_frame, horizon=5)
    loader = PanelDataloader(panel, sequence_length=10, horizon=5, batch_size=32, test_ratio=0.2)
    return CrossSectionPrediction(loader, data_dir=tmp_path, epochs=epochs, device="cpu")


def test_train_evaluate_ic_and_predict_latest(tmp_path):
    pred = make_prediction(tmp_path)
    loss = pred.train()
    assert len(loss) == 2
    assert pred.file.exists()
    assert "pooled" in pred.file.parts
    assert pred.evaluate() >= 0
    mean_ic, std_ic, pos_ratio = pred.evaluate_rank_ic()
    assert np.isfinite(mean_ic) and np.isfinite(std_ic)
    assert 0.0 <= pos_ratio <= 1.0

    ranking = pred.predict_latest()
    assert len(ranking) == 10
    assert list(ranking["symbol"]) == sorted(ranking["symbol"]) or ranking["score"].is_monotonic_decreasing
    assert ranking["score"].is_monotonic_decreasing
    assert ranking["last_close"].notna().all()


def test_checkpoint_reuse_without_training(tmp_path, monkeypatch):
    pred = make_prediction(tmp_path)
    pred.train()
    mse = pred.evaluate()
    ic = pred.evaluate_rank_ic()
    ranking = pred.predict_latest()

    monkeypatch.setattr(CrossSectionPrediction, "train", lambda self, *a, **k: (_ for _ in ()).throw(AssertionError("should not train")))
    loaded = make_prediction(tmp_path)
    assert loaded.trained is True
    assert loaded.file == pred.file
    assert loaded.evaluate() == mse
    assert loaded.evaluate_rank_ic() == ic
    assert loaded.predict_latest().equals(ranking)
