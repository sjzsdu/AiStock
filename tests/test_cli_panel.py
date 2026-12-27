"""横截面 CLI 端到端测试。"""

import pytest

from ai_stocks.cli import run
from ai_stocks.predictions import CrossSectionPrediction


def panel_args(tmp_path, *extra):
    return [
        "--data-dir", str(tmp_path),
        "--synthetic",
        "--synthetic-symbols", "10",
        "--synthetic-days", "200",
        "--sequence-length", "10",
        "--horizon", "5",
        "--batch-size", "32",
        "--seed", "11",
        *extra,
    ]


def test_panel_train_evaluate_predict_reuse_checkpoint(tmp_path, monkeypatch):
    trained = run(["panel-train", *panel_args(tmp_path, "--epochs", "2")])
    assert trained["n_symbols"] == 10
    checkpoint = trained["checkpoint"]
    assert checkpoint.exists()

    monkeypatch.setattr(CrossSectionPrediction, "train", lambda self, *a, **k: (_ for _ in ()).throw(AssertionError("should not train")))

    evaluated = run(["panel-evaluate", *panel_args(tmp_path)])
    assert evaluated["checkpoint"] == checkpoint
    assert evaluated["test_mse"] == trained["test_mse"]
    assert evaluated["mean_rank_ic"] == trained["mean_rank_ic"]

    predicted = run(["panel-predict", *panel_args(tmp_path, "--top-k", "3")])
    assert predicted["checkpoint"] == checkpoint
    assert len(predicted["ranking"]) == 10
    assert predicted["ranking"]["score"].is_monotonic_decreasing


def test_panel_evaluate_without_checkpoint_exits_clearly(tmp_path):
    with pytest.raises(SystemExit, match="panel-train"):
        run(["panel-evaluate", *panel_args(tmp_path)])
