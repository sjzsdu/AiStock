import numpy as np
import pandas as pd

from ai_stocks.cli import run
from ai_stocks.datas.panel import PanelDataloader, build_panel
from ai_stocks.panel_data import SyntheticPanelProvider
from ai_stocks.predictions import CrossSectionProbabilityPrediction, StockDirectionPrediction
from ai_stocks.utils import set_seed


def _panel_args(tmp_path, *extra):
    return [
        "--synthetic", "--synthetic-symbols", "10", "--synthetic-days", "180",
        "--sequence-length", "10", "--horizon", "5", "--batch-size", "32",
        "--data-dir", str(tmp_path), *extra,
    ]


def _direction_args(tmp_path, *extra):
    return [
        "--synthetic", "--synthetic-rows", "160", "--sequence-length", "10",
        "--horizon", "5", "--batch-size", "16", "--data-dir", str(tmp_path), *extra,
    ]


def test_cross_section_probability_reuses_checkpoint_and_outputs_probability(tmp_path):
    set_seed(42)
    prov = SyntheticPanelProvider(10, 180, 42)
    panel = build_panel(prov.symbols, prov.symbol_frame, prov.benchmark_frame, horizon=5)
    loader = PanelDataloader(panel, sequence_length=10, horizon=5, batch_size=32)
    p = CrossSectionProbabilityPrediction(loader, epochs=2, data_dir=tmp_path, device="cpu")
    p.train()
    assert p.trained
    probs = p.predict_probabilities()
    assert probs.shape == (len(loader.test_meta_date),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    metrics = p.evaluate_metrics()
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["verdict"] in ("no_edge", "weak_edge", "usable_edge")
    ranking = p.predict_latest()
    assert list(ranking.columns) == ["symbol", "probability", "last_close"]
    assert ranking["probability"].is_monotonic_decreasing

    reloaded = CrossSectionProbabilityPrediction(loader, epochs=2, data_dir=tmp_path, device="cpu")
    assert reloaded.trained
    np.testing.assert_allclose(reloaded.predict_probabilities(), probs, rtol=1e-6)


def test_stock_direction_prediction_probability_and_checkpoint(tmp_path):
    set_seed(42)
    from ai_stocks.offline_eval import SyntheticStockData
    from ai_stocks.handlers import StockHandler
    handler = StockHandler("601688", stock_data=SyntheticStockData("601688", n=160, seed=42))
    p = StockDirectionPrediction(
        "601688", handler=handler,
        loader_kwargs={"sequence_length": 10, "horizon": 5, "batch_size": 16},
        data_dir=tmp_path, epochs=2, device="cpu",
    )
    p.train()
    metrics = p.evaluate_metrics()
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["baseline_accuracy"] >= 0.0
    assert "verdict_reasons" in metrics
    pred = p.predict_probability()
    assert 0.0 <= pred["up_probability"] <= 1.0
    assert pred["direction"] in ("up", "down")

    reloaded = StockDirectionPrediction(
        "601688", handler=handler,
        loader_kwargs={"sequence_length": 10, "horizon": 5, "batch_size": 16},
        data_dir=tmp_path, epochs=2, device="cpu",
    )
    assert reloaded.predict_probability()["up_probability"] == pred["up_probability"]


def test_cli_panel_probability_and_walkforward(tmp_path):
    trained = run(["panel-train", "--probability", "--epochs", "2", *_panel_args(tmp_path)])
    assert trained["model"] == "cross_section_prob"
    assert trained["verdict"] in ("no_edge", "weak_edge", "usable_edge")
    evaluated = run(["panel-evaluate", "--probability", *_panel_args(tmp_path)])
    assert evaluated["accuracy"] == trained["accuracy"]
    assert evaluated["brier"] == trained["brier"]
    predicted = run(["panel-predict", "--probability", "--top-k", "3", *_panel_args(tmp_path)])
    assert isinstance(predicted["ranking"], pd.DataFrame)
    assert 0.0 <= predicted["ranking"]["probability"].iloc[0] <= 1.0

    wf = run(["panel-walkforward", "--initial-train", "40", "--fold-dates", "20",
              "--folds", "2", "--epochs", "2", *_panel_args(tmp_path)])
    assert isinstance(wf, dict)
    assert "accuracy" in wf["linear"]
    assert "verdict" in wf["linear"]


def test_cli_direction_probability(tmp_path):
    trained = run(["direction-train", "--epochs", "2", *_direction_args(tmp_path)])
    assert trained["verdict"] in ("no_edge", "weak_edge", "usable_edge")
    assert 0.0 <= trained["accuracy"] <= 1.0
    evaluated = run(["direction-evaluate", *_direction_args(tmp_path)])
    assert evaluated["accuracy"] == trained["accuracy"]
    predicted = run(["direction-predict", *_direction_args(tmp_path)])
    assert 0.0 <= predicted["up_probability"] <= 1.0
