from ai_stocks.cli import run


def test_positional_symbol_defaults_and_flag_override(tmp_path):
    trained = run(["train", "601688", "--synthetic", "--epochs", "1",
                   "--data-dir", str(tmp_path)])
    assert trained["symbol"] == "601688"
    evaluated = run(["evaluate", "--synthetic", "--data-dir", str(tmp_path)])
    assert evaluated["symbol"] == "601688"
    assert evaluated["test_mse"] == trained["test_mse"]
    flagged = run(["train", "--symbol", "000001", "--synthetic", "--epochs", "1",
                   "--data-dir", str(tmp_path)])
    assert flagged["symbol"] == "000001"


def test_predict_auto_train_and_direction_probability(tmp_path):
    result = run(["predict", "601688", "--synthetic", "--auto-train", "--epochs", "1",
                  "--data-dir", str(tmp_path)])
    assert result["symbol"] == "601688"
    assert len(result["predicted_prices"]) == 5
    assert 0.0 <= result["up_probability"] <= 1.0
    assert result["direction_verdict"] in ("no_edge", "weak_edge", "usable_edge")
    # 第二次不再训练，直接命中同一 checkpoint
    again = run(["predict", "601688", "--synthetic", "--data-dir", str(tmp_path)])
    assert again["predicted_prices"] == result["predicted_prices"]
    assert again["up_probability"] == result["up_probability"]


def test_models_lists_checkpoints_with_size(tmp_path):
    run(["train", "601688", "--synthetic", "--epochs", "1", "--data-dir", str(tmp_path)])
    run(["direction-train", "601688", "--synthetic", "--epochs", "1", "--data-dir", str(tmp_path)])
    listing = run(["models", "--data-dir", str(tmp_path)])
    assert listing["count"] == 2
    assert listing["total_kb"] > 0
    assert all(row["size_kb"] > 0 for row in listing["models"])
