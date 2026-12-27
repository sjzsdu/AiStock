"""CLI 端到端测试：训练落盘 → 评估/预测复用同一 checkpoint。"""

import pytest

from ai_stocks.cli import main, run
from ai_stocks.predictions import StockPrediction


def cli_args(tmp_path, *extra):
    return [
        "--symbol", "601688",
        "--data-dir", str(tmp_path),
        "--synthetic",
        "--synthetic-rows", "160",
        "--sequence-length", "20",
        "--horizon", "3",
        "--batch-size", "8",
        "--seed", "42",
        *extra,
    ]


def test_train_evaluate_predict_reuse_checkpoint(tmp_path, capsys, monkeypatch):
    train_result = run(["train", *cli_args(tmp_path, "--epochs", "2")])
    assert train_result["trained_from_existing_checkpoint"] is False
    checkpoint = train_result["checkpoint"]
    assert checkpoint.exists()

    # 评估与预测阶段禁止触发训练，确保复用已保存模型
    monkeypatch.setattr(StockPrediction, "train", lambda self, *a, **k: (_ for _ in ()).throw(AssertionError("should not train")))

    eval_result = run(["evaluate", *cli_args(tmp_path)])
    assert eval_result["checkpoint"] == checkpoint
    assert eval_result["test_mse"] == train_result["test_mse"]

    predict_result = run(["predict", *cli_args(tmp_path)])
    assert predict_result["checkpoint"] == checkpoint
    assert len(predict_result["predicted_prices"]) == 3
    assert all(5 < price < 25 for price in predict_result["predicted_prices"])
    monkeypatch.undo()

    second_train = run(["train", *cli_args(tmp_path, "--epochs", "2")])
    assert second_train["trained_from_existing_checkpoint"] is True
    assert second_train["checkpoint"] == checkpoint
    out = capsys.readouterr().out
    assert "checkpoint=" in out and "test_mse=" in out


def test_default_synthetic_smoke_command(tmp_path):
    """README 默认合成冒烟命令（train → predict）在默认参数下应跑通。"""
    train_result = run(["train", "--synthetic", "--data-dir", str(tmp_path), "--epochs", "2"])
    assert train_result["trained_from_existing_checkpoint"] is False
    assert train_result["checkpoint"].exists()
    assert "test_mse" in train_result

    predict_result = run(["predict", "--synthetic", "--data-dir", str(tmp_path)])
    assert predict_result["checkpoint"] == train_result["checkpoint"]
    assert len(predict_result["predicted_prices"]) == 5
    assert all(price > 0 for price in predict_result["predicted_prices"])


def test_evaluate_without_checkpoint_exits_clearly(tmp_path):
    with pytest.raises(SystemExit, match="ai-stocks train"):
        main(["evaluate", *cli_args(tmp_path)])


def test_fit_all_and_explicit_checkpoint(tmp_path):
    trained = run(["train", *cli_args(tmp_path, "--fit-all", "--epochs", "2")])
    assert "test_mse" not in trained
    assert trained["checkpoint"].exists()

    predicted = run(["predict", *cli_args(tmp_path, "--fit-all", "--checkpoint", str(trained["checkpoint"]))])
    assert len(predicted["predicted_prices"]) == 3
    assert predicted["checkpoint"] == trained["checkpoint"]

    with pytest.raises(ValueError, match="empty test set"):
        main(["evaluate", *cli_args(tmp_path, "--fit-all")])


def test_eval_subcommand_is_reproducible(tmp_path):
    r1 = run(["eval", "--seed", "42", "--epochs", "2"])
    r2 = run(["eval", "--seed", "42", "--epochs", "2"])
    assert r1["test_mse"] == r2["test_mse"]
    assert r1["predicted_prices"] == r2["predicted_prices"]


def test_parser_exposes_installed_script_name():
    from ai_stocks.cli import build_parser
    assert build_parser().prog == "ai-stocks"


def test_main_returns_zero_exit_code(tmp_path):
    assert main(["eval", "--seed", "42", "--epochs", "1"]) == 0
