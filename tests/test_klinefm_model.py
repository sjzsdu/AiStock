"""KLineFM P1 模型/训练/实验测试：结构、损失、泄漏阻断、可复现性与 CLI 报告。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ai_stocks.klinefm import data as klinefm_data
from ai_stocks.klinefm.synthetic import make_synthetic_bars
from ai_stocks.klinefm_model.__main__ import main as cli_main
from ai_stocks.klinefm_model.config import (
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
    load_experiment_config,
)
from ai_stocks.klinefm_model.experiment import run_experiment, strip_runtime_fields
from ai_stocks.klinefm_model.losses import (
    compute_multitask_loss,
    direction_loss,
    excess_loss,
    pinball_loss,
    risk_loss,
)
from ai_stocks.klinefm_model.model import KLineFMModel
from ai_stocks.klinefm_model.samples_io import load_bars_frame, normalize_bars_frame
from ai_stocks.klinefm_model.trainer import _build_scheduler
from ai_stocks.klinefm_model.evaluation import model_score_vector
from ai_stocks.klinefm_eval.samples import LeakageAuditError


def _tiny_model_cfg(**overrides) -> ModelConfig:
    base = dict(
        window_len=12,
        patch_len=4,
        in_features=10,
        d_model=8,
        nhead=2,
        temporal_layers=1,
        ffn_ratio=2,
        dropout=0.0,
        rope=True,
        horizons=(1, 5),
        n_buckets=3,
    )
    base.update(overrides)
    return ModelConfig(**base)


def _tiny_experiment_cfg(seed: int = 42, **train_overrides) -> ExperimentConfig:
    model = ModelConfig(
        window_len=12, patch_len=4, in_features=10, d_model=8, nhead=2,
        temporal_layers=1, ffn_ratio=2, dropout=0.0, rope=True,
        horizons=(1, 5), n_buckets=3,
    )
    train_base = dict(
        seed=seed, epochs=2, head_epochs=1, batch_size=32, warmup_steps=2,
        lr_head=1e-2, lr_backbone=1e-3, patience=1,
    )
    train_base.update(train_overrides)
    return ExperimentConfig(model=model, train=TrainConfig(**train_base))


def _tiny_data_cfg() -> "klinefm_data.DataConfig":
    return klinefm_data.DataConfig(
        window_len=12, horizons=(1, 5), train_end="2019-06-01",
        val_end="2019-10-01", test_end="2020-01-01", embargo_days=21,
    )


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

def test_default_config_matches_v0_architecture():
    cfg = ExperimentConfig()
    m, t = cfg.model, cfg.train
    assert (m.window_len, m.patch_len, m.in_features) == (120, 10, 10)
    assert (m.d_model, m.nhead, m.temporal_layers, m.ffn_ratio) == (192, 6, 6, 4)
    assert m.dropout == pytest.approx(0.1)
    assert m.rope is True and m.use_vision_branch is False
    assert m.horizons == (1, 5, 20) and m.n_buckets == 3
    assert (t.epochs, t.head_epochs, t.patience) == (15, 2, 4)
    assert t.lr_head == pytest.approx(1e-3) and t.lr_backbone == pytest.approx(3e-5)
    assert t.weight_decay == pytest.approx(0.05) and t.warmup_steps == 1000
    assert t.early_stop_metric == "val_rankic_5d"
    assert (t.loss_dir_weight, t.loss_excess_weight, t.loss_risk_weight) == pytest.approx(
        (0.4, 0.4, 0.2)
    )


def test_v0_yaml_loads_equivalent_to_defaults():
    pytest.importorskip("yaml")
    path = Path(__file__).resolve().parents[1] / "ai_stocks" / "klinefm_model" / "configs" / "v0.yaml"
    assert load_experiment_config(path) == ExperimentConfig()


def test_config_validation_rejects_bad_values():
    with pytest.raises(ValueError):
        ModelConfig(window_len=120, patch_len=7)
    with pytest.raises(ValueError):
        ModelConfig(d_model=6, nhead=2, rope=True)
    with pytest.raises(ValueError):
        ModelConfig(use_vision_branch=True)
    with pytest.raises(ValueError):
        TrainConfig(early_stop_metric="unknown_metric")
    with pytest.raises(ValueError):
        TrainConfig(head_epochs=99, epochs=15)
    with pytest.raises(ValueError):
        load_experiment_config(path=None, overrides={"model": {"unknown_field": 1}})
    with pytest.raises(ValueError, match="horizon=20"):
        ExperimentConfig(
            model=ModelConfig(horizons=(1, 5)),
            train=TrainConfig(early_stop_metric="val_rankic_20d"),
        )


def test_scheduler_warmup_clamped_to_total_steps():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.0)
    scheduler = _build_scheduler(opt, total_steps=4, warmup_steps=100)
    scales = []
    for _ in range(4):
        scales.append(scheduler.get_last_lr()[0])
        opt.step()
        scheduler.step()
    assert scales == pytest.approx([0.25, 0.5, 0.75, 1.0])


def test_json_config_overrides_and_unknown_section(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"seed": 7, "model": {"d_model": 12, "nhead": 2, "horizons": [1, 5]},
                                "finetune": {"epochs": 3, "head_epochs": 1}}))
    cfg = load_experiment_config(path)
    assert cfg.model.d_model == 12 and cfg.model.horizons == (1, 5)
    assert cfg.train.epochs == 3 and cfg.train.head_epochs == 1 and cfg.train.seed == 7
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"mystery": {}}))
    with pytest.raises(ValueError):
        load_experiment_config(bad)


# ---------------------------------------------------------------------------
# 模型结构
# ---------------------------------------------------------------------------

def test_model_forward_shapes_and_parameter_groups():
    cfg = _tiny_model_cfg()
    model = KLineFMModel(cfg)
    x = torch.randn(4, cfg.window_len, cfg.in_features)
    out = model(x)
    assert out["representation"].shape == (4, cfg.d_model)
    assert out["direction_logits"].shape == (4, len(cfg.horizons), cfg.n_buckets)
    assert out["excess"].shape == (4, len(cfg.horizons))
    assert out["risk_point"].shape == (4, 2 * len(cfg.horizons))
    assert out["risk_quantile"].shape == (4, 2 * len(cfg.horizons))
    n_backbone = sum(p.numel() for p in model.backbone_parameters())
    n_heads = sum(p.numel() for p in model.head_parameters())
    assert model.count_parameters() == n_backbone + n_heads
    assert n_backbone > 0 and n_heads > 0


def test_model_forward_matches_v0_shapes():
    cfg = ModelConfig(dropout=0.0)
    model = KLineFMModel(cfg)
    x = torch.zeros(2, 120, 10)
    out = model(x)
    assert out["direction_logits"].shape == (2, 3, 3)
    assert out["excess"].shape == (2, 3)
    assert out["risk_point"].shape == (2, 6)
    # 约 5M 参数（架构文档 v0 量级）
    assert 2_000_000 < model.count_parameters() < 9_000_000


def test_backbone_freeze_unfreeze_and_grad_flow():
    cfg = _tiny_model_cfg()
    model = KLineFMModel(cfg)
    model.freeze_backbone()
    assert all(not p.requires_grad for p in model.backbone_parameters())
    assert all(p.requires_grad for p in model.head_parameters())
    model.unfreeze_backbone()
    assert all(p.requires_grad for p in model.backbone_parameters())

    model.train()
    x = torch.randn(4, cfg.window_len, cfg.in_features)
    out = model(x)
    loss = out["excess"].pow(2).mean() + out["direction_logits"].sum() * 0.0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.backbone_parameters())


def test_model_rejects_wrong_input_shape():
    model = KLineFMModel(_tiny_model_cfg())
    with pytest.raises(ValueError):
        model(torch.randn(2, 10, 10))
    with pytest.raises(ValueError):
        model(torch.randn(2, 12, 9))


def test_rope_rotation_preserves_norm_and_position_changes():
    cfg = _tiny_model_cfg(rope=True, pooling="last_mean")
    model = KLineFMModel(cfg).eval()
    x = torch.randn(3, cfg.window_len, cfg.in_features)
    with torch.no_grad():
        first = model(x)["excess"]
        second = model(x)["excess"]
        shifted = model(x.flip(1))["excess"]
    assert torch.allclose(first, second, atol=1e-6)
    assert not torch.allclose(first, shifted, atol=1e-5)


# ---------------------------------------------------------------------------
# 损失函数
# ---------------------------------------------------------------------------

def test_direction_loss_matches_cross_entropy():
    logits = torch.zeros(2, 2, 3)
    buckets = torch.tensor([[0, 2], [1, 1]])
    assert direction_loss(logits, buckets).item() == pytest.approx(float(np.log(3.0)))


def test_excess_huber_and_pinball_known_values():
    pred = torch.tensor([[1.0, 0.0]])
    target = torch.tensor([[0.0, 0.5]])
    # 残差 1.0 -> huber=0.5；残差 -0.5 -> huber=0.5*0.25=0.125；均值 0.3125
    assert excess_loss(pred, target, delta=1.0).item() == pytest.approx(0.3125)
    assert excess_loss(torch.full((2, 2), 2.0), torch.zeros(2, 2), delta=1.0).item() == pytest.approx(1.5)

    q_pred = torch.tensor([[0.0, 1.0]])
    q_target = torch.tensor([[1.0, 0.0]])
    # 残差 +1 -> 0.9；残差 -1 -> 0.1
    assert pinball_loss(q_pred, q_target, quantile=0.9).item() == pytest.approx(0.5)


def test_risk_loss_and_multitask_weighting():
    point = torch.zeros(2, 2)
    quant = torch.zeros(2, 2)
    target = torch.full((2, 2), 2.0)
    total, huber_part, pinball_part = risk_loss(point, quant, target, delta=1.0, quantile=0.9)
    assert huber_part.item() == pytest.approx(1.5)
    assert pinball_part.item() == pytest.approx(0.9 * 2.0)
    assert total.item() == pytest.approx(1.5 + 1.8)

    cfg = TrainConfig()
    b, h, c = 2, 2, 3
    outputs = {
        "direction_logits": torch.zeros(b, h, c),
        "excess": torch.full((b, h), 2.0),
        "risk_point": torch.zeros(b, 2 * h),
        "risk_quantile": torch.full((b, 2 * h), -1.0),
    }
    batch = {
        "direction": torch.zeros(b, h, dtype=torch.long),
        "excess": torch.zeros(b, h),
        "max_dd": torch.zeros(b, h),
        "future_vol": torch.zeros(b, h),
    }
    loss, parts = compute_multitask_loss(outputs, batch, cfg)
    l_dir = float(np.log(c))
    l_excess = 1.5
    l_risk = 0.9  # point 残差 0 -> huber 0；quantile 残差 1 -> pinball 0.9
    expected = 0.4 * l_dir + 0.4 * l_excess + 0.2 * l_risk
    assert loss.item() == pytest.approx(expected)
    assert parts["loss"] == pytest.approx(expected)
    assert parts["loss_dir"] == pytest.approx(l_dir)
    assert parts["loss_excess"] == pytest.approx(l_excess)
    assert parts["loss_risk"] == pytest.approx(l_risk)


# ---------------------------------------------------------------------------
# 数据 I/O 与评估辅助
# ---------------------------------------------------------------------------

def test_samples_io_normalizes_and_roundtrips_csv(tmp_path):
    bars = make_synthetic_bars(n_symbols=3, n_days=30, seed=1, start="2020-01-02")
    csv_path = tmp_path / "bars.csv"
    bars.to_csv(csv_path, index=False)
    loaded = load_bars_frame(csv_path)
    pd.testing.assert_frame_equal(
        loaded, normalize_bars_frame(bars), check_exact=False, rtol=1e-9, atol=1e-12
    )
    assert loaded["trade_date"].dtype == "datetime64[ns]"
    assert all(pd.api.types.is_bool_dtype(loaded[c]) for c in ("is_suspended", "limit_up", "limit_down"))

    # 文本布尔与日期过滤
    raw = bars.head(10).copy()
    raw["is_suspended"] = raw["is_suspended"].map({True: "true", False: "false"})
    norm = normalize_bars_frame(raw)
    assert pd.api.types.is_bool_dtype(norm["is_suspended"])
    filtered = load_bars_frame(csv_path, start="2020-01-10", end="2020-01-20")
    assert filtered["trade_date"].min() >= pd.Timestamp("2020-01-10")
    assert filtered["trade_date"].max() <= pd.Timestamp("2020-01-20")

    with pytest.raises(ValueError):
        normalize_bars_frame(bars.drop(columns=["bench_close"]))
    with pytest.raises(FileNotFoundError):
        load_bars_frame(tmp_path / "missing.csv")


@pytest.mark.parametrize("column", ("is_suspended", "limit_up", "limit_down"))
@pytest.mark.parametrize("missing", ("", "nan", "none", np.nan, None, pd.NA))
def test_samples_io_rejects_missing_bool_flags(tmp_path, column, missing):
    bars = make_synthetic_bars(n_symbols=2, n_days=30, seed=3, start="2020-01-02")
    raw = bars.copy()
    raw[column] = raw[column].astype(object)
    raw.loc[raw.index[0], column] = missing

    # 缺失标志不能被静默转成 False（否则 leakage_audit 仅查 dtype 会放行）
    with pytest.raises(ValueError, match=column):
        normalize_bars_frame(raw)
    csv_path = tmp_path / "missing_flag.csv"
    raw.to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match=column):
        load_bars_frame(csv_path)


@pytest.mark.parametrize("bad_value", (2.0, -1.0, 0.5, "unknown", "yep"))
def test_samples_io_rejects_invalid_bool_flag_values(bad_value):
    bars = make_synthetic_bars(n_symbols=2, n_days=30, seed=3, start="2020-01-02")
    raw = bars.copy()
    raw["is_suspended"] = bad_value
    with pytest.raises(ValueError, match="is_suspended"):
        normalize_bars_frame(raw)


def test_trade_flags_present_does_not_launder_missing_flags():
    """leakage_audit 只校验 bool dtype，I/O 必须在入口拒绝缺失而非靠审计兜底。"""
    bars = make_synthetic_bars(n_symbols=2, n_days=30, seed=3, start="2020-01-02")
    raw = bars.copy()
    raw["is_suspended"] = raw["is_suspended"].astype(object)
    raw.loc[raw.index[0], "is_suspended"] = ""
    with pytest.raises(ValueError, match="is_suspended"):
        normalize_bars_frame(raw)

    laundered = raw.copy()
    laundered["is_suspended"] = laundered["is_suspended"].replace("", False).astype(bool)
    assert klinefm_data.leakage_audit(laundered, klinefm_data.DataConfig())["trade_flags_present"]


def test_model_score_vector_picks_primary_horizon():
    preds = {"excess": np.array([[1.0, 5.0, 9.0], [2.0, 6.0, 10.0]])}
    np.testing.assert_array_equal(model_score_vector(preds, (1, 5, 20), 5), [5.0, 6.0])
    with pytest.raises(ValueError):
        model_score_vector(preds, (1, 5, 20), 3)


# ---------------------------------------------------------------------------
# 训练：泄漏阻断、可复现性、早停与测试集隔离
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic_bars():
    return make_synthetic_bars(n_symbols=5, n_days=260, seed=7, start="2019-01-02")


def test_leakage_audit_blocks_training_before_fit(synthetic_bars):
    cfg = _tiny_data_cfg()
    broken = synthetic_bars.drop(columns=["adj_factor"])
    with pytest.raises(LeakageAuditError):
        run_experiment(
            broken, cfg, _tiny_experiment_cfg(), seeds=(42,), include_baselines=False,
        )

    nan_bench = synthetic_bars.copy()
    nan_bench.loc[nan_bench.index[0], "bench_close"] = np.nan
    with pytest.raises(LeakageAuditError):
        run_experiment(
            nan_bench, cfg, _tiny_experiment_cfg(), seeds=(42,), include_baselines=False,
        )


def test_same_seed_is_reproducible_and_different_seed_differs(synthetic_bars):
    cfg = _tiny_data_cfg()
    exp = _tiny_experiment_cfg(seed=42)
    first = run_experiment(synthetic_bars, cfg, exp, seeds=(42,), include_baselines=False)
    second = run_experiment(synthetic_bars, cfg, exp, seeds=(42,), include_baselines=False)
    assert first["seeds"]["42"]["history"] == second["seeds"]["42"]["history"]
    assert first["seeds"]["42"]["val"] == second["seeds"]["42"]["val"]
    for key in first["_checkpoint_states"][42]:
        assert torch.equal(first["_checkpoint_states"][42][key], second["_checkpoint_states"][42][key])

    other = run_experiment(synthetic_bars, cfg, _tiny_experiment_cfg(seed=43), seeds=(43,), include_baselines=False)
    assert other["seeds"]["43"]["val"] != first["seeds"]["42"]["val"]
    assert not torch.equal(
        other["_checkpoint_states"][43]["excess_head.proj.weight"],
        first["_checkpoint_states"][42]["excess_head.proj.weight"],
    )


def test_best_epoch_selection_and_early_stop_only_use_val(synthetic_bars):
    cfg = _tiny_data_cfg()
    exp = _tiny_experiment_cfg(seed=42, epochs=5, head_epochs=1, patience=1, early_stop_metric="val_rankic_5d")
    report = run_experiment(synthetic_bars, cfg, exp, seeds=(42,), include_baselines=False)
    entry = report["seeds"]["42"]
    history = entry["history"]
    metric_name = "val_rankic_5d"
    values = [row[metric_name] for row in history]
    best_idx = int(np.nanargmax(values))
    assert entry["best_epoch"] == history[best_idx]["epoch"]
    assert entry["best_metric_value"] == pytest.approx(values[best_idx])
    assert entry["epochs_run"] == len(history) <= 5
    # 头阶段（epoch <= head_epochs）不计入早停坏 epoch：最早只能在 head_epochs + patience + 1 停
    if entry["stopped_early"]:
        assert entry["epochs_run"] >= 3
        assert entry["epochs_run"] < 5
    # 方向分档阈值来自训练集 label_spec，验证指标只用 val 样本
    assert entry["val"]["eval_signal_days"] > 0


def test_test_split_untouched_unless_eval_test_enabled(synthetic_bars, monkeypatch):
    calls: list[str] = []
    original = klinefm_data.generate_samples

    def spy(bars, cfg, split, *args, **kwargs):
        calls.append(split)
        return original(bars, cfg, split, *args, **kwargs)

    monkeypatch.setattr(klinefm_data, "generate_samples", spy)
    cfg = _tiny_data_cfg()
    exp = _tiny_experiment_cfg(seed=42)
    report = run_experiment(
        synthetic_bars, cfg, exp, seeds=(42,), module=klinefm_data, include_baselines=False,
    )
    assert calls == ["train", "val"]
    assert "test" not in report and "test" not in report["aggregate"]

    calls.clear()
    report_test = run_experiment(
        synthetic_bars, cfg, exp, seeds=(42,), module=klinefm_data,
        include_baselines=False, eval_test=True,
    )
    assert calls == ["train", "val", "test"]
    assert "test" in report_test and "42" in report_test["test"]
    assert "test" in report_test["aggregate"]
    assert "test" in strip_runtime_fields(report_test)


# ---------------------------------------------------------------------------
# CLI 端到端
# ---------------------------------------------------------------------------

def test_cli_synthetic_end_to_end_and_reproducible(tmp_path):
    base_args = [
        "--synthetic", "--synthetic-symbols", "5", "--synthetic-days", "320",
        "--window-len", "20", "--horizons", "5", "--patch-len", "5",
        "--d-model", "8", "--nhead", "2", "--layers", "1", "--ffn-ratio", "2",
        "--epochs", "1", "--head-epochs", "0", "--batch-size", "32",
        "--warmup-steps", "2", "--seeds", "42", "--no-baselines",
        "--eval-test", "--save-checkpoints",
    ]
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    assert cli_main([*base_args, "--out-dir", str(out1)]) == 0
    assert cli_main([*base_args, "--out-dir", str(out2)]) == 0
    assert (out1 / "report.json").read_text(encoding="utf-8") == (out2 / "report.json").read_text(encoding="utf-8")
    assert (out1 / "report.md").read_text(encoding="utf-8") == (out2 / "report.md").read_text(encoding="utf-8")
    assert (out1 / "checkpoints" / "seed42.pt").is_file()

    payload = json.loads((out1 / "report.json").read_text(encoding="utf-8"))
    assert payload["meta"]["leakage_audit"]["schema_complete"] is True
    assert all(payload["meta"]["leakage_audit"].values())
    assert payload["meta"]["horizon"] == 5
    assert set(payload["seeds"]) == {"42"}
    assert payload["test"]["42"]["eval_sample_count"] > 0
    assert "_checkpoint_states" not in payload

    md = (out1 / "report.md").read_text(encoding="utf-8")
    assert "## 3. 验证集多随机种子结果" in md
    assert "### 3.1 测试集最终评估" in md
    assert "## 5. 验收对照" in md
    assert payload["meta"]["data_source"] == "synthetic"
    assert any("WAN-496" in note for note in payload["meta"]["notes"])

    cfg_payload = json.loads((out1 / "experiment_config.json").read_text(encoding="utf-8"))
    assert cfg_payload["train"]["seed"] == 42 or cfg_payload["train"].get("seeds") == [42]
    assert cfg_payload["model"]["window_len"] == 20
    assert cfg_payload["model"]["patch_len"] == 5


def test_cli_bars_csv_path(tmp_path):
    bars = make_synthetic_bars(n_symbols=4, n_days=220, seed=3, start="2019-01-02")
    bars_path = tmp_path / "bars.csv"
    bars.to_csv(bars_path, index=False)
    out_dir = tmp_path / "out"
    rc = cli_main([
        "--bars", str(bars_path),
        "--window-len", "20", "--horizons", "5", "--patch-len", "5",
        "--d-model", "8", "--nhead", "2", "--layers", "1", "--ffn-ratio", "2",
        "--epochs", "1", "--head-epochs", "0", "--batch-size", "32",
        "--warmup-steps", "2", "--seeds", "42", "--no-baselines",
        "--n-quantiles", "3",
        "--train-end", "2019-06-01", "--val-end", "2019-09-01", "--test-end", "2019-12-01",
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    payload = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert payload["meta"]["data"]["rows"] == len(bars)
    assert payload["meta"]["data"]["symbols"] == 4
    assert "test" not in payload
    assert payload["seeds"]["42"]["val"]["eval_sample_count"] > 0
