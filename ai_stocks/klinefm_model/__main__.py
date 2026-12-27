"""python -m ai_stocks.klinefm_model 命令行入口。

示例：
    python -m ai_stocks.klinefm_model --synthetic --out-dir reports/klinefm_model
    python -m ai_stocks.klinefm_model --bars ./data/klinefm_bars.csv \
        --seeds 42,43,44 --out-dir reports/klinefm_model_v0
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, fields, is_dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ai_stocks.klinefm.synthetic import make_synthetic_bars

from .config import ExperimentConfig, ModelConfig, TrainConfig, load_experiment_config
from .experiment import run_experiment, strip_runtime_fields
from .report import write_model_report
from .samples_io import load_bars_frame
from .trainer import resolve_device


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m ai_stocks.klinefm_model",
        description="KLineFM P1 单股 PatchTST 主干与三任务头：训练、验证集评估与多随机种子报告",
    )
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--bars", default=None, help="日线 CSV/Parquet（klinefm_data BARS_SCHEMA）")
    data.add_argument("--synthetic", action="store_true", help="使用确定性合成日线离线运行")
    parser.add_argument("--data-module", default=None, help="数据模块文件路径（默认自动发现 ai_stocks.klinefm.data）")
    parser.add_argument("--synthetic-symbols", type=int, default=8)
    parser.add_argument("--synthetic-days", type=int, default=700)
    parser.add_argument("--synthetic-seed", type=int, default=42)

    parser.add_argument("--config", type=Path, default=None, help="模型/训练配置 YAML 或 JSON（默认用 v0 内置值）")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/klinefm_model"))
    parser.add_argument("--save-checkpoints", action="store_true", help="将每个 seed 的最佳权重保存到 out-dir/checkpoints")

    # 数据切分
    parser.add_argument("--window-len", type=int, default=None)
    parser.add_argument("--horizons", default=None, help="逗号分隔 horizons，默认 1,5,20")
    parser.add_argument("--train-end", default=None)
    parser.add_argument("--val-end", default=None)
    parser.add_argument("--test-end", default=None)
    parser.add_argument("--embargo-days", type=int, default=None)
    parser.add_argument("--n-buckets", type=int, default=None)

    # 模型
    parser.add_argument("--patch-len", type=int, default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--nhead", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--ffn-ratio", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--no-rope", action="store_true")
    parser.add_argument("--pooling", choices=("mean", "last_mean"), default=None)

    # 训练
    parser.add_argument("--seeds", default="42,43,44", help="逗号分隔随机种子（默认 42,43,44）")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--head-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr-head", type=float, default=None)
    parser.add_argument("--lr-backbone", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--amp", choices=("auto", "off", "bf16"), default=None)
    parser.add_argument("--early-stop-metric", default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--min-delta", type=float, default=None)
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--device", default="cpu", help="cpu / cuda / auto（默认 cpu）")

    # 评估
    parser.add_argument("--horizon", type=int, default=None, help="主评估 horizon（默认 5 日，不存在时取中间值）")
    parser.add_argument("--n-quantiles", type=int, default=5)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--holding-days", type=int, default=None)
    parser.add_argument("--eval-test", action="store_true", help="配置冻结后对测试集做一次最终评估")
    parser.add_argument("--no-baselines", action="store_true", help="跳过朴素基线对比")
    return parser.parse_args(argv)


def _parse_seeds(raw: str) -> tuple[int, ...]:
    seeds = tuple(int(x.strip()) for x in raw.split(",") if x.strip())
    if not seeds:
        raise SystemExit("--seeds 不能为空")
    return seeds


def _apply_config_overrides(args: argparse.Namespace, base: ExperimentConfig) -> ExperimentConfig:
    model_updates: dict[str, object] = {}
    train_updates: dict[str, object] = {}
    for arg_name, field_name, cast in (
        ("patch_len", "patch_len", int),
        ("d_model", "d_model", int),
        ("nhead", "nhead", int),
        ("layers", "temporal_layers", int),
        ("ffn_ratio", "ffn_ratio", int),
        ("dropout", "dropout", float),
        ("pooling", "pooling", str),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            model_updates[field_name] = cast(value)
    if args.no_rope:
        model_updates["rope"] = False
    if args.window_len is not None:
        model_updates["window_len"] = int(args.window_len)
    if args.horizons is not None:
        model_updates["horizons"] = tuple(int(x) for x in args.horizons.split(",") if x.strip())
    if args.n_buckets is not None:
        model_updates["n_buckets"] = int(args.n_buckets)
    for arg_name, field_name, cast in (
        ("epochs", "epochs", int),
        ("head_epochs", "head_epochs", int),
        ("batch_size", "batch_size", int),
        ("lr_head", "lr_head", float),
        ("lr_backbone", "lr_backbone", float),
        ("weight_decay", "weight_decay", float),
        ("warmup_steps", "warmup_steps", int),
        ("grad_clip", "grad_clip", float),
        ("amp", "amp", str),
        ("early_stop_metric", "early_stop_metric", str),
        ("patience", "patience", int),
        ("min_delta", "min_delta", float),
        ("num_threads", "num_threads", int),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            train_updates[field_name] = cast(value)
    model_cfg = replace(base.model, **model_updates) if model_updates else base.model
    train_cfg = replace(base.train, **train_updates) if train_updates else base.train
    return ExperimentConfig(model=model_cfg, train=train_cfg)


def _data_overrides(args: argparse.Namespace, model_cfg: ModelConfig) -> dict[str, object]:
    # 窗口/周期/分档以 ModelConfig 为准，保证数据层与模型结构一致
    overrides: dict[str, object] = {
        "window_len": int(model_cfg.window_len),
        "horizons": tuple(int(h) for h in model_cfg.horizons),
        "n_buckets": int(model_cfg.n_buckets),
    }
    if args.embargo_days is not None:
        overrides["embargo_days"] = args.embargo_days
    for arg_name, field_name in (("train_end", "train_end"), ("val_end", "val_end"), ("test_end", "test_end")):
        value = getattr(args, arg_name)
        if value is not None:
            overrides[field_name] = value
    return overrides


def _validate_data_overrides(cfg_cls, overrides: dict[str, object]) -> None:
    if is_dataclass(cfg_cls):
        known = {f.name for f in fields(cfg_cls)}
        unknown = sorted(set(overrides) - known)
        if unknown:
            raise SystemExit(f"数据层 DataConfig 不支持参数：{unknown}")


def _build_synthetic_start(args: argparse.Namespace) -> str:
    if args.train_end is None and args.val_end is None and args.test_end is None:
        return "2015-01-01"
    if args.test_end is not None:
        coverage_end = pd.Timestamp(args.test_end)
    elif args.val_end is not None:
        coverage_end = pd.Timestamp(args.val_end)
    else:
        coverage_end = pd.Timestamp(args.train_end) + pd.DateOffset(months=6)
    n_days = max(int(args.synthetic_days), 1)
    dates = pd.bdate_range(end=coverage_end + pd.Timedelta(days=30), periods=n_days)
    return str(dates[0].date())


def _build_data_config(module, bars: pd.DataFrame, args: argparse.Namespace, overrides: dict[str, object]):
    cfg_cls = module.DataConfig
    _validate_data_overrides(cfg_cls, overrides)
    if args.synthetic and is_dataclass(cfg_cls):
        factory = getattr(module, "default_cfg_for_bars", None)
        if callable(factory):
            base = factory(bars, args.train_end, args.val_end, args.test_end)
            if is_dataclass(base) and not isinstance(base, type):
                return replace(base, **overrides) if overrides else base
    return cfg_cls(**overrides)


def _load_optional_config(path: Path | None) -> ExperimentConfig:
    if path is None:
        return ExperimentConfig()
    return load_experiment_config(path)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    base_cfg = _apply_config_overrides(args, _load_optional_config(args.config))
    model_cfg = base_cfg.model
    train_cfg = base_cfg.train
    seeds = _parse_seeds(args.seeds)

    # 数据切分（window_len / horizons / n_buckets 已同步进 ModelConfig，再下发给 DataConfig）
    data_overrides = _data_overrides(args, model_cfg)

    from ai_stocks.klinefm_eval.samples import load_klinefm_data_module

    module = load_klinefm_data_module(args.data_module)
    if args.synthetic:
        bars = make_synthetic_bars(
            n_symbols=args.synthetic_symbols,
            n_days=args.synthetic_days,
            seed=args.synthetic_seed,
            start=_build_synthetic_start(args),
        )
    else:
        bars = load_bars_frame(Path(args.bars))
    data_cfg = _build_data_config(module, bars, args, data_overrides)

    device = resolve_device(args.device)
    report = run_experiment(
        bars,
        data_cfg,
        ExperimentConfig(model=model_cfg, train=train_cfg),
        seeds=seeds,
        module=module,
        device=device,
        eval_horizon=args.horizon,
        n_quantiles=args.n_quantiles,
        cost_bps=args.cost_bps,
        holding_days=args.holding_days,
        eval_test=args.eval_test,
        include_baselines=not args.no_baselines,
        data_source="synthetic" if args.synthetic else str(args.bars),
        progress=print,
    )
    checkpoint_states = report.pop("_checkpoint_states", {})
    md_path, json_path = write_model_report(strip_runtime_fields(report), args.out_dir)
    config_path = Path(args.out_dir) / "experiment_config.json"
    config_path.write_text(
        json.dumps(
            {
                "model": json.loads(json.dumps(asdict(model_cfg))),
                "train": {**json.loads(json.dumps(asdict(train_cfg))), "seeds": list(seeds)},
                "data": json.loads(json.dumps(asdict(data_cfg), default=str)) if is_dataclass(data_cfg) else {},
            },
            ensure_ascii=False, indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    if args.save_checkpoints:
        ckpt_dir = Path(args.out_dir) / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        for seed, state in checkpoint_states.items():
            torch.save(
                {
                    "model_config": asdict(model_cfg),
                    "train_config": {**asdict(train_cfg), "seed": int(seed)},
                    "state_dict": state,
                },
                ckpt_dir / f"seed{seed}.pt",
            )

    agg = report["aggregate"]["val"]
    print(f"report_md={md_path}")
    print(f"report_json={json_path}")
    print(f"config_json={config_path}")
    print(f"seeds={seeds}")
    print(
        "val_rankic_mean={:.4f} val_icir={:.4f} monotonicity={:.4f}".format(
            float(agg.get("rank_ic_mean", {}).get("mean", float("nan"))),
            float(agg.get("icir", {}).get("mean", float("nan"))),
            float(agg.get("quantile_monotonicity", {}).get("mean", float("nan"))),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
