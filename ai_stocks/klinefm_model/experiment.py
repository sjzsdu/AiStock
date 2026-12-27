"""P1 多随机种子实验 runner：一次训练 + 验证集评估 + 同口径朴素基线对比。"""

from __future__ import annotations

import hashlib
import platform
from dataclasses import asdict, is_dataclass, replace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from ai_stocks.klinefm_eval.samples import (
    SampleSet,
    generate_samples,
    load_klinefm_data_module,
    run_leakage_audit,
)

from .config import ExperimentConfig, TrainConfig
from .evaluation import (
    evaluate_baselines_on_split,
    evaluate_scores_on_split,
    model_score_vector,
)
from .trainer import (
    KLineFMTrainer,
    TrainingResult,
    predict_tensors,
    resolve_device,
    tensors_from_samples,
)

MODEL_DEFINITIONS: dict[str, str] = {
    "val_rankic_5d": "验证集 5 日超额收益回归输出的逐日截面 Spearman RankIC 均值",
    "val_icir_5d": "验证集 5 日 RankIC 均值 / 标准差（日频，未年化）",
    "val_direction_acc_5d": "验证集 5 日方向分档 Top-1 准确率（诊断用，非早停指标）",
    "label_monotonicity": "按预测分分 Q 层后各层 5 日 label 均值的 Spearman 单调性（低→高）",
    "quantile_monotonicity": "扣费回测中各分层组合持有期实际收益均值的 Spearman 单调性",
    "quantile_returns": "各分层组合在持有期内的等权实际收益均值（低→高）",
    "quantile_spread": "最高层 - 最低层持有期收益（回测口径）",
    "annualized_excess_return": "最高分位多头扣费后年化收益 - 基准指数买入持有年化收益",
    "long_short_annualized_return": "多空组合（最高层 +1 / 最低层 -1）扣费后年化收益",
}

AGGREGATE_METRICS: tuple[str, ...] = (
    "rank_ic_mean",
    "rank_ic_std",
    "icir",
    "ic_positive_ratio",
    "label_monotonicity",
    "quantile_monotonicity",
    "quantile_spread",
    "annualized_return",
    "annualized_excess_return",
    "max_drawdown",
    "turnover",
    "long_short_annualized_return",
)


def data_fingerprint(bars: pd.DataFrame) -> str:
    """对 bars 全部行做稳定指纹，用于报告可复现性核对。"""
    frame = bars.reset_index(drop=True)
    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:16]


def _cfg_to_dict(cfg: Any) -> dict[str, Any]:
    if is_dataclass(cfg):
        raw = asdict(cfg)
    elif isinstance(cfg, Mapping):
        raw = dict(cfg)
    else:
        raw = {k: getattr(cfg, k) for k in dir(cfg) if not k.startswith("_") and not callable(getattr(cfg, k))}
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, tuple):
            out[key] = list(value)
        elif isinstance(value, np.integer):
            out[key] = int(value)
        elif isinstance(value, np.floating):
            out[key] = float(value)
        else:
            out[key] = value
    return out


def _check_model_data_compatibility(cfg: ExperimentConfig, data_cfg: Any, in_features: int) -> None:
    model = cfg.model
    expected_horizons = tuple(int(h) for h in getattr(data_cfg, "horizons", model.horizons))
    if model.window_len != int(data_cfg.window_len):
        raise ValueError(
            f"ModelConfig.window_len={model.window_len} 与 DataConfig.window_len={data_cfg.window_len} 不一致"
        )
    if tuple(model.horizons) != expected_horizons:
        raise ValueError(
            f"ModelConfig.horizons={model.horizons} 与 DataConfig.horizons={expected_horizons} 不一致"
        )
    if model.in_features != int(in_features):
        raise ValueError(
            f"ModelConfig.in_features={model.in_features} 与窗口特征维度 {in_features} 不一致"
        )
    if model.n_buckets != int(getattr(data_cfg, "n_buckets", model.n_buckets)):
        raise ValueError(
            f"ModelConfig.n_buckets={model.n_buckets} 与 DataConfig.n_buckets={data_cfg.n_buckets} 不一致"
        )


def _summarize(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan"), "n": 0}
    std = float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0
    return {
        "mean": float(np.mean(finite)),
        "std": std,
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "n": int(len(finite)),
    }


def aggregate_seed_metrics(
    per_seed: Mapping[str, Mapping[str, Any]], keys: Iterable[str] = AGGREGATE_METRICS
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key in keys:
        values = [metrics.get(key) for metrics in per_seed.values()]
        if all(v is None for v in values):
            continue
        out[key] = _summarize([float("nan") if v is None else float(v) for v in values])
    return out


def build_acceptance_summary(
    seed_val_metrics: Mapping[str, Mapping[str, Any]],
    baselines_val: Mapping[str, Mapping[str, Any]],
    *,
    horizon: int = 5,
) -> dict[str, Any]:
    """按验收口径汇总（只陈述数值事实，不替代人工判断）。"""
    signal_baselines = {
        name: metrics for name, metrics in baselines_val.items()
        if metrics.get("supports_signal_metrics", True)
    }
    best_baseline_rankic = None
    best_baseline_icir = None
    best_rankic_name = None
    best_icir_name = None
    for name, metrics in signal_baselines.items():
        rank_ic = metrics.get("rank_ic_mean")
        icir = metrics.get("icir")
        if rank_ic is not None and np.isfinite(rank_ic):
            if best_baseline_rankic is None or rank_ic > best_baseline_rankic:
                best_baseline_rankic, best_rankic_name = float(rank_ic), name
        if icir is not None and np.isfinite(icir):
            if best_baseline_icir is None or icir > best_baseline_icir:
                best_baseline_icir, best_icir_name = float(icir), name

    rankic_values = {
        seed: float(metrics.get("rank_ic_mean")) for seed, metrics in seed_val_metrics.items()
    }
    icir_values = {
        seed: float(metrics.get("icir")) for seed, metrics in seed_val_metrics.items()
    }
    mono_values = {
        seed: float(metrics.get("quantile_monotonicity")) for seed, metrics in seed_val_metrics.items()
    }
    spread_values = {
        seed: float(metrics.get("quantile_spread")) for seed, metrics in seed_val_metrics.items()
    }
    rankic_arr = np.asarray(list(rankic_values.values()), dtype=np.float64)
    icir_arr = np.asarray(list(icir_values.values()), dtype=np.float64)

    rankic_above = (
        None if best_baseline_rankic is None
        else {seed: bool(np.isfinite(v) and v > best_baseline_rankic) for seed, v in rankic_values.items()}
    )
    icir_above = (
        None if best_baseline_icir is None
        else {seed: bool(np.isfinite(v) and v > best_baseline_icir) for seed, v in icir_values.items()}
    )
    monotonic_flags = {
        seed: bool(np.isfinite(mono_values[seed]) and mono_values[seed] > 0 and spread_values[seed] > 0)
        for seed in seed_val_metrics
    }
    return {
        "horizon": int(horizon),
        "best_baseline_rankic": {"name": best_rankic_name, "value": best_baseline_rankic},
        "best_baseline_icir": {"name": best_icir_name, "value": best_baseline_icir},
        "model_rankic_mean_across_seeds": float(np.nanmean(rankic_arr)) if len(rankic_arr) else float("nan"),
        "model_icir_mean_across_seeds": float(np.nanmean(icir_arr)) if len(icir_arr) else float("nan"),
        "rankic_above_best_baseline_per_seed": rankic_above,
        "icir_above_best_baseline_per_seed": icir_above,
        "rankic_all_seeds_above_best_baseline": (
            None if rankic_above is None else bool(all(rankic_above.values()))
        ),
        "icir_all_seeds_above_best_baseline": (
            None if icir_above is None else bool(all(icir_above.values()))
        ),
        "quantile_monotonic_per_seed": monotonic_flags,
        "quantile_monotonic_all_seeds": bool(all(monotonic_flags.values())) if monotonic_flags else None,
    }


def run_experiment(
    bars: pd.DataFrame,
    data_cfg: Any,
    experiment_cfg: ExperimentConfig | None = None,
    *,
    seeds: Sequence[int] = (42, 43, 44),
    module: Any = None,
    device: str | torch.device = "cpu",
    eval_horizon: int | None = None,
    n_quantiles: int = 5,
    cost_bps: float = 10.0,
    holding_days: int | None = None,
    eval_test: bool = False,
    include_baselines: bool = True,
    data_source: str | None = None,
    progress: Any = None,
) -> dict[str, Any]:
    """多随机种子训练并评估；返回可直接 JSON 序列化的报告字典。"""
    cfg = experiment_cfg or ExperimentConfig()
    model_cfg, train_cfg = cfg.model, cfg.train
    seeds = tuple(int(s) for s in seeds)
    if not seeds:
        raise ValueError("至少需要一个随机种子")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds 不能重复")
    module = module or load_klinefm_data_module()
    dev = resolve_device(device)

    audit_result = run_leakage_audit(bars, data_cfg, module)
    horizons = tuple(int(h) for h in data_cfg.horizons)
    train = generate_samples(module, bars, data_cfg, "train", horizons=horizons, audit=False)
    val = generate_samples(
        module, bars, data_cfg, "val", label_spec=train.label_spec, horizons=horizons, audit=False
    )
    if len(train) == 0 or len(val) == 0:
        raise ValueError(f"训练/验证样本为空：train={len(train)} val={len(val)}")
    _check_model_data_compatibility(cfg, data_cfg, train.X.shape[-1])
    primary = int(eval_horizon if eval_horizon is not None else (5 if 5 in horizons else horizons[len(horizons) // 2]))
    if primary not in horizons:
        raise ValueError(f"eval_horizon={primary} 不在 horizons={horizons} 中")

    train_tensors = tensors_from_samples(train)
    val_tensors = tensors_from_samples(val)
    resolved_holding = int(holding_days or primary)

    baselines_val: dict[str, dict[str, Any]] = {}
    if include_baselines:
        baselines_val = evaluate_baselines_on_split(
            train, val, bars, horizon=primary, n_quantiles=n_quantiles,
            cost_bps=cost_bps, holding_days=resolved_holding,
        )

    per_seed: dict[str, dict[str, Any]] = {}
    restored_models: dict[int, Any] = {}
    checkpoint_states: dict[int, dict[str, torch.Tensor]] = {}
    for seed in seeds:
        seed_cfg = replace(train_cfg, seed=seed)
        trainer = KLineFMTrainer(
            model_cfg, seed_cfg, device=dev, val_horizon=primary, n_quantiles=n_quantiles,
        )
        if progress is not None:
            progress(f"seed={seed} 开始训练：train={len(train)} val={len(val)} "
                     f"params={trainer.model.count_parameters()} device={dev}")
        result: TrainingResult = trainer.fit(train_tensors, val_tensors)
        predictions = result.best_val_predictions
        scores = model_score_vector(predictions, val.horizons, primary)
        val_eval = evaluate_scores_on_split(
            scores, val, bars, horizon=primary, n_quantiles=n_quantiles,
            cost_bps=cost_bps, holding_days=resolved_holding,
        )
        extra = {
            k: v for k, v in (result.best_val_metrics or {}).items()
            if k not in val_eval
        }
        seed_entry: dict[str, Any] = {
            "seed": seed,
            "best_epoch": int(result.best_epoch),
            "epochs_run": int(result.epochs_run),
            "stopped_early": bool(result.stopped_early),
            "early_stop_metric": train_cfg.early_stop_metric,
            "best_metric_value": float(result.best_metric_value),
            "amp_used": bool(result.amp_used),
            "val": {**val_eval, **extra},
            "history": result.history,
        }
        per_seed[str(seed)] = seed_entry
        checkpoint_states[seed] = result.best_state
        restored_models[seed] = result.restored_model().to(dev)
        if progress is not None:
            print(
                f"[seed={seed}] best_epoch={result.best_epoch} epochs_run={result.epochs_run} "
                f"val_rankic_5d={val_eval['rank_ic_mean']:.4f} val_icir={val_eval['icir']:.4f} "
                f"quantile_monotonicity={val_eval.get('quantile_monotonicity'):.4f}",
                flush=True,
            )

    test_results: dict[str, Any] = {}
    if eval_test:
        # 测试集只在所有 seed 的配置与早停结束后评估一次
        test = generate_samples(
            module, bars, data_cfg, "test", label_spec=train.label_spec,
            horizons=horizons, audit=False,
        )
        test_tensors = tensors_from_samples(test)
        for seed in seeds:
            model = restored_models[seed]
            model.eval()
            preds = predict_tensors(
                model, test_tensors, device=dev, batch_size=max(train_cfg.batch_size, 512),
                use_amp=False,
            )
            scores = model_score_vector(preds, test.horizons, primary)
            test_results[str(seed)] = evaluate_scores_on_split(
                scores, test, bars, horizon=primary, n_quantiles=n_quantiles,
                cost_bps=cost_bps, holding_days=resolved_holding,
            )

    seed_val_metrics = {seed: entry["val"] for seed, entry in per_seed.items()}
    aggregate: dict[str, Any] = {"val": aggregate_seed_metrics(seed_val_metrics)}
    if test_results:
        aggregate["test"] = aggregate_seed_metrics(test_results)
    acceptance = build_acceptance_summary(seed_val_metrics, baselines_val, horizon=primary)
    n_params = sum(p.numel() for p in restored_models[seeds[0]].parameters()) if restored_models else 0

    data_summary = {
        "rows": int(len(bars)),
        "symbols": int(bars["symbol"].nunique()) if "symbol" in bars.columns else 0,
        "date_start": str(pd.to_datetime(bars["trade_date"]).min().date()) if len(bars) else None,
        "date_end": str(pd.to_datetime(bars["trade_date"]).max().date()) if len(bars) else None,
        "fingerprint_sha256_16": data_fingerprint(bars),
        "n_train_samples": int(len(train)),
        "n_val_samples": int(len(val)),
        "train_date_range": [
            str(train.meta["date"].min().date()), str(train.meta["date"].max().date()),
        ],
        "val_date_range": [
            str(val.meta["date"].min().date()), str(val.meta["date"].max().date()),
        ],
        "train_symbols": int(train.meta["symbol"].nunique()),
        "val_symbols": int(val.meta["symbol"].nunique()),
    }

    report: dict[str, Any] = {
        "meta": {
            "tool": "ai_stocks.klinefm_model",
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "device": str(dev),
            "data_source": data_source or "unspecified",
            "seeds": list(seeds),
            "horizon": primary,
            "horizons": list(horizons),
            "n_quantiles": int(n_quantiles),
            "cost_bps": float(cost_bps),
            "holding_days": resolved_holding,
            "score_definition": f"excess_head_{primary}d",
            "model_config": _cfg_to_dict(model_cfg),
            "train_config": {**_cfg_to_dict(train_cfg), "seed": "per-seed"},
            "data_config": _cfg_to_dict(data_cfg),
            "data": data_summary,
            "leakage_audit": audit_result,
            "n_parameters": int(n_params),
            "definitions": MODEL_DEFINITIONS,
            "notes": [
                "P1 仅训练单股时序主干与三任务头；未启用横截面注意力、自监督预训练与视觉分支。",
                "模型选择与早停只看验证集 val_rankic_5d；测试集仅在最终评估一次。",
                "验证集方向分档阈值来自训练集拟合的 FittedLabelSpec，验证/测试不重拟合。",
                "边界说明：本报告仅用于验证 PatchTST 模型骨架与合成/小样本工程闭环，"
                "不代表真实全市场信号有效；真实信号验证需待 WAN-496 补齐 PIT 复权因子后另开训练任务，"
                "不得据本报告输出收益或选股结论。",
            ],
        },
        "baselines_val": baselines_val,
        "seeds": per_seed,
        "aggregate": aggregate,
        "acceptance": acceptance,
    }
    if test_results:
        report["test"] = test_results
    if test_results:
        report["meta"]["test_date_range"] = [
            str(pd.Timestamp(test.meta["date"].min()).date()),
            str(pd.Timestamp(test.meta["date"].max()).date()),
        ]
    report["_checkpoint_states"] = checkpoint_states  # 仅进程内使用，写报告前移除
    return report


def strip_runtime_fields(report: Mapping[str, Any]) -> dict[str, Any]:
    """移除不可 JSON 序列化的进程内字段（checkpoint state_dict）。"""
    return {k: v for k, v in report.items() if k != "_checkpoint_states"}
