"""KLineFM P1 训练器：监督微调（先冻结主干训练任务头，再全参低学习率微调）。

可复现性约定：
- 固定 ``seed`` 同时控制参数初始化、dropout 与 DataLoader 洗牌顺序；
- 数据按 (date, symbol) 稳定排序，评估阶段关闭 dropout；
- 不触碰测试集：早停与模型选择只看验证集 ``val_rankic_5d``。
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from ai_stocks.klinefm_eval.metrics import signal_metrics
from ai_stocks.klinefm_eval.samples import SampleSet

from .config import ModelConfig, TrainConfig
from .losses import compute_multitask_loss
from .model import KLineFMModel


def set_seed(seed: int) -> None:
    """固定 Python / NumPy / PyTorch（含 CUDA）随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if isinstance(device, torch.device):
        return device
    name = (device or "cpu").strip().lower()
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("请求了 cuda 设备，但当前环境 torch.cuda.is_available() 为 False")
    return torch.device(name)


def amp_enabled(cfg: TrainConfig, device: torch.device) -> bool:
    if cfg.amp == "off":
        return False
    if cfg.amp == "bf16":
        return True
    return device.type == "cuda" and torch.cuda.is_bf16_supported()


@dataclass
class LabeledTensors:
    """模型训练/推理所需的全部张量（与 SampleSet 样本顺序一致）。"""

    X: np.ndarray
    excess: np.ndarray
    direction: np.ndarray
    max_dd: np.ndarray
    future_vol: np.ndarray
    meta: pd.DataFrame
    horizons: tuple[int, ...]

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {
            "X": torch.from_numpy(self.X[index]),
            "excess": torch.from_numpy(self.excess[index]),
            "direction": torch.from_numpy(self.direction[index]).long(),
            "max_dd": torch.from_numpy(self.max_dd[index]),
            "future_vol": torch.from_numpy(self.future_vol[index]),
        }


def tensors_from_samples(samples: SampleSet) -> LabeledTensors:
    """把数据层 SampleSet 转为模型张量；方向分档用训练集冻结阈值换算。"""
    if samples.label_spec is None:
        raise ValueError("SampleSet 缺少训练集拟合的 label_spec，无法生成方向分档标签")
    if samples.max_dd is None or samples.future_vol is None:
        raise ValueError("SampleSet 缺少 max_dd / future_vol 风险标签")
    X = np.ascontiguousarray(samples.X, dtype=np.float32)
    excess = np.ascontiguousarray(samples.excess, dtype=np.float32)
    max_dd = np.ascontiguousarray(samples.max_dd, dtype=np.float32)
    future_vol = np.ascontiguousarray(samples.future_vol, dtype=np.float32)
    if X.ndim != 3:
        raise ValueError(f"X 需为 (N, L, F)，实际 {X.shape}")
    if not (np.isfinite(X).all() and np.isfinite(excess).all()):
        raise ValueError("X / excess 存在非有限值")
    if not (np.isfinite(max_dd).all() and np.isfinite(future_vol).all()):
        raise ValueError("max_dd / future_vol 存在非有限值")

    direction = np.empty_like(excess, dtype=np.int64)
    for i, horizon in enumerate(samples.horizons):
        direction[:, i] = samples.label_spec.to_bucket(excess[:, i], horizon)
    return LabeledTensors(
        X=X,
        excess=excess,
        direction=direction,
        max_dd=max_dd,
        future_vol=future_vol,
        meta=samples.meta.reset_index(drop=True).copy(),
        horizons=tuple(int(h) for h in samples.horizons),
    )


def _to_device(batch: Mapping[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def predict_tensors(
    model: KLineFMModel,
    tensors: LabeledTensors,
    *,
    device: torch.device,
    batch_size: int = 512,
    use_amp: bool = False,
) -> dict[str, np.ndarray]:
    """eval 模式批量推理，返回 numpy 预测（顺序与 tensors 一致）。"""
    model.eval()
    outputs: dict[str, list[np.ndarray]] = {
        "excess": [], "direction_logits": [], "risk_point": [], "risk_quantile": [],
    }
    dataset = _TensorDataset(tensors)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    with torch.no_grad():
        for batch in loader:
            x = batch["X"].to(device)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
            ):
                out = model(x)
            for key in outputs:
                outputs[key].append(out[key].detach().float().cpu().numpy())
    if not outputs["excess"]:
        return {key: np.empty((0,)) for key in outputs}
    return {key: np.concatenate(parts, axis=0) for key, parts in outputs.items()}


class _TensorDataset(Dataset):
    """只暴露 X 的轻量 Dataset，用于无标签推理。"""

    def __init__(self, tensors: LabeledTensors) -> None:
        self.X = tensors.X

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {"X": torch.from_numpy(self.X[index])}


class _TrainDataset(Dataset):
    """训练 Dataset：返回多任务标签张量。"""

    def __init__(self, tensors: LabeledTensors) -> None:
        self.tensors = tensors

    def __len__(self) -> int:
        return len(self.tensors)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return self.tensors[index]


def _resolve_primary_horizon(horizons: Iterable[int], horizon: int | None) -> int:
    hs = tuple(int(h) for h in horizons)
    if horizon is None:
        return 5 if 5 in hs else hs[len(hs) // 2]
    if horizon not in hs:
        raise ValueError(f"horizon={horizon} 不在 horizons={hs} 中")
    return int(horizon)


def validation_metrics_from_predictions(
    predictions: Mapping[str, np.ndarray],
    tensors: LabeledTensors,
    *,
    horizon: int | None = None,
    n_quantiles: int = 5,
) -> dict[str, Any]:
    """按评估层统一口径计算验证集指标：逐 horizon RankIC/ICIR + 主 horizon 分层指标。"""
    horizons = tensors.horizons
    primary = _resolve_primary_horizon(horizons, horizon)
    dates = tensors.meta["date"]
    symbols = tensors.meta["symbol"]
    excess_pred = np.asarray(predictions["excess"], dtype=np.float64)
    metrics: dict[str, Any] = {}

    for i, h in enumerate(horizons):
        summary = signal_metrics(
            dates,
            excess_pred[:, i],
            tensors.excess[:, i].astype(np.float64),
            symbols=symbols,
            n_quantiles=n_quantiles,
        )
        metrics[f"val_rankic_{h}d"] = float(summary["rank_ic_mean"])
        metrics[f"val_icir_{h}d"] = float(summary["icir"])
        metrics[f"val_ic_positive_ratio_{h}d"] = float(summary["ic_positive_ratio"])
        if h == primary:
            # 主 horizon 附加分层标签指标（低→高分位均值、价差、单调性）
            metrics.update(summary)
            # 方向分档准确率（供诊断，不作为早停指标）
            logits = np.asarray(predictions["direction_logits"], dtype=np.float64)[:, i, :]
            pred_bucket = logits.argmax(axis=-1)
            metrics[f"val_direction_acc_{h}d"] = float(
                np.mean(pred_bucket == tensors.direction[:, i])
            )

    metrics["val_rank_ic_mean"] = metrics[f"val_rankic_{primary}d"]
    metrics["val_icir"] = metrics[f"val_icir_{primary}d"]
    metrics["val_primary_horizon"] = int(primary)
    return metrics


def _state_to_cpu(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    return {k: v.detach().cpu().clone() for k, v in state.items()}


@dataclass
class TrainingResult:
    model: KLineFMModel
    model_cfg: ModelConfig
    train_cfg: TrainConfig
    history: list[dict[str, Any]] = field(default_factory=list)
    best_epoch: int = 0
    best_metric_name: str = "val_rankic_5d"
    best_metric_value: float = float("-inf")
    best_state: dict[str, Tensor] = field(default_factory=dict)
    stopped_early: bool = False
    epochs_run: int = 0
    best_val_predictions: dict[str, np.ndarray] | None = None
    best_val_metrics: dict[str, Any] | None = None
    amp_used: bool = False

    def restored_model(self) -> KLineFMModel:
        model = KLineFMModel(self.model_cfg)
        model.load_state_dict(self.best_state)
        return model


def _build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int):
    total_steps = max(1, int(total_steps))
    warmup = min(max(0, int(warmup_steps)), total_steps)

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if warmup >= total_steps:
            return 1.0
        progress = (step - warmup) / float(total_steps - warmup)
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class KLineFMTrainer:
    """单股 PatchTST 多任务监督微调训练器。"""

    def __init__(
        self,
        model_cfg: ModelConfig,
        train_cfg: TrainConfig,
        *,
        device: str | torch.device = "cpu",
        val_horizon: int | None = None,
        n_quantiles: int = 5,
    ) -> None:
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.device = resolve_device(device)
        self.val_horizon = val_horizon
        self.n_quantiles = int(n_quantiles)
        if train_cfg.num_threads > 0:
            torch.set_num_threads(int(train_cfg.num_threads))
        self.amp = amp_enabled(train_cfg, self.device)
        self.model = self._fresh_model()

    def _fresh_model(self) -> KLineFMModel:
        set_seed(self.train_cfg.seed)
        model = KLineFMModel(self.model_cfg).to(self.device)
        return model

    def _optimizer(self, model: KLineFMModel) -> torch.optim.Optimizer:
        cfg = self.train_cfg
        param_groups = [
            {"params": list(model.backbone_parameters()), "lr": cfg.lr_backbone, "name": "backbone"},
            {"params": list(model.head_parameters()), "lr": cfg.lr_head, "name": "heads"},
        ]
        return torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)

    def _run_epoch(
        self,
        model: KLineFMModel,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LambdaLR | None,
    ) -> dict[str, float]:
        model.train()
        totals: dict[str, float] = {}
        count = 0
        for batch in loader:
            batch = _to_device(batch, self.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp
            ):
                outputs = model(batch["X"])
                loss, parts = compute_multitask_loss(outputs, batch, self.train_cfg)
            loss.backward()
            if self.train_cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.train_cfg.grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            batch_size = int(batch["X"].shape[0])
            count += batch_size
            for key, value in parts.items():
                totals[key] = totals.get(key, 0.0) + value * batch_size
        return {key: value / max(count, 1) for key, value in totals.items()}

    @torch.no_grad()
    def _validation_loss(self, model: KLineFMModel, tensors: LabeledTensors) -> dict[str, float]:
        model.eval()
        loader = DataLoader(
            _TrainDataset(tensors), batch_size=max(self.train_cfg.batch_size, 512),
            shuffle=False, num_workers=0,
        )
        totals: dict[str, float] = {}
        count = 0
        for batch in loader:
            batch = _to_device(batch, self.device)
            with torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp
            ):
                outputs = model(batch["X"])
                _, parts = compute_multitask_loss(outputs, batch, self.train_cfg)
            batch_size = int(batch["X"].shape[0])
            count += batch_size
            for key, value in parts.items():
                totals[key] = totals.get(key, 0.0) + value * batch_size
        return {f"val_{key}" if key != "loss" else "val_loss": value / max(count, 1)
                for key, value in totals.items()}

    def fit(self, train: LabeledTensors, val: LabeledTensors) -> TrainingResult:
        cfg = self.train_cfg
        model = self.model
        if len(train) == 0 or len(val) == 0:
            raise ValueError("训练集或验证集为空")
        if train.horizons != val.horizons:
            raise ValueError("训练集与验证集 horizons 不一致")
        if len(train.horizons) != len(self.model_cfg.horizons) or tuple(
            int(h) for h in self.model_cfg.horizons
        ) != train.horizons:
            raise ValueError(
                f"模型 horizons={self.model_cfg.horizons} 与数据 horizons={train.horizons} 不一致"
            )

        generator = torch.Generator()
        generator.manual_seed(int(cfg.seed))
        train_loader = DataLoader(
            _TrainDataset(train), batch_size=cfg.batch_size, shuffle=True,
            generator=generator, num_workers=0, drop_last=False,
        )
        steps_per_epoch = len(train_loader)
        total_steps = steps_per_epoch * cfg.epochs
        optimizer = self._optimizer(model)
        scheduler = _build_scheduler(optimizer, total_steps, cfg.warmup_steps)

        result = TrainingResult(
            model=model, model_cfg=self.model_cfg, train_cfg=cfg,
            best_metric_name=cfg.early_stop_metric, amp_used=self.amp,
        )
        best_state: dict[str, Tensor] | None = None
        best_predictions: dict[str, np.ndarray] | None = None
        best_val_metrics: dict[str, Any] | None = None
        bad_epochs = 0
        head_stage_active = cfg.head_epochs > 0

        for epoch in range(1, cfg.epochs + 1):
            stage = "head_only" if epoch <= cfg.head_epochs else "full_finetune"
            if epoch == 1 and head_stage_active:
                model.freeze_backbone()
            if epoch == cfg.head_epochs + 1 and head_stage_active:
                model.unfreeze_backbone()

            train_parts = self._run_epoch(model, train_loader, optimizer, scheduler)
            val_parts = self._validation_loss(model, val)
            predictions = predict_tensors(
                model, val, device=self.device,
                batch_size=max(cfg.batch_size, 512), use_amp=self.amp,
            )
            val_metrics = validation_metrics_from_predictions(
                predictions, val, horizon=self.val_horizon, n_quantiles=self.n_quantiles,
            )
            metric_value = float(val_metrics[cfg.early_stop_metric])
            finite = math.isfinite(metric_value)

            lrs = {group.get("name", str(i)): float(group["lr"]) for i, group in enumerate(optimizer.param_groups)}
            entry: dict[str, Any] = {
                "epoch": epoch,
                "stage": stage,
                "lr_backbone": lrs.get("backbone"),
                "lr_head": lrs.get("heads"),
                **{f"train_{k}": float(v) for k, v in train_parts.items()},
                **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                   for k, v in val_metrics.items()},
                **{k: float(v) for k, v in val_parts.items()},
            }
            result.history.append(entry)
            result.epochs_run = epoch

            improved = finite and (
                best_state is None or metric_value > result.best_metric_value + cfg.min_delta
            )
            if improved:
                result.best_metric_value = metric_value
                result.best_epoch = epoch
                best_state = _state_to_cpu(model.state_dict())
                best_predictions = predictions
                best_val_metrics = val_metrics
                bad_epochs = 0
            elif epoch > cfg.head_epochs:
                bad_epochs += 1

            if epoch > cfg.head_epochs and cfg.patience > 0 and bad_epochs >= cfg.patience:
                result.stopped_early = True
                break

        if best_state is None:
            # 验证指标全程非有限时退回最后一个 epoch 的权重，避免产出空模型
            best_state = _state_to_cpu(model.state_dict())
            best_predictions = predict_tensors(
                model, val, device=self.device,
                batch_size=max(cfg.batch_size, 512), use_amp=self.amp,
            )
            best_val_metrics = validation_metrics_from_predictions(
                best_predictions, val, horizon=self.val_horizon, n_quantiles=self.n_quantiles,
            )
            result.best_epoch = result.epochs_run
            result.best_metric_value = float(best_val_metrics[cfg.early_stop_metric])

        model.load_state_dict(best_state)
        result.best_state = best_state
        result.best_val_predictions = best_predictions
        result.best_val_metrics = best_val_metrics
        return result
