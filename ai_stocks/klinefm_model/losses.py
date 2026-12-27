"""多任务损失：方向分档 CE + 超额收益 Huber + 风险 Huber/Pinball。

联合损失：L_ft = w_dir * L_dir + w_excess * L_excess + w_risk * L_risk，
默认 0.4 / 0.4 / 0.2（klinefm_architecture.md §4）。
"""

from __future__ import annotations

from typing import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import TrainConfig


def direction_loss(logits: Tensor, buckets: Tensor) -> Tensor:
    """方向分档交叉熵；logits (B, H, C)，buckets (B, H) int64。"""
    if logits.ndim != 3:
        raise ValueError(f"direction logits 需为 (B, H, C)，实际 {tuple(logits.shape)}")
    if buckets.shape != logits.shape[:2]:
        raise ValueError(
            f"direction 标签形状 {tuple(buckets.shape)} 与 logits {tuple(logits.shape)} 不匹配"
        )
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        buckets.reshape(-1).long(),
    )


def excess_loss(pred: Tensor, target: Tensor, delta: float = 1.0) -> Tensor:
    """超额收益 Huber 回归（delta=1.0）。"""
    return F.huber_loss(pred.float(), target.float(), delta=delta, reduction="mean")


def pinball_loss(pred: Tensor, target: Tensor, quantile: float = 0.9) -> Tensor:
    """分位数 Pinball 损失（默认 0.9 上分位）。"""
    residual = target.float() - pred.float()
    return torch.maximum(quantile * residual, (quantile - 1.0) * residual).mean()


def risk_loss(
    point: Tensor,
    quantile_pred: Tensor,
    target: Tensor,
    *,
    delta: float = 1.0,
    quantile: float = 0.9,
) -> tuple[Tensor, Tensor, Tensor]:
    """风险头损失：Huber 点预测 + Pinball 0.9 分位预测。

    target 通道顺序与 RiskHead 对齐：``[max_dd_h1..hH, future_vol_h1..hH]``。
    返回 (总风险损失, Huber 部分, Pinball 部分)。
    """
    huber = F.huber_loss(point.float(), target.float(), delta=delta, reduction="mean")
    pinball = pinball_loss(quantile_pred, target, quantile)
    return huber + pinball, huber, pinball


def compute_multitask_loss(
    outputs: Mapping[str, Tensor],
    batch: Mapping[str, Tensor],
    cfg: TrainConfig,
) -> tuple[Tensor, dict[str, float]]:
    """计算联合损失并返回可记录的标量分量（detach 后的 float）。"""
    l_dir = direction_loss(outputs["direction_logits"], batch["direction"])
    l_excess = excess_loss(outputs["excess"], batch["excess"], delta=cfg.huber_delta)
    target_risk = torch.cat([batch["max_dd"], batch["future_vol"]], dim=1)
    l_risk, l_huber, l_pinball = risk_loss(
        outputs["risk_point"],
        outputs["risk_quantile"],
        target_risk,
        delta=cfg.huber_delta,
        quantile=cfg.pinball_quantile,
    )
    total = (
        cfg.loss_dir_weight * l_dir
        + cfg.loss_excess_weight * l_excess
        + cfg.loss_risk_weight * l_risk
    )
    parts = {
        "loss": float(total.detach().cpu()),
        "loss_dir": float(l_dir.detach().cpu()),
        "loss_excess": float(l_excess.detach().cpu()),
        "loss_risk": float(l_risk.detach().cpu()),
        "loss_risk_huber": float(l_huber.detach().cpu()),
        "loss_risk_pinball": float(l_pinball.detach().cpu()),
    }
    return total, parts
