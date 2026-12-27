"""KLineFM P1：PatchTST 风格单股时序 Transformer 主干与三任务头。

输入 ``x`` 形状 ``(B, L, F)``（窗口内相对特征，无全局标准化），输出：
- ``representation``: ``(B, d_model)`` 个股表征 ``h(i,t)``
- ``direction_logits``: ``(B, H, n_buckets)`` 方向分档 logits
- ``excess``: ``(B, H)`` 波动率归一化超额收益回归
- ``risk_point`` / ``risk_quantile``: ``(B, 2H)`` 风险点预测与 0.9 分位预测
  （通道顺序 ``[max_dd_h1..hH, future_vol_h1..hH]``）

主干：patch 线性投影（P×F -> d_model）+ 可学习位置编码 + Pre-LN 时序
Transformer（RoPE / GELU / dropout），最后对 patch token 做池化并 LayerNorm。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor

from .config import ModelConfig


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """按 patch 位置生成 RoPE cos/sin，非持久 buffer（不进入 checkpoint 语义）。"""

    def __init__(self, seq_len: int, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE 需要偶数 head_dim")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", positions, inv_freq)  # (T, head_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)               # (T, head_dim)
        self.register_buffer("cos", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", emb.sin()[None, None, :, :], persistent=False)

    def apply(self, q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
        t = q.shape[-2]
        cos, sin = self.cos[:, :, :t, :], self.sin[:, :, :t, :]
        return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class MultiHeadSelfAttention(nn.Module):
    """显式实现的多头自注意力：支持 RoPE，无 causal mask（P1 看完整输入窗口）。"""

    def __init__(self, d_model: int, nhead: int, dropout: float, rope: bool) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model 必须能被 nhead 整除")
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)
        self.rope = rope

    def forward(self, x: Tensor, rotary: RotaryEmbedding | None = None) -> Tensor:
        batch, length, dim = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.nhead, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, T, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.rope and rotary is not None:
            q, k = rotary.apply(q, k)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)
        out = attn @ v  # (B, H, T, head_dim)
        out = out.transpose(1, 2).contiguous().reshape(batch, length, dim)
        return self.out_dropout(self.proj(out))


class TemporalEncoderLayer(nn.Module):
    """Pre-LN Transformer Encoder 层。"""

    def __init__(self, d_model: int, nhead: int, ffn_dim: int, dropout: float, rope: bool) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, nhead, dropout, rope)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, rotary: RotaryEmbedding | None = None) -> Tensor:
        x = x + self.attn(self.norm1(x), rotary)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class PatchTSTBackbone(nn.Module):
    """Patch 切分 + 位置编码 + 时序 Transformer，输出池化后的个股表征。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_patches = cfg.num_patches
        patch_dim = cfg.patch_len * cfg.in_features
        self.patch_proj = nn.Linear(patch_dim, cfg.d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, cfg.d_model))
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)
        self.embed_dropout = nn.Dropout(cfg.dropout)
        self.rotary = (
            RotaryEmbedding(self.num_patches, cfg.head_dim, base=10000.0) if cfg.rope else None
        )
        self.layers = nn.ModuleList(
            [
                TemporalEncoderLayer(
                    cfg.d_model, cfg.nhead, cfg.d_model * cfg.ffn_ratio, cfg.dropout, cfg.rope
                )
                for _ in range(cfg.temporal_layers)
            ]
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.cfg.in_features or x.shape[1] != self.cfg.window_len:
            raise ValueError(
                "输入需为 (B, window_len, in_features)="
                f"(B, {self.cfg.window_len}, {self.cfg.in_features})，实际 {tuple(x.shape)}"
            )
        batch = x.shape[0]
        patches = x.reshape(batch, self.num_patches, self.cfg.patch_len * self.cfg.in_features)
        hidden = self.patch_proj(patches) + self.pos_embed
        hidden = self.embed_dropout(hidden)
        for layer in self.layers:
            hidden = layer(hidden, self.rotary)
        hidden = self.norm(hidden)
        if self.cfg.pooling == "last_mean":
            pooled = 0.5 * (hidden[:, -1, :] + hidden.mean(dim=1))
        else:
            pooled = hidden.mean(dim=1)
        return pooled


class DirectionHead(nn.Module):
    """方向分档头：每个 horizon 输出 n_buckets 个 logits。"""

    def __init__(self, d_model: int, n_horizons: int, n_buckets: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_horizons = n_horizons
        self.n_buckets = n_buckets
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, n_horizons * n_buckets)

    def forward(self, h: Tensor) -> Tensor:
        return self.proj(self.dropout(h)).view(h.shape[0], self.n_horizons, self.n_buckets)


class ExcessReturnHead(nn.Module):
    """超额收益回归头：每个 horizon 输出 1 个波动率归一化超额收益预测。"""

    def __init__(self, d_model: int, n_horizons: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, n_horizons)

    def forward(self, h: Tensor) -> Tensor:
        return self.proj(self.dropout(h))


class RiskHead(nn.Module):
    """风险头：max_dd / future_vol 的 Huber 点预测 + 0.9 分位（Pinball）预测。"""

    def __init__(self, d_model: int, n_horizons: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_horizons = n_horizons
        self.dropout = nn.Dropout(dropout)
        self.point_proj = nn.Linear(d_model, 2 * n_horizons)
        self.quantile_proj = nn.Linear(d_model, 2 * n_horizons)

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor]:
        x = self.dropout(h)
        return self.point_proj(x), self.quantile_proj(x)


class KLineFMModel(nn.Module):
    """单股时序主干 + 三任务头（方向分档 / 超额收益 / 风险）。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = PatchTSTBackbone(cfg)
        n_horizons = len(cfg.horizons)
        self.direction_head = DirectionHead(cfg.d_model, n_horizons, cfg.n_buckets, cfg.dropout)
        self.excess_head = ExcessReturnHead(cfg.d_model, n_horizons, cfg.dropout)
        self.risk_head = RiskHead(cfg.d_model, n_horizons, cfg.dropout)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        h = self.backbone(x)
        risk_point, risk_quantile = self.risk_head(h)
        return {
            "representation": h,
            "direction_logits": self.direction_head(h),
            "excess": self.excess_head(h),
            "risk_point": risk_point,
            "risk_quantile": risk_quantile,
        }

    def backbone_parameters(self):
        return self.backbone.parameters()

    def head_parameters(self):
        for module in (self.direction_head, self.excess_head, self.risk_head):
            yield from module.parameters()

    def count_parameters(self, trainable_only: bool = False) -> int:
        params = self.parameters()
        return sum(p.numel() for p in params if (p.requires_grad or not trainable_only))

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True
