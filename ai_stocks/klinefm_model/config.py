"""KLineFM P1 单股时序主干与三任务头的配置（对应 klinefm_architecture.md v0）。

P1 范围内只启用单股时序 Transformer；横截面注意力、自监督预训练与视觉分支
属于 P2/P3，不在本模块配置中开启。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class ModelConfig:
    """PatchTST 风格时序 Transformer + 三任务头。"""

    window_len: int = 120          # 输入 K 线根数 L
    patch_len: int = 10            # 每个 patch 覆盖的交易日数 P
    in_features: int = 10          # 每根 K 线特征维度（data.BAR_FEATURES）
    d_model: int = 192
    nhead: int = 6
    temporal_layers: int = 6
    ffn_ratio: int = 4
    dropout: float = 0.1
    rope: bool = True
    horizons: tuple[int, ...] = (1, 5, 20)
    n_buckets: int = 3
    pooling: str = "mean"          # patch token 池化方式：mean | last_mean
    use_vision_branch: bool = False  # P1 不启用

    def __post_init__(self) -> None:
        if self.window_len <= 0 or self.patch_len <= 0:
            raise ValueError("window_len 与 patch_len 必须为正整数")
        if self.window_len % self.patch_len != 0:
            raise ValueError(
                f"window_len={self.window_len} 必须能被 patch_len={self.patch_len} 整除"
            )
        if self.in_features <= 0:
            raise ValueError("in_features 必须为正整数")
        if self.d_model <= 0 or self.nhead <= 0 or self.d_model % self.nhead != 0:
            raise ValueError("d_model 必须为正且能被 nhead 整除")
        if self.temporal_layers < 1:
            raise ValueError("temporal_layers 至少为 1")
        if self.ffn_ratio < 1:
            raise ValueError("ffn_ratio 至少为 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout 必须在 [0, 1) 内")
        if not self.horizons or any(int(h) <= 0 for h in self.horizons):
            raise ValueError("horizons 必须为非空正整数序列")
        if len(set(int(h) for h in self.horizons)) != len(self.horizons):
            raise ValueError("horizons 不能重复")
        if self.n_buckets < 2:
            raise ValueError("n_buckets 至少为 2")
        if self.rope and (self.d_model // self.nhead) % 2 != 0:
            raise ValueError("启用 RoPE 时 head_dim = d_model // nhead 必须为偶数")
        if self.pooling not in ("mean", "last_mean"):
            raise ValueError("pooling 仅支持 mean 或 last_mean")
        if self.use_vision_branch:
            raise ValueError("P1 不启用视觉分支（use_vision_branch 必须为 False）")

    @property
    def num_patches(self) -> int:
        return self.window_len // self.patch_len

    @property
    def head_dim(self) -> int:
        return self.d_model // self.nhead


VALID_EARLY_STOP_METRICS = frozenset({
    "val_rankic_1d", "val_rankic_5d", "val_rankic_20d",
    "val_icir_1d", "val_icir_5d", "val_icir_20d",
    "val_rank_ic_mean", "val_icir",
})


@dataclass(frozen=True)
class TrainConfig:
    """监督微调训练配置（优化器/调度/早停参数取自 architecture v0）。"""

    seed: int = 42
    epochs: int = 15
    head_epochs: int = 2           # 冻结主干只训练任务头的 epoch 数
    batch_size: int = 256
    lr_head: float = 1.0e-3
    lr_backbone: float = 3.0e-5
    weight_decay: float = 0.05
    warmup_steps: int = 1000
    grad_clip: float = 1.0
    amp: str = "auto"              # auto: CUDA 支持 bf16 时启用，CPU 默认关闭
    early_stop_metric: str = "val_rankic_5d"
    patience: int = 4
    min_delta: float = 0.0
    loss_dir_weight: float = 0.4
    loss_excess_weight: float = 0.4
    loss_risk_weight: float = 0.2
    huber_delta: float = 1.0
    pinball_quantile: float = 0.9
    num_threads: int = 0           # 0 表示使用 torch 默认线程数

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs 至少为 1")
        if not 0 <= self.head_epochs <= self.epochs:
            raise ValueError("head_epochs 必须在 [0, epochs] 内")
        if self.batch_size < 1:
            raise ValueError("batch_size 必须为正整数")
        if self.lr_head <= 0 or self.lr_backbone <= 0:
            raise ValueError("学习率必须为正")
        if self.weight_decay < 0:
            raise ValueError("weight_decay 不能为负")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps 不能为负")
        if self.grad_clip < 0:
            raise ValueError("grad_clip 不能为负")
        if self.amp not in ("auto", "off", "bf16"):
            raise ValueError("amp 仅支持 auto / off / bf16")
        if self.early_stop_metric not in VALID_EARLY_STOP_METRICS:
            raise ValueError(
                f"early_stop_metric={self.early_stop_metric} 不支持；可选 {sorted(VALID_EARLY_STOP_METRICS)}"
            )
        if self.patience < 0:
            raise ValueError("patience 不能为负")
        if self.min_delta < 0:
            raise ValueError("min_delta 不能为负")
        weights = (self.loss_dir_weight, self.loss_excess_weight, self.loss_risk_weight)
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError("损失权重必须非负且不能全为 0")
        if self.huber_delta <= 0:
            raise ValueError("huber_delta 必须为正")
        if not 0.0 < self.pinball_quantile < 1.0:
            raise ValueError("pinball_quantile 必须在 (0, 1) 内")
        if self.num_threads < 0:
            raise ValueError("num_threads 不能为负")


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self) -> None:
        metric = self.train.early_stop_metric
        if metric in ("val_rank_ic_mean", "val_icir"):
            return
        horizon = int(metric.rsplit("_", 1)[-1].removesuffix("d"))
        if horizon not in self.model.horizons:
            raise ValueError(
                f"early_stop_metric={metric} 对应 horizon={horizon}，"
                f"不在 model.horizons={self.model.horizons} 内"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": {k: _jsonable(v) for k, v in asdict(self.model).items()},
            "train": {k: _jsonable(v) for k, v in asdict(self.train).items()},
        }


def _jsonable(value: Any) -> Any:
    if isinstance(value, tuple):
        return list(value)
    return value


def _coerce_model_config(raw: Mapping[str, Any], base: ModelConfig) -> ModelConfig:
    data = dict(raw)
    unknown = set(data) - {f.name for f in fields(ModelConfig)}
    if unknown:
        raise ValueError(f"未知 model 配置项：{sorted(unknown)}")
    if "horizons" in data:
        data["horizons"] = tuple(int(h) for h in data["horizons"])
    return replace(base, **data)


def _coerce_train_config(raw: Mapping[str, Any], base: TrainConfig) -> TrainConfig:
    data = dict(raw)
    unknown = set(data) - {f.name for f in fields(TrainConfig)}
    if unknown:
        raise ValueError(f"未知 train 配置项：{sorted(unknown)}")
    return replace(base, **data)


def load_experiment_config(
    path: str | Path | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> ExperimentConfig:
    """从 YAML/JSON 文件加载配置；未提供的字段沿用 v0 默认值。

    YAML 解析依赖可选的 PyYAML；仓库测试与默认训练不依赖它。
    """
    base = ExperimentConfig()
    model_raw: dict[str, Any] = {}
    train_raw: dict[str, Any] = {}
    if path is not None:
        cfg_path = Path(path)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"配置文件不存在：{cfg_path}")
        text = cfg_path.read_text(encoding="utf-8")
        payload = _parse_config_text(text, cfg_path.suffix.lower())
        if not isinstance(payload, Mapping):
            raise ValueError("配置文件顶层必须为映射（model / train）")
        model_raw = dict(payload.get("model") or {})
        train_raw = dict(payload.get("train") or {})
        allowed_sections = {"model", "train", "data", "evaluation", "pretrain", "finetune", "seed"}
        unknown_sections = set(payload) - allowed_sections
        if unknown_sections:
            raise ValueError(f"配置文件包含未知顶层段：{sorted(unknown_sections)}")
        # 兼容 architecture 文档中 finetune 段的字段命名（epochs/head_epochs/lr_* 等）
        finetune = payload.get("finetune") or {}
        if isinstance(finetune, Mapping):
            for key in ("epochs", "head_epochs", "lr_head", "lr_backbone", "early_stop_metric", "patience"):
                if key in finetune and key not in train_raw:
                    train_raw[key] = finetune[key]
        pretrain = payload.get("pretrain") or {}
        if isinstance(pretrain, Mapping):
            for key in ("weight_decay", "warmup_steps", "grad_clip", "amp"):
                if key in pretrain and key not in train_raw:
                    train_raw[key] = pretrain[key]
        if "seed" in payload and "seed" not in train_raw:
            train_raw["seed"] = payload["seed"]
    if overrides:
        for section in ("model", "train"):
            if section in overrides and overrides[section]:
                target = model_raw if section == "model" else train_raw
                target.update(overrides[section])
        for key in ("seed",):
            if key in overrides and overrides[key] is not None:
                train_raw[key] = overrides[key]
    model = _coerce_model_config(model_raw, base.model)
    train = _coerce_train_config(train_raw, base.train)
    return ExperimentConfig(model=model, train=train)


def _parse_config_text(text: str, suffix: str) -> Any:
    if suffix == ".json":
        return json.loads(text)
    try:
        import yaml  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:  # pragma: no cover - 取决于环境
        raise ModuleNotFoundError(
            "读取 YAML 配置需要安装 PyYAML；可改用 JSON 配置或直接使用代码默认值"
        ) from exc
    return yaml.safe_load(text)


def json_default(value: Any) -> Any:
    """asdict 中 tuple -> list 的 JSON 序列化辅助。"""
    if isinstance(value, tuple):
        return list(value)
    if is_dataclass(value):
        return asdict(value)
    return str(value)
