"""KLineFM P1：单股 PatchTST 时序主干 + 方向/超额收益/风险三任务头。

仅用于量化研究，不构成投资建议，不做实盘下单。
"""

from .config import (
    VALID_EARLY_STOP_METRICS,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
    load_experiment_config,
)
from .model import (
    DirectionHead,
    ExcessReturnHead,
    KLineFMModel,
    PatchTSTBackbone,
    RiskHead,
    RotaryEmbedding,
)
from .losses import (
    compute_multitask_loss,
    direction_loss,
    excess_loss,
    pinball_loss,
    risk_loss,
)
from .trainer import (
    KLineFMTrainer,
    LabeledTensors,
    TrainingResult,
    predict_tensors,
    resolve_device,
    set_seed,
    tensors_from_samples,
    validation_metrics_from_predictions,
)
from .evaluation import (
    evaluate_baselines_on_split,
    evaluate_scores_on_split,
    model_score_vector,
)
from .experiment import (
    aggregate_seed_metrics,
    build_acceptance_summary,
    data_fingerprint,
    run_experiment,
    strip_runtime_fields,
)
from .report import render_model_report, write_model_report

__all__ = [
    "VALID_EARLY_STOP_METRICS",
    "ExperimentConfig",
    "ModelConfig",
    "TrainConfig",
    "load_experiment_config",
    "DirectionHead",
    "ExcessReturnHead",
    "KLineFMModel",
    "PatchTSTBackbone",
    "RiskHead",
    "RotaryEmbedding",
    "compute_multitask_loss",
    "direction_loss",
    "excess_loss",
    "pinball_loss",
    "risk_loss",
    "KLineFMTrainer",
    "LabeledTensors",
    "TrainingResult",
    "predict_tensors",
    "resolve_device",
    "set_seed",
    "tensors_from_samples",
    "validation_metrics_from_predictions",
    "evaluate_baselines_on_split",
    "evaluate_scores_on_split",
    "model_score_vector",
    "aggregate_seed_metrics",
    "build_acceptance_summary",
    "data_fingerprint",
    "run_experiment",
    "strip_runtime_fields",
    "render_model_report",
    "write_model_report",
]
