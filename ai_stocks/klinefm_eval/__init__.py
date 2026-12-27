"""KLineFM 评估与回测层：消费 ai_stocks.klinefm.data 的样本/标签，提供统一指标、朴素基线、walk-forward 与报告。

仅用于量化研究，不构成投资建议，不做实盘下单。
"""

from .samples import (
    LeakageAuditError,
    SampleSet,
    generate_samples,
    load_klinefm_data_module,
    run_leakage_audit,
)
from .baselines import BASELINE_NAMES, SIGNAL_BASELINE_NAMES, BaselineSignalStrategy
from .backtest import BacktestConfig, BacktestResult, run_backtest, buy_and_hold_backtest
from .metrics import daily_rank_ic, rank_ic_summary, quantile_label_metrics, signal_metrics
from .walk_forward import (
    FoldData,
    WalkForwardFold,
    evaluate_baselines,
    evaluate_strategies,
    plan_walk_forward_folds,
)
from .report import render_markdown, to_jsonable, write_report

__all__ = [
    "LeakageAuditError",
    "SampleSet",
    "generate_samples",
    "load_klinefm_data_module",
    "run_leakage_audit",
    "BASELINE_NAMES",
    "SIGNAL_BASELINE_NAMES",
    "BaselineSignalStrategy",
    "BacktestConfig",
    "BacktestResult",
    "run_backtest",
    "buy_and_hold_backtest",
    "daily_rank_ic",
    "rank_ic_summary",
    "quantile_label_metrics",
    "signal_metrics",
    "WalkForwardFold",
    "FoldData",
    "plan_walk_forward_folds",
    "evaluate_strategies",
    "evaluate_baselines",
    "render_markdown",
    "to_jsonable",
    "write_report",
]
