"""统一报告模板：Markdown（人读）+ JSON（机读、可复现）。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def to_jsonable(value: Any) -> Any:
    """递归转换为 JSON 可序列化对象；非有限浮点数转为 None。"""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [to_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y-%m-%d")
    if value is None or isinstance(value, (int, str)):
        return value
    return str(value)


def _num(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _fmt_pct(value: Any) -> str:
    v = _num(value)
    return "—" if v is None else f"{v * 100:.2f}%"


def _fmt_ratio(value: Any, digits: int = 4) -> str:
    v = _num(value)
    return "—" if v is None else f"{v:.{digits}f}"


def _fmt_int(value: Any) -> str:
    v = _num(value)
    return "—" if v is None else f"{int(round(v))}"


def render_markdown(report: dict[str, Any]) -> str:
    """按固定章节渲染评估报告，避免每次手写口径。"""
    meta = report.get("meta", {})
    strategies: dict[str, Any] = report.get("strategies", {})
    wf = meta.get("walk_forward", {})
    bt = meta.get("backtest", {})
    lines: list[str] = ["# KLineFM 评估报告", ""]
    lines.append("## 1. 口径")
    lines.append("")
    lines.append(f"- 评估区间：{meta.get('eval_start', '—')} ~ {meta.get('eval_end', '—')}")
    lines.append(f"- 主评估周期：H={meta.get('primary_horizon', '—')} 日；全部 horizons={meta.get('horizons', [])}")
    lines.append(
        f"- Walk-forward：每 {wf.get('retrain_every_months', '—')} 个月滚动重训，"
        f"embargo={wf.get('embargo_days', '—')} 天，有效折数={wf.get('n_folds', '—')}"
    )
    lines.append(
        f"- 成交与成本：{bt.get('execution', 'T+1 next_open')}，成本={bt.get('cost_bps', '—')} bps，"
        f"持有/调仓间隔={bt.get('holding_days', '—')} 交易日，分位层数={bt.get('n_quantiles', '—')}"
    )
    lines.append(f"- 换手率定义：`{bt.get('turnover_definition', 'sum(|w_new - w_old|)')}`；多空：{bt.get('long_short', '—')}")
    untradable = bt.get("untradable_handling")
    if untradable:
        lines.append(f"- 停牌/退市/涨跌停处置：{untradable}")
    lines.append(f"- 随机种子：{meta.get('seed', '—')}（固定种子下结果可复现）")
    audit = meta.get("leakage_audit") or {}
    if audit:
        lines.append("- leakage_audit：" + "，".join(f"{k}={'✓' if v else '✗'}" for k, v in audit.items()))
    lines.append("")

    lines.append("## 2. Walk-forward 分折")
    lines.append("")
    lines.append("| Fold | 评估开始 | 评估结束 | 训练截止（cfg.train_end，embargo 前） | 训练样本 | 评估样本 | 评估样本日期 |")
    lines.append("|---:|---|---|---|---:|---:|---|")
    for fold in wf.get("folds", []):
        lines.append(
            f"| {fold.get('fold')} | {fold.get('eval_start')} | {fold.get('eval_end')} | "
            f"{fold.get('train_cutoff_before_embargo')} | {fold.get('n_train')} | "
            f"{fold.get('n_eval')} | {fold.get('eval_sample_date_min')} ~ {fold.get('eval_sample_date_max')} |"
        )
    skipped = wf.get("skipped_folds") or []
    if skipped:
        lines.append("")
        lines.append("跳过折：" + "；".join(f"fold {s.get('fold')}: {s.get('reason')}" for s in skipped))
    lines.append("")

    lines.append("## 3. 基线结果（统一口径）")
    lines.append("")
    lines.append(
        "| 策略 | RankIC | ICIR | 正IC占比 | 分层单调性 | 分层收益价差 | "
        "年化收益 | 年化超额 | 最大回撤 | 年化换手率 | 多空年化 | 多空最大回撤 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, metrics in strategies.items():
        lines.append(
            f"| {name} | {_fmt_ratio(metrics.get('rank_ic_mean'))} | "
            f"{_fmt_ratio(metrics.get('icir'))} | {_fmt_pct(metrics.get('ic_positive_ratio'))} | "
            f"{_fmt_ratio(metrics.get('quantile_monotonicity'))} | "
            f"{_fmt_pct(metrics.get('quantile_spread'))} | "
            f"{_fmt_pct(metrics.get('annualized_return'))} | "
            f"{_fmt_pct(metrics.get('annualized_excess_return'))} | "
            f"{_fmt_pct(metrics.get('max_drawdown'))} | "
            f"{_fmt_ratio(metrics.get('turnover'), 2)}x | "
            f"{_fmt_pct(metrics.get('long_short_annualized_return'))} | "
            f"{_fmt_pct(metrics.get('long_short_max_drawdown'))} |"
        )
    bench = report.get("benchmark", {})
    lines.append("")
    lines.append(
        f"基准指数买入持有：年化收益 {_fmt_pct(bench.get('annualized_return'))}，"
        f"最大回撤 {_fmt_pct(bench.get('max_drawdown'))}。"
    )
    lines.append("")

    lines.append("## 4. 分层收益与标签分层")
    lines.append("")
    for name, metrics in strategies.items():
        q_returns = metrics.get("quantile_returns") or []
        label_means = metrics.get("label_quantile_means") or []
        lines.append(f"### {name}")
        lines.append("")
        if not q_returns and not label_means:
            lines.append("组合基线，无横截面预测分（RankIC / 分层单调性不适用）。")
            lines.append("")
            continue
        if q_returns:
            lines.append("| 层（低→高） | " + " | ".join(f"Q{i + 1}" for i in range(len(q_returns))) + " |")
            lines.append("|---|" + "---:|" * len(q_returns))
            lines.append("| 实际收益均值 | " + " | ".join(_fmt_pct(v) for v in q_returns) + " |")
        if label_means:
            lines.append("")
            lines.append("| 层（低→高） | " + " | ".join(f"Q{i + 1}" for i in range(len(label_means))) + " |")
            lines.append("|---|" + "---:|" * len(label_means))
            lines.append("| 标签均值 | " + " | ".join(_fmt_ratio(v) for v in label_means) + " |")
        lines.append("")
        lines.append(
            f"实际收益分层价差 {_fmt_pct(metrics.get('quantile_spread'))}，"
            f"单调性 {_fmt_ratio(metrics.get('quantile_monotonicity'))}；"
            f"标签分层单调性 {_fmt_ratio(metrics.get('label_monotonicity'))}。"
        )
        lines.append("")

    lines.append("## 5. 指标定义")
    lines.append("")
    definitions = meta.get("definitions", {})
    for key, desc in definitions.items():
        lines.append(f"- `{key}`：{desc}")
    lines.append("")
    lines.append("> 仅用于量化研究，不构成投资建议，不做实盘下单。测试集不参与任何调参。")
    lines.append("")
    return "\n".join(lines)


def write_report(report: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    """写出 report.md 与 report.json，返回两个文件路径。"""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    md_path = out_path / "report.md"
    json_path = out_path / "report.json"
    md_path.write_text(render_markdown(report), encoding="utf-8")
    payload = to_jsonable(report)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return md_path, json_path
