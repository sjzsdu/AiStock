"""KLineFM P1 训练实验报告：Markdown（人读）+ JSON（机读、可复现）。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ai_stocks.klinefm_eval.report import to_jsonable


def _fmt_num(value: Any, digits: int = 4) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{v:.{digits}f}" if math.isfinite(v) else "—"


def _fmt_pct(value: Any) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{v * 100:.2f}%" if math.isfinite(v) else "—"


def _fmt_ratio_pct(value: Any) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{v:.4f}" if math.isfinite(v) else "—"


def _seed_row(seed_key: str, entry: dict[str, Any]) -> str:
    m = entry["val"]
    return (
        f"| {seed_key} | {entry['best_epoch']} | {entry['epochs_run']} | "
        f"{'是' if entry['stopped_early'] else '否'} | "
        f"{_fmt_num(entry['best_metric_value'])} | "
        f"{_fmt_num(m.get('rank_ic_mean'))} | {_fmt_num(m.get('icir'))} | "
        f"{_fmt_pct(m.get('ic_positive_ratio'))} | "
        f"{_fmt_num(m.get('label_monotonicity'))} | "
        f"{_fmt_num(m.get('quantile_monotonicity'))} | "
        f"{_fmt_pct(m.get('quantile_spread'))} | "
        f"{_fmt_pct(m.get('annualized_excess_return'))} | "
        f"{_fmt_pct(m.get('max_drawdown'))} | "
        f"{_fmt_num(m.get('turnover'), 2)}x |"
    )


def render_model_report(report: dict[str, Any]) -> str:
    meta = report["meta"]
    data = meta["data"]
    model_cfg = meta["model_config"]
    train_cfg = meta["train_config"]
    data_cfg = meta["data_config"]
    horizon = meta["horizon"]
    lines: list[str] = ["# KLineFM P1 单股 PatchTST 主干与三任务头 · 训练实验报告", ""]

    lines.append("## 1. 口径与数据")
    lines.append("")
    lines.append(f"- 数据来源：{meta.get('data_source', 'unspecified')}")
    lines.append(f"- 数据指纹（sha256 前 16 位）：`{data['fingerprint_sha256_16']}`；"
                 f"行数 {data['rows']}，股票数 {data['symbols']}，"
                 f"日期 {data['date_start']} ~ {data['date_end']}")
    lines.append(f"- 切分（DataConfig）：train_end={data_cfg.get('train_end')}，"
                 f"val_end={data_cfg.get('val_end')}，test_end={data_cfg.get('test_end')}，"
                 f"embargo_days={data_cfg.get('embargo_days')}，window_len={data_cfg.get('window_len')}，"
                 f"horizons={data_cfg.get('horizons')}")
    lines.append(f"- 训练样本 {data['n_train_samples']}（{data['train_date_range'][0]} ~ "
                 f"{data['train_date_range'][1]}，{data['train_symbols']} 只股票）")
    lines.append(f"- 验证样本 {data['n_val_samples']}（{data['val_date_range'][0]} ~ "
                 f"{data['val_date_range'][1]}，{data['val_symbols']} 只股票）")
    audit = meta.get("leakage_audit") or {}
    if audit:
        lines.append("- leakage_audit：" + "，".join(f"{k}={'✓' if v else '✗'}" for k, v in audit.items()))
    lines.append(
        f"- 评估口径：主 horizon H={horizon} 日；模型打分 = 超额收益回归头 H={horizon} 输出；"
        f"分层数={meta['n_quantiles']}，单边成本={meta['cost_bps']}bps，"
        f"持有/调仓间隔={meta['holding_days']} 交易日，T+1 次日开盘成交（复用 klinefm_eval）。"
    )
    lines.append(f"- 随机种子：{meta['seeds']}；设备：{meta['device']}；"
                 f"torch={meta['torch_version']}；python={meta['python_version']}")
    lines.append("")

    lines.append("## 2. 模型与训练配置（v0）")
    lines.append("")
    lines.append(
        f"- 主干：PatchTST 风格单股时序 Transformer，window_len={model_cfg['window_len']}，"
        f"patch_len={model_cfg['patch_len']}（{model_cfg['window_len'] // model_cfg['patch_len']} 个 patch），"
        f"d_model={model_cfg['d_model']}，nhead={model_cfg['nhead']}，"
        f"temporal_layers={model_cfg['temporal_layers']}，ffn_ratio={model_cfg['ffn_ratio']}，"
        f"dropout={model_cfg['dropout']}，RoPE={model_cfg['rope']}；"
        f"参数量 {meta['n_parameters']:,}"
    )
    lines.append(
        f"- 三任务头：方向分档 H={model_cfg['horizons']} × {model_cfg['n_buckets']} 档（CrossEntropy）；"
        f"超额收益回归 H={model_cfg['horizons']}（Huber δ={train_cfg['huber_delta']}）；"
        f"风险 max_dd/future_vol（Huber + Pinball q={train_cfg['pinball_quantile']}）"
    )
    lines.append(
        f"- 联合损失权重：dir={train_cfg['loss_dir_weight']} / excess={train_cfg['loss_excess_weight']} / "
        f"risk={train_cfg['loss_risk_weight']}；先冻结主干训练头 {train_cfg['head_epochs']} epoch，"
        f"再全参微调；lr_head={train_cfg['lr_head']}，lr_backbone={train_cfg['lr_backbone']}，"
        f"AdamW weight_decay={train_cfg['weight_decay']}，warmup_steps={train_cfg['warmup_steps']}，"
        f"cosine，grad_clip={train_cfg['grad_clip']}，amp={train_cfg['amp']}，"
        f"batch_size={train_cfg['batch_size']}"
    )
    lines.append(
        f"- 早停：metric={train_cfg['early_stop_metric']}，patience={train_cfg['patience']}，"
        f"epochs={train_cfg['epochs']}；模型选择只用验证集，未使用测试集调参。"
    )
    lines.append("")

    lines.append("## 3. 验证集多随机种子结果")
    lines.append("")
    lines.append(
        "| Seed | 最佳 epoch | 实跑 epoch | 早停 | 最佳 val_rankic | RankIC | ICIR | 正IC占比 | "
        "标签分层单调性 | 组合分层单调性 | 分层价差 | 年化超额 | 最大回撤 | 年化换手 |"
    )
    lines.append("|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for seed_key, entry in report["seeds"].items():
        lines.append(_seed_row(seed_key, entry))
    agg = report["aggregate"].get("val", {})
    if agg:
        lines.append(
            f"| **均值±标准差** | — | — | — | — | "
            f"{_fmt_num(agg.get('rank_ic_mean', {}).get('mean'))}±{_fmt_num(agg.get('rank_ic_mean', {}).get('std'))} | "
            f"{_fmt_num(agg.get('icir', {}).get('mean'))}±{_fmt_num(agg.get('icir', {}).get('std'))} | "
            f"{_fmt_pct(agg.get('ic_positive_ratio', {}).get('mean'))} | "
            f"{_fmt_num(agg.get('label_monotonicity', {}).get('mean'))} | "
            f"{_fmt_num(agg.get('quantile_monotonicity', {}).get('mean'))} | "
            f"{_fmt_pct(agg.get('quantile_spread', {}).get('mean'))} | "
            f"{_fmt_pct(agg.get('annualized_excess_return', {}).get('mean'))} | "
            f"{_fmt_pct(agg.get('max_drawdown', {}).get('mean'))} | "
            f"{_fmt_num(agg.get('turnover', {}).get('mean'), 2)}x |"
        )
    lines.append("")
    lines.append("各分层组合持有期实际收益均值（低→高，扣费回测口径）：")
    lines.append("")
    for seed_key, entry in report["seeds"].items():
        q = entry["val"].get("quantile_returns") or []
        lines.append(f"- seed {seed_key}：" + " / ".join(_fmt_pct(v) for v in q))
    lines.append("")
    lines.append("各 horizon RankIC / ICIR（验证集）：")
    lines.append("")
    for seed_key, entry in report["seeds"].items():
        m = entry["val"]
        parts = []
        for h in meta["horizons"]:
            parts.append(f"H={h}: RankIC={_fmt_num(m.get(f'val_rankic_{h}d'))}，ICIR={_fmt_num(m.get(f'val_icir_{h}d'))}")
        lines.append(f"- seed {seed_key}：" + "；".join(parts) +
                     f"；方向分档 Acc(H={horizon})={_fmt_pct(m.get(f'val_direction_acc_{horizon}d'))}")
    lines.append("")

    if "test" in report["aggregate"]:
        lines.append("### 3.1 测试集最终评估（配置冻结后仅评估一次）")
        lines.append("")
        lines.append("| Seed | RankIC | ICIR | 正IC占比 | 组合分层单调性 | 分层价差 | 年化超额 | 最大回撤 | 年化换手 |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for seed_key, m in report.get("test", {}).items():
            lines.append(
                f"| {seed_key} | {_fmt_num(m.get('rank_ic_mean'))} | {_fmt_num(m.get('icir'))} | "
                f"{_fmt_pct(m.get('ic_positive_ratio'))} | "
                f"{_fmt_num(m.get('quantile_monotonicity'))} | {_fmt_pct(m.get('quantile_spread'))} | "
                f"{_fmt_pct(m.get('annualized_excess_return'))} | {_fmt_pct(m.get('max_drawdown'))} | "
                f"{_fmt_num(m.get('turnover'), 2)}x |"
            )
        lines.append("")

    lines.append("## 4. 与朴素基线对比（同一验证样本、同一口径）")
    lines.append("")
    lines.append(
        "| 策略 | RankIC | ICIR | 正IC占比 | 组合分层单调性 | 分层价差 | 年化超额 | 最大回撤 | 年化换手 | 多空年化 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in report.get("baselines_val", {}).items():
        lines.append(
            f"| {name} | {_fmt_num(m.get('rank_ic_mean'))} | {_fmt_num(m.get('icir'))} | "
            f"{_fmt_pct(m.get('ic_positive_ratio'))} | "
            f"{_fmt_num(m.get('quantile_monotonicity'))} | {_fmt_pct(m.get('quantile_spread'))} | "
            f"{_fmt_pct(m.get('annualized_excess_return'))} | {_fmt_pct(m.get('max_drawdown'))} | "
            f"{_fmt_num(m.get('turnover'), 2)}x | {_fmt_pct(m.get('long_short_annualized_return'))} |"
        )
    if agg:
        lines.append(
            f"| **klinefm_patchtst（{len(report['seeds'])} seeds 均值）** | "
            f"{_fmt_num(agg.get('rank_ic_mean', {}).get('mean'))} | "
            f"{_fmt_num(agg.get('icir', {}).get('mean'))} | "
            f"{_fmt_pct(agg.get('ic_positive_ratio', {}).get('mean'))} | "
            f"{_fmt_num(agg.get('quantile_monotonicity', {}).get('mean'))} | "
            f"{_fmt_pct(agg.get('quantile_spread', {}).get('mean'))} | "
            f"{_fmt_pct(agg.get('annualized_excess_return', {}).get('mean'))} | "
            f"{_fmt_pct(agg.get('max_drawdown', {}).get('mean'))} | "
            f"{_fmt_num(agg.get('turnover', {}).get('mean'), 2)}x | "
            f"{_fmt_pct(agg.get('long_short_annualized_return', {}).get('mean'))} |"
        )
    lines.append("")

    acc = report.get("acceptance", {})
    if acc:
        lines.append("## 5. 验收对照（自动汇总，仅陈述数值事实）")
        lines.append("")
        br = acc.get("best_baseline_rankic") or {}
        bi = acc.get("best_baseline_icir") or {}
        lines.append(
            f"- 5 日 RankIC：模型种子均值 {_fmt_num(acc.get('model_rankic_mean_across_seeds'))} vs "
            f"最强信号基线 {br.get('name')} {_fmt_num(br.get('value'))}；"
            f"各 seed 均高于最强基线：{acc.get('rankic_all_seeds_above_best_baseline')}"
        )
        lines.append(
            f"- 5 日 ICIR：模型种子均值 {_fmt_num(acc.get('model_icir_mean_across_seeds'))} vs "
            f"最强信号基线 {bi.get('name')} {_fmt_num(bi.get('value'))}；"
            f"各 seed 均高于最强基线：{acc.get('icir_all_seeds_above_best_baseline')}"
        )
        lines.append(
            f"- 分层组合收益单调（quantile_monotonicity>0 且 quantile_spread>0）各 seed："
            f"{acc.get('quantile_monotonic_per_seed')}；全部通过：{acc.get('quantile_monotonic_all_seeds')}"
        )
        lines.append("")

    lines.append("## 6. 训练曲线（每个 seed）")
    lines.append("")
    for seed_key, entry in report["seeds"].items():
        lines.append(f"### seed {seed_key}")
        lines.append("")
        lines.append("| epoch | 阶段 | train_loss | val_loss | val_rankic_5d | val_icir_5d | lr_backbone | lr_head |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
        for row in entry.get("history", []):
            lines.append(
                f"| {row.get('epoch')} | {row.get('stage')} | {_fmt_num(row.get('train_loss'))} | "
                f"{_fmt_num(row.get('val_loss'))} | {_fmt_num(row.get('val_rankic_5d'))} | "
                f"{_fmt_num(row.get('val_icir_5d'))} | {row.get('lr_backbone', 0.0):.2e} | "
                f"{row.get('lr_head', 0.0):.2e} |"
            )
        lines.append("")

    lines.append("## 7. 指标定义与备注")
    lines.append("")
    for key, desc in meta.get("definitions", {}).items():
        lines.append(f"- `{key}`：{desc}")
    for note in meta.get("notes", []):
        lines.append(f"- {note}")
    lines.append("- 仅用于量化研究，不构成投资建议，不做实盘下单。")
    lines.append("")
    return "\n".join(lines)


def write_model_report(report: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    payload = to_jsonable(report)
    json_path = out_path / "report.json"
    md_path = out_path / "report.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_model_report(payload), encoding="utf-8")
    return md_path, json_path
