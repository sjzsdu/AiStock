"""python -m ai_stocks.klinefm_eval 命令行入口。

示例：
    python -m ai_stocks.klinefm_eval --synthetic --out-dir reports/klinefm_eval
    python -m ai_stocks.klinefm_eval --data-module ./klinefm_data.py --bars ./bars.csv
"""

from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass
from pathlib import Path

import pandas as pd

from .baselines import BASELINE_NAMES
from .report import write_report
from .samples import load_klinefm_data_module
from .synthetic import make_synthetic_bars
from .walk_forward import evaluate_baselines


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m ai_stocks.klinefm_eval",
        description="KLineFM 评估框架与朴素基线（消费 klinefm_data.py 的样本与标签）",
    )
    parser.add_argument("--data-module", default=None, help="klinefm_data.py 路径（默认自动查找）")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bars", default=None, help="日线 CSV/Parquet（klinefm_data BARS_SCHEMA）")
    source.add_argument("--synthetic", action="store_true", help="使用确定性合成日线离线运行")
    parser.add_argument("--synthetic-symbols", type=int, default=8, help="合成股票数（默认 8）")
    parser.add_argument("--synthetic-days", type=int, default=700, help="合成交易日数（默认 700）")
    parser.add_argument("--synthetic-seed", type=int, default=42, help="合成数据种子（默认 42）")
    parser.add_argument("--save-bars", type=Path, default=None, help="将使用的日线保存为 CSV")

    parser.add_argument("--out-dir", type=Path, default=Path("reports/klinefm_eval"),
                        help="报告输出目录（默认 reports/klinefm_eval）")
    parser.add_argument("--strategies", default="all",
                        help="逗号分隔的基线名，默认 all（buy_and_hold,momentum_20d,reversal_5d,moving_average_cross）")
    parser.add_argument("--eval-start", default=None, help="OOS 评估开始日期（默认 cfg.val_end）")
    parser.add_argument("--eval-end", default=None, help="OOS 评估结束日期（默认 cfg.test_end）")
    parser.add_argument("--retrain-every-months", type=int, default=6, help="滚动重训间隔月数（默认 6）")
    parser.add_argument("--cost-bps", type=float, default=10.0, help="单边交易成本 bps（默认 10）")
    parser.add_argument("--holding-days", type=int, default=None, help="调仓/持有交易日数（默认=主 horizon）")
    parser.add_argument("--horizon", type=int, default=None, help="主评估 horizon（默认 5 若存在）")
    parser.add_argument("--n-quantiles", type=int, default=5, help="分层数（默认 5）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    parser.add_argument("--skip-audit", action="store_true", help="跳过 leakage_audit（仅调试用）")

    parser.add_argument("--window-len", type=int, default=None, help="窗口长度 L（默认用 DataConfig）")
    parser.add_argument("--horizons", default=None, help="逗号分隔 horizons，如 1,5,20")
    parser.add_argument("--embargo-days", type=int, default=None, help="embargo 天数")
    parser.add_argument("--n-buckets", type=int, default=None, help="方向标签分档数")
    return parser.parse_args(argv)


def _load_bars(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"bars 文件不存在：{path}")
    if path.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    for col in ("trade_date", "delisted_date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df


def _build_cfg(module, args: argparse.Namespace):
    overrides: dict[str, object] = {}
    if args.window_len is not None:
        overrides["window_len"] = args.window_len
    if args.horizons is not None:
        overrides["horizons"] = tuple(int(x) for x in args.horizons.split(",") if x.strip())
    if args.embargo_days is not None:
        overrides["embargo_days"] = args.embargo_days
    if args.n_buckets is not None:
        overrides["n_buckets"] = args.n_buckets
    cfg_cls = module.DataConfig
    if is_dataclass(cfg_cls):
        known = {f.name for f in fields(cfg_cls)}
        unknown = sorted(set(overrides) - known)
        if unknown:
            raise SystemExit(f"klinefm_data.DataConfig 不支持参数：{unknown}")
    return cfg_cls(**overrides)


def _parse_strategies(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(BASELINE_NAMES)
    names = [x.strip() for x in raw.split(",") if x.strip()]
    unknown = [x for x in names if x not in BASELINE_NAMES]
    if unknown:
        raise SystemExit(f"未知基线：{unknown}；可选 {list(BASELINE_NAMES)}")
    return names


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    module = load_klinefm_data_module(args.data_module)
    cfg = _build_cfg(module, args)

    if args.synthetic:
        bars = make_synthetic_bars(
            n_symbols=args.synthetic_symbols,
            n_days=args.synthetic_days,
            seed=args.synthetic_seed,
        )
    else:
        bars = _load_bars(Path(args.bars))
    if args.save_bars is not None:
        args.save_bars.parent.mkdir(parents=True, exist_ok=True)
        bars.to_csv(args.save_bars, index=False)

    names = _parse_strategies(args.strategies)
    report = evaluate_baselines(
        bars,
        cfg,
        module=module,
        baseline_names=names,
        eval_start=args.eval_start,
        eval_end=args.eval_end,
        retrain_every_months=args.retrain_every_months,
        cost_bps=args.cost_bps,
        holding_days=args.holding_days,
        n_quantiles=args.n_quantiles,
        horizon=args.horizon,
        seed=args.seed,
        audit=not args.skip_audit,
    )
    md_path, json_path = write_report(report, args.out_dir)
    print(f"report_md={md_path}")
    print(f"report_json={json_path}")
    print(f"strategies={','.join(report['strategies'].keys())}")
    print(f"folds={report['meta']['walk_forward']['n_folds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
