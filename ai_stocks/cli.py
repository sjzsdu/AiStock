"""ai-stocks 命令行：训练 → 评估 → 预测三步复用持久化 checkpoint。

示例：
    ai-stocks train --symbol 601688 --data-dir ./data --epochs 20
    ai-stocks evaluate --symbol 601688 --data-dir ./data
    ai-stocks predict --symbol 601688 --data-dir ./data
    ai-stocks eval --seed 42 --epochs 2
"""

import argparse
from pathlib import Path

from ai_stocks.config import DEFAULT_DATA_DIR
from ai_stocks.handlers import StockHandler
from ai_stocks.predictions import StockPrediction
from ai_stocks.utils import set_seed


def _add_common_args(parser, with_model_args=True):
    parser.add_argument("--symbol", default="601688", help="股票代码（默认 601688）")
    parser.add_argument("--data-dir", type=Path, default=Path(DEFAULT_DATA_DIR),
                        help=f"checkpoint 根目录（默认 {DEFAULT_DATA_DIR}）")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="显式指定 .pth 文件，覆盖按配置哈希推导的路径")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto",
                        help="训练/推理设备（默认 auto）")
    parser.add_argument("--synthetic", action="store_true",
                        help="使用确定性合成行情，不访问外部数据源")
    parser.add_argument("--synthetic-rows", type=int, default=400,
                        help="合成行情行数（默认 400，仅 --synthetic 时生效；增大窗口长度时需相应增加）")
    if with_model_args:
        parser.add_argument("--sequence-length", type=int, default=90, help="输入窗口长度（默认 90）")
        parser.add_argument("--horizon", type=int, default=5, help="预测未来交易日数（默认 5）")
        parser.add_argument("--test-ratio", type=float, default=0.2, help="留出测试集比例（默认 0.2）")
        parser.add_argument("--purge-gap", type=int, default=None,
                            help="训练/测试间隔样本数（默认 sequence_length + horizon - 1）")
        parser.add_argument("--batch-size", type=int, default=32, help="批大小（默认 32）")
        parser.add_argument("--limit-ratio", type=float, default=None,
                            help="单日涨跌幅限制，如 0.10 / 0.20 / 0.05；默认按代码自动判定")
        parser.add_argument("--fit-all", action="store_true",
                            help="用全部数据训练（不留测试集，不能用于诚实评估）")


def _loader_kwargs(args):
    return {
        "sequence_length": args.sequence_length,
        "horizon": args.horizon,
        "test_ratio": 0.0 if args.fit_all else args.test_ratio,
        "batch_size": args.batch_size,
        **({"purge_gap": args.purge_gap} if args.purge_gap is not None else {}),
    }


def _build_prediction(args, epochs=10):
    set_seed(args.seed)
    if args.synthetic:
        from ai_stocks.offline_eval import SyntheticStockData
        handler = StockHandler(args.symbol, stock_data=SyntheticStockData(
            args.symbol, n=args.synthetic_rows, seed=args.seed
        ))
    else:
        handler = StockHandler(args.symbol)
    # 部分 torch CPU oneDNN 构建在 batch=1 LSTM 推理下报 "could not create a primitive"
    import torch
    torch.backends.mkldnn.enabled = False
    return StockPrediction(
        args.symbol,
        handler=handler,
        loader_kwargs=_loader_kwargs(args),
        data_dir=args.data_dir,
        epochs=epochs,
        device=None if args.device == "auto" else args.device,
        file=args.checkpoint,
        limit_ratio=args.limit_ratio,
    )


def _require_checkpoint(prediction, action, train_cmd="train"):
    if not prediction.trained:
        raise SystemExit(
            f"checkpoint 不存在：{prediction.file}；请先运行 `ai-stocks {train_cmd}` 后再 {action}"
        )


def _print_kv(mapping):
    for key, value in mapping.items():
        print(f"{key}={value}")


def cmd_train(args):
    prediction = _build_prediction(args, epochs=args.epochs)
    resumed = prediction.trained
    loss_history = prediction.train(show_loss=args.show_loss)
    result = {
        "symbol": args.symbol,
        "checkpoint": prediction.file,
        "epochs": args.epochs,
        "final_train_loss": round(float(loss_history[-1]), 6),
        "trained_from_existing_checkpoint": resumed,
    }
    if not args.fit_all:
        result["test_mse"] = round(float(prediction.evaluate()), 6)
    else:
        result["note"] = "fit-all checkpoint 无留出测试集，不可用于诚实评估"
    _print_kv(result)
    return result


def cmd_evaluate(args):
    prediction = _build_prediction(args)
    _require_checkpoint(prediction, "evaluate")
    mse = prediction.evaluate()
    result = {"symbol": args.symbol, "checkpoint": prediction.file, "test_mse": round(float(mse), 6)}
    _print_kv(result)
    return result


def cmd_predict(args):
    prediction = _build_prediction(args)
    _require_checkpoint(prediction, "predict")
    prediction.predict()
    result = {
        "symbol": args.symbol,
        "checkpoint": prediction.file,
        "last_close": round(float(prediction.vals[-1]), 4),
        "predicted_prices": [round(float(v), 4) for v in prediction.predicts],
        "grow_percent": prediction.grow_percent(),
    }
    _print_kv(result)
    if args.show:
        prediction.show()
    return result


def cmd_eval(args):
    from ai_stocks.offline_eval import run_offline_eval
    result = run_offline_eval(seed=args.seed, epochs=args.epochs, data_dir=args.data_dir)
    _print_kv({k: v for k, v in result.items() if k != "checkpoint"})
    return result


def _add_panel_args(parser, with_training=False):
    parser.add_argument("--symbols", default=None, help="逗号分隔股票代码；省略时使用合成面板")
    parser.add_argument("--data-dir", type=Path, default=Path(DEFAULT_DATA_DIR),
                        help=f"checkpoint 根目录（默认 {DEFAULT_DATA_DIR}）")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="显式指定 .pth 文件，覆盖按配置哈希推导的路径")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--synthetic", action="store_true", help="使用确定性合成面板，不访问外部数据源")
    parser.add_argument("--synthetic-symbols", type=int, default=20)
    parser.add_argument("--synthetic-days", type=int, default=400)
    parser.add_argument("--sequence-length", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--purge-gap", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    if with_training:
        parser.add_argument("--epochs", type=int, default=10)


def _build_panel_prediction(args, epochs=10):
    set_seed(args.seed)
    from ai_stocks.datas.panel import PanelDataloader, build_panel
    from ai_stocks.panel_data import ChinaStockPanelProvider, SyntheticPanelProvider
    from ai_stocks.predictions import CrossSectionPrediction
    import torch
    torch.backends.mkldnn.enabled = False

    if args.synthetic or not args.symbols:
        provider = SyntheticPanelProvider(
            n_symbols=args.synthetic_symbols, n_days=args.synthetic_days, seed=args.seed
        )
        symbols = provider.symbols
    else:
        provider = ChinaStockPanelProvider()
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    panel = build_panel(symbols, provider.symbol_frame, provider.benchmark_frame, horizon=args.horizon)
    loader = PanelDataloader(
        panel, sequence_length=args.sequence_length, horizon=args.horizon,
        batch_size=args.batch_size, test_ratio=args.test_ratio, purge_gap=args.purge_gap,
    )
    return CrossSectionPrediction(
        loader, data_dir=args.data_dir, epochs=epochs,
        device=None if args.device == "auto" else args.device, file=args.checkpoint,
    )


def _ic_result(prediction):
    ic_mean, ic_std, ic_pos = prediction.evaluate_rank_ic()
    return {
        "mean_rank_ic": round(ic_mean, 4),
        "ic_std": round(ic_std, 4),
        "positive_ic_ratio": round(ic_pos, 4),
    }


def cmd_panel_train(args):
    prediction = _build_panel_prediction(args, epochs=args.epochs)
    resumed = prediction.trained
    loss_history = prediction.train()
    result = {
        "model": "cross_section",
        "n_symbols": len(prediction.loader.symbols),
        "n_dates": len(prediction.loader.dates),
        "checkpoint": prediction.file,
        "epochs": args.epochs,
        "final_train_loss": round(float(loss_history[-1]), 6),
        "test_mse": round(float(prediction.evaluate()), 6),
        "trained_from_existing_checkpoint": resumed,
        **_ic_result(prediction),
    }
    _print_kv(result)
    return result


def cmd_panel_evaluate(args):
    prediction = _build_panel_prediction(args)
    _require_checkpoint(prediction, "panel-evaluate", "panel-train")
    result = {
        "model": "cross_section",
        "checkpoint": prediction.file,
        "test_mse": round(float(prediction.evaluate()), 6),
        **_ic_result(prediction),
    }
    _print_kv(result)
    return result


def cmd_panel_predict(args):
    prediction = _build_panel_prediction(args)
    _require_checkpoint(prediction, "panel-predict", "panel-train")
    ranking = prediction.predict_latest()
    result = {
        "model": "cross_section",
        "checkpoint": prediction.file,
        "date": prediction.loader.latest_date(),
        "ranking": ranking,
    }
    _print_kv({k: v for k, v in result.items() if k != "ranking"})
    for i, row in ranking.head(args.top_k).iterrows():
        print(f"top_{i + 1}={row['symbol']}:{row['score']:.4f}")
    return result


def cmd_klinefm_stats(args):
    from ai_stocks.klinefm.data import main as klinefm_stats

    argv = ["--synthetic", "--seed", str(args.seed)] if args.synthetic else ["--bars", str(args.bars)]
    if args.train_end:
        argv += ["--train-end", args.train_end]
    if args.val_end:
        argv += ["--val-end", args.val_end]
    if args.test_end:
        argv += ["--test-end", args.test_end]
    return klinefm_stats(argv)


def build_parser():
    parser = argparse.ArgumentParser(prog="ai-stocks", description="AiStock 命令行工具")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="训练并保存 checkpoint（可复用已有 checkpoint 继续训练）")
    _add_common_args(p_train)
    p_train.add_argument("--epochs", type=int, default=10, help="训练轮数（默认 10）")
    p_train.add_argument("--show-loss", action="store_true", help="绘制训练损失曲线")
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="加载已保存 checkpoint，在留出测试集上评估")
    _add_common_args(p_eval)
    p_eval.set_defaults(func=cmd_evaluate)

    p_predict = sub.add_parser("predict", help="加载已保存 checkpoint，用最新窗口预测未来价格")
    _add_common_args(p_predict)
    p_predict.add_argument("--show", action="store_true", help="绘制历史与预测价格曲线")
    p_predict.set_defaults(func=cmd_predict)

    p_offline = sub.add_parser("eval", help="一键可复现离线评估（合成数据：训练 → 评估 → 预测）")
    p_offline.add_argument("--seed", type=int, default=42)
    p_offline.add_argument("--epochs", type=int, default=2)
    p_offline.add_argument("--data-dir", type=Path, default=None)
    p_offline.set_defaults(func=cmd_eval)

    p_panel_train = sub.add_parser("panel-train", help="训练跨股票共享的横截面模型并保存 checkpoint")
    _add_panel_args(p_panel_train, with_training=True)
    p_panel_train.set_defaults(func=cmd_panel_train)

    p_panel_eval = sub.add_parser("panel-evaluate", help="加载横截面 checkpoint，评估 MSE 与截面 Rank IC")
    _add_panel_args(p_panel_eval)
    p_panel_eval.set_defaults(func=cmd_panel_evaluate)

    p_panel_predict = sub.add_parser("panel-predict", help="加载横截面 checkpoint，输出最新一日全股票打分排序")
    _add_panel_args(p_panel_predict)
    p_panel_predict.add_argument("--top-k", type=int, default=5)
    p_panel_predict.set_defaults(func=cmd_panel_predict)

    p_klinefm = sub.add_parser("klinefm-stats", help="KLineFM PIT 数据集样本量与标签分布统计")
    p_klinefm.add_argument("--bars", type=Path, default=None, help="PIT daily_bars CSV 路径")
    p_klinefm.add_argument("--synthetic", action="store_true", help="使用确定性合成 PIT 行情")
    p_klinefm.add_argument("--seed", type=int, default=42)
    p_klinefm.add_argument("--train-end", default=None)
    p_klinefm.add_argument("--val-end", default=None)
    p_klinefm.add_argument("--test-end", default=None)
    p_klinefm.set_defaults(func=cmd_klinefm_stats)

    return parser


def run(argv=None):
    """执行命令并返回结构化结果（供程序调用与测试）。"""
    args = build_parser().parse_args(argv)
    return args.func(args)


def main(argv=None):
    """console script 入口：返回整型退出码。"""
    run(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
