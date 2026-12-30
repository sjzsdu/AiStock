"""ai-stocks 命令行：训练 → 评估 → 预测三步复用持久化 checkpoint。

示例：
    ai-stocks predict 601688
    ai-stocks train 601688 --data-dir ./data --epochs 20
    ai-stocks evaluate 601688 --data-dir ./data
    ai-stocks eval --seed 42 --epochs 2
"""

import argparse
from pathlib import Path

from ai_stocks import services
from ai_stocks.config import DEFAULT_DATA_DIR
from ai_stocks.utils import set_seed


def _add_common_args(parser, with_model_args=True):
    parser.add_argument("symbol", nargs="?", default=argparse.SUPPRESS,
                        help="股票代码位置参数，如 ai-stocks predict 601688（默认 601688）")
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
                        help="合成行情行数（默认 400，仅 --synthetic 时生效）")
    if with_model_args:
        parser.add_argument("--sequence-length", type=int, default=20, help="输入窗口长度（默认 20）")
        parser.add_argument("--horizon", type=int, default=5, help="预测未来交易日数（默认 5）")
        parser.add_argument("--test-ratio", type=float, default=0.2, help="留出测试集比例（默认 0.2）")
        parser.add_argument("--purge-gap", type=int, default=None,
                            help="训练/测试间隔样本数（默认 sequence_length + horizon - 1）")
        parser.add_argument("--batch-size", type=int, default=32, help="批大小（默认 32）")
        parser.add_argument("--limit-ratio", type=float, default=None,
                            help="单日涨跌幅限制，如 0.10 / 0.20 / 0.05；默认按代码自动判定")
        parser.add_argument("--fit-all", action="store_true",
                            help="用全部数据训练（不留测试集，不能用于诚实评估）")


def _config_from_args(args):
    return services.ServiceConfig(
        data_dir=args.data_dir,
        checkpoint=args.checkpoint,
        seed=args.seed,
        device=args.device,
        synthetic=args.synthetic,
        synthetic_rows=args.synthetic_rows,
        sequence_length=args.sequence_length,
        horizon=args.horizon,
        test_ratio=args.test_ratio,
        purge_gap=args.purge_gap,
        batch_size=args.batch_size,
        limit_ratio=args.limit_ratio,
        fit_all=args.fit_all,
        days=getattr(args, "days", 365),
        head=getattr(args, "head", "linear"),
    )


def _require_checkpoint(prediction, action, train_cmd="train"):
    if not prediction.trained:
        raise SystemExit(
            f"checkpoint 不存在：{prediction.file}；请先运行 `ai-stocks {train_cmd}` 后再 {action}"
        )


def _call_service(fn, *args, **kwargs):
    """统一把服务层缺少 checkpoint 的异常转成 CLI 的清晰退出信息。"""
    try:
        result = fn(*args, **kwargs)
    except services.CheckpointMissingError as exc:
        raise SystemExit(str(exc)) from exc
    _print_kv(result)
    return result


def _print_kv(mapping):
    for key, value in mapping.items():
        print(f"{key}={value}")


def cmd_train(args):
    return _call_service(
        services.train, args.symbol, _config_from_args(args),
        epochs=args.epochs, show_loss=args.show_loss,
    )


def cmd_evaluate(args):
    return _call_service(services.evaluate, args.symbol, _config_from_args(args))


def cmd_predict(args):
    return _call_service(
        services.predict, args.symbol, _config_from_args(args),
        auto_train=args.auto_train, epochs=args.epochs, show=args.show,
    )


def cmd_eval(args):
    from ai_stocks.offline_eval import run_offline_eval
    result = run_offline_eval(seed=args.seed, epochs=args.epochs, data_dir=args.data_dir)
    _print_kv({k: v for k, v in result.items() if k != "checkpoint"})
    return result


def _add_direction_args(parser, with_training=False):
    _add_common_args(parser)
    parser.add_argument("--days", type=int, default=365, help="真实行情回溯天数（默认 365）")
    parser.add_argument("--head", choices=["linear", "mlp", "lstm"], default="linear")
    if with_training:
        parser.add_argument("--epochs", type=int, default=20)


def cmd_direction_train(args):
    return _call_service(
        services.train_direction, args.symbol, _config_from_args(args), epochs=args.epochs
    )


def cmd_direction_evaluate(args):
    return _call_service(services.evaluate_direction, args.symbol, _config_from_args(args))


def cmd_direction_predict(args):
    return _call_service(services.predict_direction, args.symbol, _config_from_args(args))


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
    parser.add_argument("--days", type=int, default=365 * 10, help="真实行情回溯天数")
    parser.add_argument("--feature-cols", default=None, help="逗号分隔特征列，默认使用面板全部 9 维")
    parser.add_argument("--sequence-length", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--purge-gap", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--probability", action="store_true",
                        help="使用方向概率模型（BCE + sigmoid，输出准确率/Brier/verdict）")
    parser.add_argument("--head", choices=["linear", "mlp", "lstm"], default="linear",
                        help="概率模型网络头（默认 linear）")
    if with_training:
        parser.add_argument("--epochs", type=int, default=10)


def _build_panel(args):
    from ai_stocks.datas.panel import build_panel
    from ai_stocks.panel_data import ChinaStockPanelProvider, SyntheticPanelProvider
    if args.synthetic:
        provider = SyntheticPanelProvider(
            n_symbols=args.synthetic_symbols, n_days=args.synthetic_days, seed=args.seed
        )
        symbols = provider.symbols
    else:
        if not args.symbols:
            raise SystemExit(
                "真实行情面板需要 --symbols（逗号分隔）；离线演示请显式加 --synthetic"
            )
        provider = ChinaStockPanelProvider(days=args.days)
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    return build_panel(symbols, provider.symbol_frame, provider.benchmark_frame, horizon=args.horizon)


def _build_panel_prediction(args, epochs=10):
    set_seed(args.seed)
    from ai_stocks.datas.panel import PanelDataloader
    from ai_stocks.predictions import CrossSectionPrediction, CrossSectionProbabilityPrediction
    import torch
    torch.backends.mkldnn.enabled = False

    panel = _build_panel(args)
    loader = PanelDataloader(
        panel, sequence_length=args.sequence_length, horizon=args.horizon,
        batch_size=args.batch_size, test_ratio=args.test_ratio, purge_gap=args.purge_gap,
        feature_cols=args.feature_cols.split(",") if getattr(args, "feature_cols", None) else None,
    )
    cls = CrossSectionProbabilityPrediction if args.probability else CrossSectionPrediction
    kwargs = {"model_kwargs": {"head": args.head}} if args.probability else {}
    return cls(
        loader, data_dir=args.data_dir, epochs=epochs,
        device=None if args.device == "auto" else args.device, file=args.checkpoint, **kwargs
    )


def _ic_result(prediction):
    ic_mean, ic_std, ic_pos = prediction.evaluate_rank_ic()
    return {
        "mean_rank_ic": round(ic_mean, 4),
        "ic_std": round(ic_std, 4),
        "positive_ic_ratio": round(ic_pos, 4),
    }


def _panel_metrics(prediction):
    if args_probability(prediction):
        metrics = prediction.evaluate_metrics()
        metrics.pop("calibration_bins", None)
        return {"model": "cross_section_prob", **metrics}
    return {"model": "cross_section", "test_mse": round(float(prediction.evaluate()), 6),
            **_ic_result(prediction)}


def args_probability(prediction):
    from ai_stocks.predictions import CrossSectionProbabilityPrediction
    return isinstance(prediction, CrossSectionProbabilityPrediction)


def cmd_panel_train(args):
    prediction = _build_panel_prediction(args, epochs=args.epochs)
    resumed = prediction.trained
    loss_history = prediction.train()
    result = {
        "n_symbols": len(prediction.loader.symbols),
        "n_dates": len(prediction.loader.dates),
        "checkpoint": prediction.file,
        "epochs": args.epochs,
        "final_train_loss": round(float(loss_history[-1]), 6),
        "trained_from_existing_checkpoint": resumed,
        **_panel_metrics(prediction),
    }
    _print_kv(result)
    return result


def cmd_panel_evaluate(args):
    prediction = _build_panel_prediction(args)
    _require_checkpoint(prediction, "panel-evaluate", "panel-train")
    result = {"checkpoint": prediction.file, **_panel_metrics(prediction)}
    _print_kv(result)
    return result


def cmd_panel_predict(args):
    prediction = _build_panel_prediction(args)
    _require_checkpoint(prediction, "panel-predict", "panel-train")
    ranking = prediction.predict_latest()
    result = {
        "model": "cross_section_prob" if args_probability(prediction) else "cross_section",
        "checkpoint": prediction.file,
        "date": prediction.loader.latest_date(),
        "ranking": ranking,
    }
    _print_kv({k: v for k, v in result.items() if k != "ranking"})
    col = "probability" if args_probability(prediction) else "score"
    for i, row in ranking.head(args.top_k).iterrows():
        print(f"top_{i + 1}={row['symbol']}:{row[col]:.4f}")
    return result


def cmd_models(args):
    result = services.list_models(args.data_dir)
    print(f"count={result['count']} total_kb={result['total_kb']} data_dir={result['data_dir']}")
    for row in result["models"]:
        print(f"  {row['path']}  {row['size_kb']}K")
    return result


def cmd_web(args):
    from ai_stocks.web import serve
    return serve(host=args.host, port=args.port, data_dir=args.data_dir,
                 synthetic=args.synthetic, seed=args.seed, device=args.device)


def cmd_desktop(args):
    from ai_stocks.desktop import launch_desktop
    return launch_desktop(
        host=args.host, port=args.port, data_dir=args.data_dir,
        synthetic=args.synthetic, seed=args.seed, device=args.device,
        width=args.width, height=args.height,
    )


def _add_walkforward_args(parser):
    _add_panel_args(parser)
    parser.add_argument("--initial-train", type=int, default=60, help="首折训练序列数")
    parser.add_argument("--fold-dates", type=int, default=40, help="每折测试日期数")
    parser.add_argument("--folds", type=int, default=None, help="最多评估折数（默认全部）")
    parser.add_argument("--epochs", type=int, default=12, help="每折最大训练轮数")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--compare", action="store_true", help="对比 linear / mlp / lstm 三种头")
    parser.add_argument("--top-k", type=int, default=5, help="分层收益 TopK 股票数")


def cmd_panel_walkforward(args):
    from ai_stocks.evaluation import walk_forward_evaluate

    panel = _build_panel(args)
    feature_cols = args.feature_cols.split(",") if args.feature_cols else None
    heads = ["linear", "mlp", "lstm"] if args.compare else [args.head]
    results = {}
    for head in heads:
        result = walk_forward_evaluate(
            panel, feature_cols=feature_cols, sequence_length=args.sequence_length,
            horizon=args.horizon, initial_train=args.initial_train, fold_dates=args.fold_dates,
            epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay, head=head,
            batch_size=args.batch_size, seed=args.seed, top_k=args.top_k, max_folds=args.folds,
        )
        summary = {k: v for k, v in result.items() if k != "calibration_bins"}
        results[head] = summary
        print(f"== head={head} ==")
        _print_kv(summary)
    return results


def cmd_single_walkforward(args):
    config = _config_from_args(args)
    result = services.single_walkforward(
        args.symbol, config, horizon=args.horizon,
        initial_train=args.initial_train, fold_dates=args.fold_dates,
        epochs=args.epochs, folds=args.folds, include_torch=not args.no_lstm,
    )
    direction, price = result["direction"], result["price"]
    selected_dir = direction["models"][direction["selected"]]
    selected_price = price["models"][price["selected"]]
    summary = {
        "symbol": result["symbol"],
        "asof": result["asof"],
        "oos_samples": result["data"]["oos_samples"],
        "n_folds": result["config"]["n_folds"],
        "direction_model": direction["selected"],
        "direction_accuracy": selected_dir["accuracy"],
        "direction_baseline_accuracy": direction["models"]["majority"]["accuracy"],
        "direction_gain_pp": selected_dir["accuracy_gain_pp"],
        "direction_brier_skill": selected_dir["brier_skill"],
        "direction_auc": selected_dir["auc"],
        "direction_p_value": selected_dir["p_value"],
        "direction_verdict": direction["verdict"],
        "price_model": price["selected"],
        "price_mae": selected_price["mae"],
        "random_walk_mae": price["models"]["random_walk"]["mae"],
        "strategy_annualized_sharpe": result["strategy"]["annualized_sharpe"],
        "report": result["report_path"],
    }
    _print_kv(summary)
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
    p_predict.add_argument("--auto-train", action="store_true", help="checkpoint 不存在时自动先训练")
    p_predict.add_argument("--epochs", type=int, default=10, help="自动训练时的轮数（默认 10）")
    p_predict.set_defaults(func=cmd_predict)

    p_models = sub.add_parser("models", help="列出本地 checkpoint 的位置与大小")
    p_models.add_argument("--data-dir", type=Path, default=Path(DEFAULT_DATA_DIR),
                          help=f"checkpoint 根目录（默认 {DEFAULT_DATA_DIR}）")
    p_models.set_defaults(func=cmd_models)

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

    p_wf = sub.add_parser("panel-walkforward", help="滚动样本外评估：准确率、Brier、Rank IC/ICIR 与 verdict")
    _add_walkforward_args(p_wf)
    p_wf.set_defaults(func=cmd_panel_walkforward)

    p_swf = sub.add_parser(
        "single-walkforward",
        help="单股严格滚动样本外回测：随机游走/多数类基线 + 线性/树/LSTM",
    )
    _add_common_args(p_swf)
    p_swf.add_argument("--epochs", type=int, default=30, help="每折 LSTM 最大训练轮数（默认 30）")
    p_swf.add_argument("--initial-train", type=int, default=250, help="首折训练特征行数（默认 250）")
    p_swf.add_argument("--fold-dates", type=int, default=21, help="每折测试交易日数（默认 21）")
    p_swf.add_argument("--folds", type=int, default=None, help="最多评估折数（默认全部）")
    p_swf.add_argument("--no-lstm", action="store_true", help="跳过 LSTM，仅跑线性/树模型（更快）")
    p_swf.set_defaults(func=cmd_single_walkforward)

    p_dir_train = sub.add_parser("direction-train", help="训练单股次日方向概率模型并评估")
    _add_direction_args(p_dir_train, with_training=True)
    p_dir_train.set_defaults(func=cmd_direction_train)

    p_dir_eval = sub.add_parser("direction-evaluate", help="加载方向概率 checkpoint，输出准确率与上涨概率")
    _add_direction_args(p_dir_eval)
    p_dir_eval.set_defaults(func=cmd_direction_evaluate)

    p_dir_pred = sub.add_parser("direction-predict", help="加载方向概率 checkpoint，预测次日上涨概率")
    _add_direction_args(p_dir_pred)
    p_dir_pred.set_defaults(func=cmd_direction_predict)

    p_klinefm = sub.add_parser("klinefm-stats", help="KLineFM PIT 数据集样本量与标签分布统计")
    p_klinefm.add_argument("--bars", type=Path, default=None, help="PIT daily_bars CSV 路径")
    p_klinefm.add_argument("--synthetic", action="store_true", help="使用确定性合成 PIT 行情")
    p_klinefm.add_argument("--seed", type=int, default=42)
    p_klinefm.add_argument("--train-end", default=None)
    p_klinefm.add_argument("--val-end", default=None)
    p_klinefm.add_argument("--test-end", default=None)
    p_klinefm.set_defaults(func=cmd_klinefm_stats)

    p_web = sub.add_parser("web", help="启动本地 Web 工作台（默认 http://127.0.0.1:8000）")
    p_web.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1，勿对公网开放）")
    p_web.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000）")
    p_web.add_argument("--data-dir", type=Path, default=Path(DEFAULT_DATA_DIR))
    p_web.add_argument("--seed", type=int, default=42)
    p_web.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p_web.add_argument("--synthetic", action="store_true", help="使用确定性合成行情（离线演示）")
    p_web.set_defaults(func=cmd_web)

    p_desktop = sub.add_parser("desktop", help="启动桌面窗口（需 pip install pywebview，复用同一工作台）")
    p_desktop.add_argument("--host", default="127.0.0.1")
    p_desktop.add_argument("--port", type=int, default=0, help="内部服务端口（默认自动分配）")
    p_desktop.add_argument("--data-dir", type=Path, default=Path(DEFAULT_DATA_DIR))
    p_desktop.add_argument("--seed", type=int, default=42)
    p_desktop.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p_desktop.add_argument("--synthetic", action="store_true", help="使用确定性合成行情（离线演示）")
    p_desktop.add_argument("--width", type=int, default=1280)
    p_desktop.add_argument("--height", type=int, default=860)
    p_desktop.set_defaults(func=cmd_desktop)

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
