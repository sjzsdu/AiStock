"""程序化服务层：CLI 与本地 Web 共用同一套结构化操作，返回可 JSON 化的 dict。"""

from dataclasses import dataclass, field
from pathlib import Path

from ai_stocks.config import DEFAULT_DATA_DIR
from ai_stocks.handlers import StockHandler
from ai_stocks.predictions import StockDirectionPrediction, StockPrediction
from ai_stocks.utils import daily_limit_ratio, set_seed


class CheckpointMissingError(RuntimeError):
    """请求的 checkpoint 尚未训练保存。"""


@dataclass
class ServiceConfig:
    data_dir: Path = field(default_factory=lambda: Path(DEFAULT_DATA_DIR))
    checkpoint: Path | None = None
    seed: int = 42
    device: str = "auto"
    synthetic: bool = False
    synthetic_rows: int = 160
    sequence_length: int = 20
    horizon: int = 5
    test_ratio: float = 0.2
    purge_gap: int | None = None
    batch_size: int = 32
    limit_ratio: float | None = None
    fit_all: bool = False
    days: int = 365
    head: str = "linear"

    def loader_kwargs(self):
        return {
            "sequence_length": self.sequence_length,
            "horizon": self.horizon,
            "test_ratio": 0.0 if self.fit_all else self.test_ratio,
            "batch_size": self.batch_size,
            **({"purge_gap": self.purge_gap} if self.purge_gap is not None else {}),
        }


def _disable_mkldnn():
    # 部分 torch CPU oneDNN 构建在 batch=1 LSTM 推理下报 "could not create a primitive"
    import torch
    torch.backends.mkldnn.enabled = False


def _handler(symbol, config, days=None):
    if config.synthetic:
        from ai_stocks.offline_eval import SyntheticStockData
        return StockHandler(symbol, stock_data=SyntheticStockData(
            symbol, n=config.synthetic_rows, seed=config.seed
        ))
    from ai_stocks.panel_data import TencentStockData
    return StockHandler(symbol, stock_data=TencentStockData(
        symbol, days=days or 365 * 10, with_benchmark=True
    ))


def build_stock_prediction(symbol, config=None, epochs=10):
    config = config or ServiceConfig()
    set_seed(config.seed)
    _disable_mkldnn()
    return StockPrediction(
        symbol,
        handler=_handler(symbol, config),
        loader_kwargs=config.loader_kwargs(),
        data_dir=config.data_dir,
        epochs=epochs,
        device=None if config.device == "auto" else config.device,
        file=config.checkpoint,
        limit_ratio=config.limit_ratio,
    )


def build_direction_prediction(symbol, config=None, epochs=10):
    config = config or ServiceConfig()
    set_seed(config.seed)
    _disable_mkldnn()
    return StockDirectionPrediction(
        symbol,
        handler=_handler(symbol, config, days=config.days),
        loader_kwargs=config.loader_kwargs(),
        model_kwargs={"head": config.head},
        data_dir=config.data_dir,
        epochs=epochs,
        device=None if config.device == "auto" else config.device,
        file=config.checkpoint,
    )


def _require_checkpoint(prediction, action, train_cmd="train"):
    if not prediction.trained:
        raise CheckpointMissingError(
            f"checkpoint 不存在：{prediction.file}；请先运行 `ai-stocks {train_cmd}` 后再 {action}"
        )


def train(symbol, config=None, epochs=10, show_loss=False):
    config = config or ServiceConfig()
    prediction = build_stock_prediction(symbol, config, epochs=epochs)
    resumed = prediction.trained
    loss_history = prediction.train(show_loss=show_loss)
    result = {
        "symbol": symbol,
        "checkpoint": prediction.file,
        "epochs": epochs,
        "final_train_loss": round(float(loss_history[-1]), 6),
        "trained_from_existing_checkpoint": resumed,
    }
    if not config.fit_all:
        result["test_mse"] = round(float(prediction.evaluate()), 6)
    else:
        result["note"] = "fit-all checkpoint 无留出测试集，不可用于诚实评估"
    return result


def evaluate(symbol, config=None):
    config = config or ServiceConfig()
    prediction = build_stock_prediction(symbol, config)
    _require_checkpoint(prediction, "evaluate")
    return {
        "symbol": symbol,
        "checkpoint": prediction.file,
        "test_mse": round(float(prediction.evaluate()), 6),
    }


def single_walkforward(symbol, config=None, horizon=None, initial_train=250, fold_dates=21,
                       epochs=30, folds=None, include_torch=True):
    """对单股做严格滚动样本外回测，并把报告缓存到 data/<symbol>/walkforward.json。"""
    from ai_stocks.features import build_features
    from ai_stocks.single_stock_eval import save_report, walk_forward_single_stock

    config = config or ServiceConfig()
    set_seed(config.seed)
    handler = _handler(symbol, config, days=365 * 10)
    benchmark = getattr(getattr(handler, "stock_data", None), "benchmark_close", None)
    features = build_features(handler.origin, benchmark)
    report = walk_forward_single_stock(
        features,
        symbol=symbol,
        horizon=horizon or config.horizon,
        initial_train=initial_train,
        fold_dates=fold_dates,
        seq_len=config.sequence_length,
        epochs=epochs,
        seed=config.seed,
        limit_ratio=config.limit_ratio or daily_limit_ratio(symbol),
        max_folds=folds,
        include_torch=include_torch,
    )
    path = Path(config.data_dir) / symbol / "walkforward.json"
    save_report(report, path)
    report["report_path"] = str(path)
    return report


def load_single_walkforward(symbol, config=None):
    from ai_stocks.single_stock_eval import load_report

    config = config or ServiceConfig()
    return load_report(Path(config.data_dir) / symbol / "walkforward.json")


def _attach_credibility(result, symbol, config):
    """把缓存的样本外回测结论附加到预测结果，并区分生产预测与模型输出。"""
    report = load_single_walkforward(symbol, config)
    if not report:
        return result
    direction = report["direction"]
    price = report["price"]
    dir_metrics = direction["models"][direction["selected"]]
    base_metrics = direction["models"]["majority"]
    result.update({
        "credibility": report["credibility"],
        "backtest": {
            "asof": report["asof"],
            "oos_samples": report["data"]["oos_samples"],
            "oos_start": report["data"]["oos_start"],
            "oos_end": report["data"]["oos_end"],
            "n_folds": report["config"]["n_folds"],
            "direction_model": direction["selected"],
            "direction_accuracy": dir_metrics["accuracy"],
            "direction_baseline_accuracy": base_metrics["accuracy"],
            "direction_accuracy_gain_pp": dir_metrics["accuracy_gain_pp"],
            "direction_brier_skill": dir_metrics["brier_skill"],
            "direction_auc": dir_metrics["auc"],
            "direction_p_value": dir_metrics["p_value"],
            "direction_verdict": direction["verdict"],
            "price_model": price["selected"],
            "price_mae": price["selected_mae"],
            "random_walk_mae": price["models"]["random_walk"]["mae"],
            "price_models": price["models"],
            "strategy": report["strategy"],
        },
    })
    # 方向：滚动的样本外结论优先于留出集指标
    result["direction_accuracy"] = dir_metrics["accuracy"]
    result["direction_baseline_accuracy"] = base_metrics["accuracy"]
    result["direction_accuracy_gain_pp"] = dir_metrics["accuracy_gain_pp"]
    result["direction_brier_skill"] = dir_metrics["brier_skill"]
    result["direction_auc"] = dir_metrics["auc"]
    result["direction_p_value"] = dir_metrics["p_value"]
    result["direction_verdict"] = direction["verdict"]
    result["direction_model"] = direction["selected"]

    # 价格：若回测显示随机游走最优，生产预测改用随机游走，模型路径单独保留
    result["model_predicted_prices"] = list(result["predicted_prices"])
    result["forecast_method"] = price["selected"]
    if price["selected"] == "random_walk":
        last_close = float(result["last_close"])
        result["predicted_prices"] = [round(last_close, 4)] * len(result["predicted_prices"])
        result["grow_percent"] = 0.0

    # 方向：若回测显示多数类基线最优，概率退化为最近 60 个交易日上涨频率（无信息但诚实）
    result["model_up_probability"] = result.get("up_probability")
    base_rate = direction.get("trailing_up_rate_60", direction.get("base_rate"))
    if base_rate is not None and direction["selected"] == "majority":
        result["up_probability"] = base_rate
        result["direction"] = "up" if base_rate >= 0.5 else "down"
        result["probability_note"] = "无模型通过样本外检验，上涨概率退化为最近 60 个交易日上涨频率"

    # 用报告中的真实历史 horizon 日收益分位给出不确定性区间
    interval = price.get("interval_80_returns")
    if interval:
        last_close = float(result["last_close"])
        low, high = interval
        result["prediction_interval_80"] = [
            round(last_close * (1 + float(low)), 4),
            round(last_close * (1 + float(high)), 4),
        ]
        result["interval_note"] = (
            f"基于历史 {report['config']['horizon']} 日收益的 10%/90% 分位，不是模型置信区间"
        )
    return result


def predict(symbol, config=None, auto_train=False, epochs=10, show=False):
    config = config or ServiceConfig()
    prediction = build_stock_prediction(symbol, config, epochs=epochs)
    if not prediction.trained:
        if auto_train:
            prediction.train()
        else:
            _require_checkpoint(prediction, "predict", "train")
    prediction.predict()
    result = {
        "symbol": symbol,
        "checkpoint": prediction.file,
        "last_close": round(float(prediction.vals[-1]), 4),
        "predicted_prices": [round(float(v), 4) for v in prediction.predicts],
        "grow_percent": prediction.grow_percent(),
        "daily_limit_ratio": config.limit_ratio or daily_limit_ratio(symbol),
    }
    # 同配置若已有方向概率模型，一并给出次日上涨概率与样本外准确率结论
    if config.checkpoint is None:
        direction = build_direction_prediction(symbol, config, epochs=epochs)
        if auto_train and not direction.trained:
            direction.train()
        if direction.trained:
            result.update(direction.predict_probability())
            if direction.loader.test_ratio > 0:
                metrics = direction.evaluate_metrics()
                result["direction_accuracy"] = metrics["accuracy"]
                result["direction_baseline_accuracy"] = metrics["baseline_accuracy"]
                result["direction_accuracy_gain_pp"] = metrics["accuracy_gain_pp"]
                result["direction_brier_skill"] = metrics["brier_skill"]
                result["direction_auc"] = metrics["auc"]
                result["direction_p_value"] = metrics["p_value"]
                result["direction_verdict"] = metrics["verdict"]
    if config.checkpoint is None:
        result = _attach_credibility(result, symbol, config)
    if show:
        prediction.show()
    return result


def train_direction(symbol, config=None, epochs=20):
    config = config or ServiceConfig()
    prediction = build_direction_prediction(symbol, config, epochs=epochs)
    loss_history = prediction.train()
    if prediction.loader.test_ratio == 0:
        return {
            "symbol": symbol,
            "checkpoint": prediction.file,
            "final_train_loss": round(float(loss_history[-1]), 6),
            "note": "fit-all 无留出测试集，不可诚实评估",
        }
    result = prediction.evaluate_metrics()
    result.pop("calibration_bins", None)
    result["final_train_loss"] = round(float(loss_history[-1]), 6)
    return result


def evaluate_direction(symbol, config=None):
    config = config or ServiceConfig()
    prediction = build_direction_prediction(symbol, config)
    _require_checkpoint(prediction, "direction-evaluate", "direction-train")
    result = prediction.evaluate_metrics()
    result.pop("calibration_bins", None)
    return result


def predict_direction(symbol, config=None):
    config = config or ServiceConfig()
    prediction = build_direction_prediction(symbol, config)
    _require_checkpoint(prediction, "direction-predict", "direction-train")
    return prediction.predict_probability()


def history(symbol, config=None, limit=60):
    """返回最近 limit 根日 K（原始价格，不归一化），供 Web K 线图展示。"""
    config = config or ServiceConfig()
    df = _handler(symbol, config, days=config.days).origin
    cols = ["日期", "开盘", "收盘", "最高", "最低", "成交量"]
    rows = [
        {
            "date": str(row["日期"]),
            "open": round(float(row["开盘"]), 4),
            "close": round(float(row["收盘"]), 4),
            "high": round(float(row["最高"]), 4),
            "low": round(float(row["最低"]), 4),
            "volume": round(float(row["成交量"]), 2),
        }
        for _, row in df[cols].tail(limit).iterrows()
    ]
    return {
        "symbol": symbol,
        "daily_limit_ratio": config.limit_ratio or daily_limit_ratio(symbol),
        "bars": rows,
    }


def walkforward(config=None, symbols=None, synthetic=False, compare=True,
                initial_train=60, fold_dates=40, epochs=6, folds=3, top_k=5):
    """滚动扩展窗口样本外评估，可对比 linear / mlp / lstm 三种网络头。

    默认只使用真实行情；合成面板必须显式传入 synthetic=True（仅供离线测试）。
    """
    from ai_stocks.datas.panel import build_panel
    from ai_stocks.evaluation import walk_forward_evaluate
    from ai_stocks.panel_data import ChinaStockPanelProvider, SyntheticPanelProvider

    config = config or ServiceConfig()
    if synthetic:
        provider = SyntheticPanelProvider(n_symbols=20, n_days=400, seed=config.seed)
        syms = provider.symbols
    elif symbols:
        provider = ChinaStockPanelProvider(days=config.days)
        syms = [s.strip() for s in symbols.split(",") if s.strip()]
    else:
        raise ValueError("真实行情 walk-forward 需要 symbols（逗号分隔）；离线演示请显式 synthetic=True")
    panel = build_panel(syms, provider.symbol_frame, provider.benchmark_frame, horizon=config.horizon)
    heads = ["linear", "mlp", "lstm"] if compare else [config.head]
    results = {}
    for head in heads:
        result = walk_forward_evaluate(
            panel, sequence_length=config.sequence_length, horizon=config.horizon,
            initial_train=initial_train, fold_dates=fold_dates, epochs=epochs,
            head=head, batch_size=config.batch_size, seed=config.seed,
            top_k=top_k, max_folds=folds,
        )
        results[head] = {k: v for k, v in result.items() if k != "calibration_bins"}
    return {"synthetic": synthetic, "n_symbols": len(syms), "results": results}


def list_models(data_dir=None):
    data_dir = Path(data_dir or DEFAULT_DATA_DIR)
    files = sorted(data_dir.rglob("*.pth")) if data_dir.exists() else []
    rows = [{"path": str(path), "size_kb": round(path.stat().st_size / 1024, 1)}
            for path in files]
    return {
        "count": len(rows),
        "total_kb": round(sum(r["size_kb"] for r in rows), 1),
        "data_dir": str(data_dir),
        "models": rows,
    }

