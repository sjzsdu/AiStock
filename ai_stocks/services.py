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
    return StockHandler(symbol, days=days) if days else StockHandler(symbol)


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

