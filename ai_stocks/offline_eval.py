"""可复现的离线评估入口：确定性合成行情 + 固定随机种子，覆盖训练 → 评估 → 预测。

用法：python -m ai_stocks.offline_eval [--seed 42] [--epochs 2] [--data-dir DIR]
"""

import argparse
from contextlib import nullcontext
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

from ai_stocks.handlers import StockHandler
from ai_stocks.predictions import StockPrediction
from ai_stocks.utils import set_seed

SYMBOL = "601688"


class SyntheticStockData:
    """确定性合成 OHLCV，不访问外部行情数据源。"""

    source = "synthetic"

    def __init__(self, symbol=SYMBOL, n=160, seed=0, end=None):
        rng = np.random.default_rng(seed)
        end = pd.Timestamp(end) if end is not None else pd.Timestamp.today().normalize()
        dates = pd.bdate_range(end=end, periods=n).strftime("%Y-%m-%d")
        close = np.clip(10 + np.cumsum(rng.normal(0, 0.2, n)), 5, 20)
        open_ = close + rng.normal(0, 0.05, n)
        high = np.maximum(open_, close) + rng.uniform(0, 0.2, n)
        low = np.minimum(open_, close) - rng.uniform(0, 0.2, n)
        prev_close = np.r_[close[0], close[:-1]]
        self.kline = pd.DataFrame({
            "日期": dates,
            "股票代码": [symbol] * n,
            "开盘": open_,
            "收盘": close,
            "最高": high,
            "最低": low,
            "成交量": rng.uniform(1e4, 1e5, n),
            "成交额": rng.uniform(1e5, 1e6, n),
            "振幅": (high - low) / prev_close * 100,
            "涨跌幅": (close - prev_close) / prev_close * 100,
            "换手率": rng.uniform(0.5, 5.0, n),
        })


def run_offline_eval(seed=42, epochs=2, data_dir=None):
    """返回可复现的离线评估指标字典。"""
    set_seed(seed)
    # 部分 torch CPU oneDNN 构建在 batch=1 的 LSTM 推理下报 "could not create a primitive"
    torch.backends.mkldnn.enabled = False
    with tempfile.TemporaryDirectory() if data_dir is None else nullcontext(data_dir) as root:
        root = Path(root)
        handler = StockHandler(SYMBOL, stock_data=SyntheticStockData(SYMBOL, seed=seed))
        prediction = StockPrediction(
            SYMBOL,
            handler=handler,
            loader_kwargs={
                "sequence_length": 20, "horizon": 3, "test_ratio": 0.2, "batch_size": 8,
            },
            data_dir=root,
            epochs=epochs,
            device="cpu",
        )
        loss_history = prediction.train()
        mse = prediction.evaluate()
        prediction.predict()
        return {
            "seed": seed,
            "epochs": epochs,
            "device": str(prediction.device),
            "final_train_loss": round(float(loss_history[-1]), 6),
            "test_mse": round(float(mse), 6),
            "predicted_prices": [round(float(v), 4) for v in prediction.predicts],
            "checkpoint": str(prediction.file),
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description="AiStock 可复现离线评估")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    parser.add_argument("--epochs", type=int, default=2, help="训练轮数（默认 2）")
    parser.add_argument("--data-dir", type=Path, default=None, help="checkpoint 根目录（默认临时目录）")
    args = parser.parse_args(argv)
    result = run_offline_eval(seed=args.seed, epochs=args.epochs, data_dir=args.data_dir)
    for key, value in result.items():
        if key != "checkpoint":
            print(f"{key}={value}")
    return result


if __name__ == "__main__":
    main()
