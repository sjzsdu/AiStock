"""AiStock 公开 API 门面。

依赖方向：handlers / datas / moduls / predictions / predictors，禁止下层反向导入本模块。
"""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .config import DATE_FORMAT, DEFAULT_DATA_DIR
from .utils import gpu_info, is_a_share, generate_short_md5, set_seed, daily_limit_ratio
from .handlers import StockHandler, StockDataHandler
from .predictions import (
    StockPrediction, PricePrediction, OperatePrediction, KlinePrediction, CrossSectionPrediction,
    CrossSectionProbabilityPrediction, StockDirectionPrediction,
)
from .datas.panel import build_panel, PanelDataloader
from .evaluation import binary_metrics, cross_section_metrics, verdict, walk_forward_evaluate
from .stock_info import StockInfo
from .base_stocks import BaseStocks
from .stock_predictor import StockPredictor
from .kline_predictor import KlinePredictor

__all__ = [
    "DATE_FORMAT", "DEFAULT_DATA_DIR",
    "gpu_info", "is_a_share", "generate_short_md5", "set_seed", "daily_limit_ratio",
    "StockHandler", "StockDataHandler",
    "StockPrediction", "PricePrediction", "OperatePrediction", "KlinePrediction",
    "CrossSectionPrediction", "CrossSectionProbabilityPrediction", "StockDirectionPrediction",
    "build_panel", "PanelDataloader",
    "binary_metrics", "cross_section_metrics", "verdict", "walk_forward_evaluate",
    "StockInfo", "BaseStocks", "StockPredictor", "KlinePredictor",
]

try:
    __version__ = version("ai-stocks")
except PackageNotFoundError:
    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if pyproject_path.exists():
        try:
            import tomllib
        except ImportError:  # Python 3.10
            import toml
            __version__ = toml.load(pyproject_path)["tool"]["poetry"]["version"]
        else:
            with pyproject_path.open("rb") as f:
                __version__ = tomllib.load(f)["tool"]["poetry"]["version"]
    else:
        __version__ = None
