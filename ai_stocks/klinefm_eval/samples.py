"""对接 KLineFM 数据层：加载数据模块、执行 leakage_audit、包装样本与标签。

默认自动发现生产数据层 `ai_stocks.klinefm.data`（WAN-492），也兼容旧的
`klinefm_data.py` 文件或 `--data-module` 路径覆盖。评估层只依赖数据模块的公开接口：
- DataConfig
- generate_samples(bars, cfg, split, label_spec=None) -> (X, y, meta, label_spec)
- leakage_audit(bars, cfg) -> dict[str, bool]
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd


class LeakageAuditError(ValueError):
    """leakage_audit 未全部通过时阻断评估。"""


DEFAULT_DATA_MODULE = "ai_stocks.klinefm.data"


def load_klinefm_data_module(module_path: str | Path | None = None):
    """按路径或模块名加载 KLineFM 数据模块；默认自动发现生产数据层。"""
    if module_path is not None:
        path = Path(module_path)
        if not path.exists():
            raise FileNotFoundError(f"数据模块文件不存在：{path}")
        spec = importlib.util.spec_from_file_location("klinefm_data", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"无法加载数据模块：{path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    try:
        return importlib.import_module(DEFAULT_DATA_MODULE)
    except ModuleNotFoundError:
        pass

    try:
        return importlib.import_module("klinefm_data")
    except ModuleNotFoundError:
        pass

    repo_candidate = Path(__file__).resolve().parents[2] / "klinefm_data.py"
    if repo_candidate.exists():
        return load_klinefm_data_module(repo_candidate)
    raise ModuleNotFoundError(
        f"找不到数据模块 {DEFAULT_DATA_MODULE}（或旧的 klinefm_data.py）；"
        "请确认已安装/检出 ai_stocks.klinefm，或通过 --data-module 指定路径"
    )


def run_leakage_audit(bars: pd.DataFrame, cfg: Any, module: Any) -> dict[str, bool]:
    """执行数据层防穿越自检，任一失败即抛出 LeakageAuditError。"""
    if not hasattr(module, "leakage_audit"):
        return {}
    audit = {key: bool(value) for key, value in module.leakage_audit(bars, cfg).items()}
    failed = [key for key, ok in audit.items() if not ok]
    if failed:
        raise LeakageAuditError(f"leakage_audit 未通过，阻断评估：{', '.join(failed)}")
    return audit


def _normalize_meta(meta: Any) -> pd.DataFrame:
    """把数据层的 meta 转为含 symbol/date 的 DataFrame，拒绝缺失或 NaT 日期。"""
    if isinstance(meta, pd.DataFrame):
        frame = meta.copy()
    elif isinstance(meta, Mapping):
        frame = pd.DataFrame(meta)
    else:
        arr = np.asarray(meta)
        if arr.dtype.names:
            # 生产 generate_samples 返回结构化数组，字段为 symbol / trade_date
            frame = pd.DataFrame({name: arr[name] for name in arr.dtype.names})
        elif arr.ndim == 2 and arr.shape[1] == 2:
            frame = pd.DataFrame(arr, columns=["symbol", "date"])
        else:
            raise ValueError("meta 需为 DataFrame、字典或含字段名的结构化数组")

    if "date" not in frame.columns and "trade_date" in frame.columns:
        frame = frame.rename(columns={"trade_date": "date"})
    missing = [col for col in ("symbol", "date") if col not in frame.columns]
    if missing:
        raise ValueError(
            f"meta 缺少必要字段 {missing}（需包含 symbol 与 date/trade_date）"
        )
    if frame["symbol"].isna().any():
        raise ValueError("meta.symbol 存在缺失值")
    symbols = frame["symbol"].astype(str)
    if (symbols.str.strip() == "").any():
        raise ValueError("meta.symbol 存在空字符串")

    parsed = pd.to_datetime(frame["date"], errors="coerce")
    nat_count = int(parsed.isna().sum())
    if nat_count:
        raise ValueError(
            f"meta.date 解析失败或为 NaT：{nat_count}/{len(parsed)} 条样本"
        )
    frame["symbol"] = symbols
    frame["date"] = parsed.dt.normalize()
    return frame


@dataclass
class SampleSet:
    """与数据层 generate_samples 输出同构的样本集合。"""

    X: np.ndarray
    excess: np.ndarray
    meta: pd.DataFrame
    horizons: tuple[int, ...]
    max_dd: np.ndarray | None = None
    future_vol: np.ndarray | None = None
    label_spec: Any = None

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=np.float32)
        self.excess = np.asarray(self.excess, dtype=np.float64)
        meta = _normalize_meta(self.meta)

        self.horizons = tuple(int(h) for h in self.horizons)
        if self.excess.ndim == 1:
            self.excess = self.excess.reshape(-1, 1)
        if len(meta) != len(self.X) or len(meta) != len(self.excess):
            raise ValueError(
                f"样本长度不一致：X={len(self.X)}, excess={len(self.excess)}, meta={len(meta)}"
            )
        if self.excess.shape[1] != len(self.horizons):
            raise ValueError(
                f"excess 列数 {self.excess.shape[1]} 与 horizons {self.horizons} 不匹配"
            )

        # 固定按 (date, symbol) 排序，保证跨运行、跨折可复现
        order = np.lexsort((meta["symbol"].to_numpy(), meta["date"].to_numpy()))
        if not np.array_equal(order, np.arange(len(order))):
            meta = meta.iloc[order].reset_index(drop=True)
            self.X = self.X[order]
            self.excess = self.excess[order]
            if self.max_dd is not None:
                self.max_dd = np.asarray(self.max_dd)[order]
            if self.future_vol is not None:
                self.future_vol = np.asarray(self.future_vol)[order]
        else:
            meta = meta.reset_index(drop=True)
        self.meta = meta

    @classmethod
    def from_klinefm_output(
        cls,
        output: tuple[Any, Mapping[str, Any], Any, Any],
        horizons: tuple[int, ...] | None = None,
        label_spec: Any = None,
    ) -> "SampleSet":
        X, y, meta, fitted_spec = output
        if not isinstance(y, Mapping) or "excess" not in y:
            raise ValueError("generate_samples 输出必须包含 y['excess']")
        excess = np.asarray(y["excess"], dtype=np.float64)
        if horizons is None:
            quantiles = getattr(fitted_spec, "quantiles", None)
            if isinstance(quantiles, Mapping) and quantiles:
                horizons = tuple(sorted(int(k) for k in quantiles))
            else:
                horizons = tuple(range(1, excess.shape[-1] + 1))
        return cls(
            X=X,
            excess=excess,
            meta=meta,
            horizons=tuple(horizons),
            max_dd=np.asarray(y["max_dd"]) if "max_dd" in y else None,
            future_vol=np.asarray(y["future_vol"]) if "future_vol" in y else None,
            label_spec=label_spec if label_spec is not None else fitted_spec,
        )

    def __len__(self) -> int:
        return len(self.X)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(sorted(self.meta["date"].unique()))

    def horizon_index(self, horizon: int) -> int:
        if horizon not in self.horizons:
            raise ValueError(f"horizon={horizon} 不在 {self.horizons} 中")
        return self.horizons.index(horizon)

    def labels_for(self, horizon: int) -> np.ndarray:
        return self.excess[:, self.horizon_index(horizon)]

    def frame(self, scores: np.ndarray, horizon: int | None = None) -> pd.DataFrame:
        scores = np.asarray(scores, dtype=np.float64).ravel()
        if len(scores) != len(self):
            raise ValueError(f"scores 长度 {len(scores)} 与样本数 {len(self)} 不一致")
        out = self.meta[["date", "symbol"]].copy()
        out["score"] = scores
        if horizon is not None:
            out["label"] = self.labels_for(horizon)
        return out


def _accepts_audit(func: Any) -> bool:
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    if "audit" in params:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def generate_samples(
    module: Any,
    bars: pd.DataFrame,
    cfg: Any,
    split: str,
    label_spec: Any = None,
    horizons: tuple[int, ...] | None = None,
    audit: bool | None = None,
) -> SampleSet:
    """调用数据层 generate_samples 并包装为 SampleSet；空 split 由调用方决定是否跳过。"""
    kwargs: dict[str, Any] = {"label_spec": label_spec}
    if audit is not None and _accepts_audit(module.generate_samples):
        kwargs["audit"] = bool(audit)
    output = module.generate_samples(bars, cfg, split, **kwargs)
    resolved = horizons
    if resolved is None:
        resolved = tuple(int(h) for h in getattr(cfg, "horizons", ()))
    return SampleSet.from_klinefm_output(output, horizons=resolved or None)
