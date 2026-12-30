"""单股严格滚动样本外评估：随机游走 / 多数类基线 + 线性与树模型 + 与生产一致的 LSTM。

每一折只用该折起点之前的数据拟合标准化与模型，并在训练/测试之间留出 horizon 天
purge gap；测试段预测按时间拼接，绝不使用未来数据。评估结果用于判断预测是否
真的具备样本外能力，而不是用训练集指标充数。
"""

import numpy as np
import pandas as pd
from scipy import stats

from ai_stocks.evaluation import binary_metrics, verdict
from ai_stocks.features import FEATURE_COLS, WARMUP, forward_returns


def _direction_selection(models, alpha=0.05, min_gain_pp=1.0):
    baseline = models["majority"]["accuracy"]
    best_name, best = None, None
    for name, metrics in models.items():
        if name == "majority":
            continue
        gain = metrics["accuracy_gain_pp"]
        if gain < min_gain_pp or metrics["p_value"] > alpha or metrics["brier_skill"] <= 0:
            continue
        if best is None or metrics["accuracy"] > best["accuracy"]:
            best_name, best = name, metrics
    if best is None:
        return {
            "model": "majority",
            "accuracy": baseline,
            "reasons": [f"没有模型同时满足：提升≥{min_gain_pp:.1f}pp、p≤{alpha}、Brier skill>0"],
        }
    return {"model": best_name, "accuracy": best["accuracy"], "reasons": []}


def _price_selection(models, alpha=0.10, min_improvement=0.02):
    baseline = models["random_walk"]
    best_name, best = None, None
    for name, metrics in models.items():
        if name == "random_walk":
            continue
        improvement = (baseline["mae"] - metrics["mae"]) / baseline["mae"]
        if improvement < min_improvement:
            continue
        if name in ("mean", "ridge", "hgb", "lstm_daily"):
            err_model = np.asarray(metrics["_errors"], dtype=np.float64)
            err_base = np.asarray(baseline["_errors"], dtype=np.float64)
            if len(err_model) != len(err_base) or len(err_model) < 10:
                continue
            p_value = float(stats.ttest_rel(err_model, err_base).pvalue / 2)  # 单侧：模型误差更小
            if p_value > alpha:
                continue
            metrics = {**metrics, "paired_p_value": p_value}
        if best is None or metrics["mae"] < best["mae"]:
            best_name, best = name, metrics
    if best is None:
        return {
            "model": "random_walk",
            "mae": baseline["mae"],
            "reasons": [f"没有模型显著优于随机游走（MAE 改善≥{min_improvement:.0%} 且单侧 p≤{alpha}）"],
        }
    return {"model": best_name, "mae": best["mae"], "reasons": []}


def _price_metrics(pred_ret, close, fwd_ret, idx):
    pred_ret = np.asarray(pred_ret, dtype=np.float64)
    actual = close[idx] * (1 + fwd_ret[idx])
    predicted = close[idx] * (1 + pred_ret)
    errors = np.abs(predicted - actual)
    return {
        "n": int(len(idx)),
        "mae": round(float(np.mean(errors)), 6),
        "rmse": round(float(np.sqrt(np.mean((predicted - actual) ** 2))), 6),
        "direction_accuracy": round(float(np.mean((pred_ret > 0) == (fwd_ret[idx] > 0))), 4),
        "_errors": errors.tolist(),
    }


def _clean_metrics(metrics):
    return {k: v for k, v in metrics.items() if not k.startswith("_")}


def _train_torch(model, X_train, y_train, criterion, epochs, seed, lr=0.005,
                 weight_decay=1e-3, batch_size=32, patience=5):
    import torch

    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    val_size = max(1, int(len(X_train) * 0.2))
    X_fit, y_fit = X_train[:-val_size], y_train[:-val_size]
    X_val, y_val = X_train[-val_size:], y_train[-val_size:]
    best_state, best_loss, bad = None, float("inf"), 0
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(X_fit))
        for start in range(0, len(X_fit), batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad()
            output = model(torch.as_tensor(X_fit[batch]))
            if output.ndim > 1 and output.shape[-1] == 1:
                output = output.squeeze(-1)
            loss = criterion(output, torch.as_tensor(y_fit[batch]))
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(torch.as_tensor(X_val))
            if pred.ndim > 1 and pred.shape[-1] == 1:
                pred = pred.squeeze(-1)
            val_loss = float(criterion(pred, torch.as_tensor(y_val)).item())
        if val_loss < best_loss - 1e-6:
            best_loss, bad = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def _sequence_batch(features, end_indices, seq_len):
    return np.stack([features[i - seq_len + 1:i + 1] for i in end_indices])


def walk_forward_single_stock(features, symbol="", horizon=5, initial_train=250,
                              fold_dates=21, seq_len=20, epochs=40, seed=42,
                              cost_bps=5.0, limit_ratio=0.10, max_folds=None,
                              include_torch=True):
    """对单股做扩展窗口滚动评估，返回方向与价格两条任务的样本外指标。

    features 需包含 FEATURE_COLS 与 date/close；参数 horizon 为价格任务的前瞻天数。
    方向任务始终预测下一交易日涨跌（与 StockDirectionPrediction 一致）。
    """
    if features.empty:
        raise ValueError("features 为空，无法评估")
    if len(features) > WARMUP:
        features = features.iloc[WARMUP:].reset_index(drop=True)
    n = len(features)
    if initial_train < 60:
        initial_train = 60
    if initial_train >= n - 10:
        raise ValueError(f"数据太短：{n} 条特征，initial_train={initial_train}")

    raw = features[FEATURE_COLS].to_numpy(dtype=np.float64)
    close = features["close"].astype(float).to_numpy()
    fwd_1 = forward_returns(features, 1)
    fwd_h = forward_returns(features, horizon)

    fold_starts = list(range(initial_train, n - horizon, fold_dates))
    if max_folds is not None:
        fold_starts = fold_starts[:max_folds]
    if not fold_starts:
        raise ValueError("没有可用的滚动折")

    dir_models = ("majority", "logit", "hgb") + (("lstm",) if include_torch else ())
    price_models = ("random_walk", "mean", "ridge", "hgb") + (("lstm_daily",) if include_torch else ())
    dir_probs = {name: np.full(n, np.nan) for name in dir_models}
    price_preds = {name: np.full(n, np.nan) for name in price_models}

    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    import torch
    import torch.nn as nn
    from ai_stocks.moduls import ClassifierModule, PriceModule

    torch.backends.mkldnn.enabled = False

    for fold, t0 in enumerate(fold_starts, start=1):
        t1 = min(t0 + fold_dates, n - horizon)
        if t1 <= t0:
            continue
        test_idx = np.arange(t0, t1)
        train_end = t0 - horizon  # purge：训练标签最远到 t0-1
        if train_end < 80:
            continue
        scaler = StandardScaler().fit(raw[:t0])
        scaled = scaler.transform(raw)
        X_train_flat, X_test_flat = scaled[:train_end], scaled[t0:t1]

        y_dir_train = (fwd_1[:train_end] > 0).astype(np.float64)
        y_price_train = fwd_h[:train_end]
        base_rate = float(np.mean(y_dir_train))
        dir_probs["majority"][t0:t1] = base_rate

        # --- 方向：线性 / 树模型 ---
        import warnings

        logit = LogisticRegression(max_iter=2000, C=0.1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            logit.fit(X_train_flat, y_dir_train)
        dir_probs["logit"][t0:t1] = logit.predict_proba(X_test_flat)[:, 1]

        hgb_dir = HistGradientBoostingClassifier(
            max_depth=3, max_iter=150, learning_rate=0.05, l2_regularization=1.0, random_state=seed
        )
        hgb_dir.fit(X_train_flat, y_dir_train)
        dir_probs["hgb"][t0:t1] = hgb_dir.predict_proba(X_test_flat)[:, 1]

        # --- 价格：均值 / 岭回归 / 树模型 ---
        price_preds["random_walk"][t0:t1] = 0.0
        price_preds["mean"][t0:t1] = float(np.mean(y_price_train))
        ridge = Ridge(alpha=10.0)
        ridge.fit(X_train_flat, y_price_train)
        price_preds["ridge"][t0:t1] = ridge.predict(X_test_flat)
        hgb_price = HistGradientBoostingRegressor(
            max_depth=3, max_iter=150, learning_rate=0.05, l2_regularization=1.0, random_state=seed
        )
        hgb_price.fit(X_train_flat, y_price_train)
        price_preds["hgb"][t0:t1] = hgb_price.predict(X_test_flat)

        if not include_torch:
            continue

        # --- 方向：LSTM（与生产方向模型同一 ClassifierModule）---
        seq_train_idx = np.arange(seq_len - 1, train_end)
        seq_test_idx = np.arange(t0, t1)
        X_seq_train = _sequence_batch(scaled, seq_train_idx, seq_len).astype(np.float32)
        X_seq_test = _sequence_batch(scaled, seq_test_idx, seq_len).astype(np.float32)
        y_seq_dir = (fwd_1[seq_train_idx] > 0).astype(np.float32)
        dir_lstm = ClassifierModule(input_size=len(FEATURE_COLS), output_size=1, head="lstm")
        _train_torch(
            dir_lstm, X_seq_train, y_seq_dir, nn.BCEWithLogitsLoss(),
            epochs=epochs, seed=seed + fold, patience=4,
        )
        with torch.no_grad():
            logits = dir_lstm(torch.as_tensor(X_seq_test)).squeeze(1)
            dir_probs["lstm"][t0:t1] = torch.sigmoid(logits).numpy()

        # --- 价格：多步日收益 LSTM（与 StockPrediction 同一 PriceModule）---
        y_daily = np.stack([
            close[i + 1:i + horizon + 1] / close[i:i + horizon] - 1
            for i in seq_train_idx
        ]).astype(np.float32)
        price_lstm = PriceModule(
            input_size=len(FEATURE_COLS), output_size=horizon,
            hidden_size=48, num_layers=1, dropout=0.2,
        )
        _train_torch(
            price_lstm, X_seq_train, y_daily, nn.MSELoss(),
            epochs=epochs, seed=seed + fold, patience=4,
        )
        with torch.no_grad():
            daily = price_lstm(torch.as_tensor(X_seq_test)).numpy()
        daily = np.clip(daily, -limit_ratio, limit_ratio)
        compounded = np.prod(1 + daily, axis=1) - 1
        price_preds["lstm_daily"][t0:t1] = compounded

    # 只保留所有模型都有值、且标签有效的共同测试日，保证可比
    common = np.ones(n, dtype=bool)
    for arr in [*dir_probs.values(), fwd_1]:
        common &= np.isfinite(arr)
    for arr in [*price_preds.values(), fwd_h]:
        common &= np.isfinite(arr)
    idx = np.where(common)[0]
    if len(idx) < 20:
        raise ValueError(f"有效样本外预测过少：{len(idx)}")

    direction = {}
    for name, probs in dir_probs.items():
        metrics = binary_metrics(probs[idx], (fwd_1[idx] > 0).astype(np.float64))
        metrics.pop("calibration_bins", None)
        direction[name] = {**metrics, **verdict(metrics)}

    price = {}
    for name, preds in price_preds.items():
        metrics = _price_metrics(preds[idx], close, fwd_h, idx)
        price[name] = metrics

    dir_select = _direction_selection(direction)
    price_select = _price_selection(price)
    fwd_valid = fwd_h[np.isfinite(fwd_h)]
    q10, q90 = np.quantile(fwd_valid, [0.1, 0.9])

    # 以选中方向模型的概率做多空/多空仓回测（A 股按多头/空仓，含单边成本）
    strategy = _strategy_backtest(
        dir_probs[dir_select["model"]][idx], fwd_1[idx], cost_bps=cost_bps
    )

    report = {
        "symbol": symbol,
        "asof": str(features["date"].iloc[-1]),
        "data": {
            "bars_used": int(n),
            "start": str(features["date"].iloc[0]),
            "end": str(features["date"].iloc[-1]),
            "oos_samples": int(len(idx)),
            "oos_start": str(features["date"].iloc[idx[0]]),
            "oos_end": str(features["date"].iloc[idx[-1]]),
        },
        "config": {
            "horizon": int(horizon),
            "initial_train": int(initial_train),
            "fold_dates": int(fold_dates),
            "n_folds": int(len(fold_starts)),
            "seq_len": int(seq_len),
            "epochs": int(epochs),
            "cost_bps": float(cost_bps),
        },
        "direction": {
            "models": direction,
            "selected": dir_select["model"],
            "selected_accuracy": dir_select["accuracy"],
            "base_rate": round(float(np.mean(fwd_1[idx] > 0)), 4),
            "trailing_up_rate_60": round(float(np.mean(
                fwd_1[np.isfinite(fwd_1)][-60:] > 0
            )), 4),
            "verdict": direction[dir_select["model"]]["verdict"],
            "reasons": direction[dir_select["model"]]["reasons"],
        },
        "price": {
            "models": {k: _clean_metrics(v) for k, v in price.items()},
            "selected": price_select["model"],
            "selected_mae": price_select["mae"],
            "reasons": price_select["reasons"],
            "interval_80_returns": [round(float(q10), 6), round(float(q90), 6)],
        },
        "strategy": strategy,
        "credibility": direction[dir_select["model"]]["verdict"],
        "method_note": (
            "方向任务预测下一交易日涨跌；价格任务预测未来 horizon 日累计收益并从最新收盘还原。"
            "每折只用起点前数据拟合标准化与模型，训练/测试间留 horizon 天 purge gap。"
            "只有方向提升显著且 Brier skill>0、价格 MAE 显著优于随机游走时，才认为存在可用优势。"
        ),
    }
    return report


def _strategy_backtest(probs, fwd_1, cost_bps=5.0):
    """按方向概率做多/空仓（prob>=0.5 持仓），含换手成本；返回年化与风险指标。"""
    probs = np.asarray(probs, dtype=np.float64)
    rets = np.asarray(fwd_1, dtype=np.float64)
    position = (probs >= 0.5).astype(np.float64)
    turnover = np.abs(np.diff(np.r_[0.0, position]))
    strategy_ret = position * rets - turnover * cost_bps / 1e4
    equity = np.cumprod(1 + strategy_ret)
    peak = np.maximum.accumulate(equity)
    drawdown = equity / peak - 1
    std = float(np.std(strategy_ret))
    ann_sharpe = float(np.mean(strategy_ret) / std * np.sqrt(252)) if std > 0 else 0.0
    ann_return = float(equity[-1] ** (252 / max(len(equity), 1)) - 1)
    return {
        "n_days": int(len(rets)),
        "total_return": round(float(equity[-1] - 1), 4),
        "annualized_return": round(ann_return, 4),
        "annualized_sharpe": round(ann_sharpe, 3),
        "max_drawdown": round(float(drawdown.min()), 4),
        "exposure": round(float(position.mean()), 4),
        "win_rate": round(float(np.mean(strategy_ret[position > 0] > 0)), 4)
        if np.any(position > 0) else 0.0,
        "buy_hold_return": round(float(np.prod(1 + rets) - 1), 4),
        "cost_bps": float(cost_bps),
    }


def save_report(report, path):
    import json
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_report(path):
    import json
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
