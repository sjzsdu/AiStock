"""统一评估：方向准确率、Brier 概率校准、截面 Rank IC/ICIR 与 walk-forward 验证。

所有指标都在样本外计算；walk_forward_evaluate 每折只用该折起点之前的数据
训练与拟合标准化，并按 (label_date, symbol) 去重避免重复计数。
"""

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm, spearmanr

from ai_stocks.datas.panel import FEATURE_COLS, StandardScaler


def binary_metrics(prob, label, baseline_accuracy=None, min_gain_pp=1.0, alpha=0.05):
    """二分类方向指标：准确率、相对多数类基线的提升、Brier、AUC 与单侧显著性。

    prob 为「上涨 / 跑赢截面中位数」概率，label 为 0/1 真实结果。
    """
    prob = np.asarray(prob, dtype=np.float64).ravel()
    label = np.asarray(label, dtype=np.float64).ravel()
    valid = np.isfinite(prob) & np.isfinite(label)
    prob, label = prob[valid], label[valid]
    if len(label) == 0:
        raise ValueError("empty binary evaluation sample")
    pred = (prob >= 0.5).astype(np.float64)
    accuracy = float((pred == label).mean())
    prevalence = float(label.mean())
    # 无信息基线：始终预测多数类，准确率为 max(p, 1-p)
    baseline = max(prevalence, 1 - prevalence) if baseline_accuracy is None else float(baseline_accuracy)
    gain_pp = (accuracy - baseline) * 100
    brier = float(((prob - label) ** 2).mean())
    baseline_brier = baseline * (1 - baseline)
    brier_skill = 1 - brier / baseline_brier if baseline_brier > 0 else 0.0
    se = np.sqrt(baseline * (1 - baseline) / len(label))
    z = (accuracy - baseline) / se if se > 0 else 0.0
    p_value = float(1 - norm.cdf(z))
    pos, neg = prob[label == 1], prob[label == 0]
    if len(pos) and len(neg):
        auc = float(mannwhitneyu(pos, neg, alternative="greater").statistic / (len(pos) * len(neg)))
    else:
        auc = 0.5
    bins = []
    for lo, hi in [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]:
        mask = (prob >= lo) & (prob < hi if hi < 1.0 else prob <= hi)
        if mask.sum():
            bins.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": int(mask.sum()),
                         "mean_prob": round(float(prob[mask].mean()), 4),
                         "hit_rate": round(float(label[mask].mean()), 4)})
    return {
        "n_samples": int(len(label)),
        "accuracy": round(accuracy, 4),
        "baseline_accuracy": round(baseline, 4),
        "accuracy_gain_pp": round(gain_pp, 2),
        "brier": round(brier, 4),
        "brier_skill": round(brier_skill, 4),
        "auc": round(auc, 4),
        "z_score": round(float(z), 3),
        "p_value": round(p_value, 4),
        "calibration_bins": bins,
        "min_gain_pp": min_gain_pp,
        "alpha": alpha,
    }


def cross_section_metrics(scores, excess_fwd, meta_date, meta_sym, top_k=5):
    """按日期计算 Spearman 截面 Rank IC、ICIR 与 TopK 分层超额收益。"""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    excess_fwd = np.asarray(excess_fwd, dtype=np.float64).ravel()
    meta_date = np.asarray(meta_date)
    meta_sym = np.asarray(meta_sym)
    if not (len(scores) == len(excess_fwd) == len(meta_date) == len(meta_sym)):
        raise ValueError("score/excess/meta arrays must have the same length")
    ics, spreads, top_hits = [], [], []
    for date in np.unique(meta_date):
        mask = meta_date == date
        actual = excess_fwd[mask]
        valid = np.isfinite(actual)
        if valid.sum() < 3:
            continue
        s, a = scores[mask][valid], actual[valid]
        if np.std(s) > 1e-12:
            corr = spearmanr(s, a).statistic
            if np.isfinite(corr):
                ics.append(corr)
        order = np.argsort(-s)
        k = min(top_k, max(1, len(a) // 2))
        top, bot = a[order[:k]], a[order[-k:]]
        spreads.append(float(top.mean() - bot.mean()))
        top_hits.append(float((top > 0).mean()))
    if not ics:
        raise ValueError("no valid cross-section dates for IC")
    ics = np.asarray(ics)
    ic_mean, ic_std = float(ics.mean()), float(ics.std())
    return {
        "n_dates": int(len(ics)),
        "mean_rank_ic": round(ic_mean, 4),
        "ic_std": round(ic_std, 4),
        "icir": round(ic_mean / ic_std, 4) if ic_std > 0 else 0.0,
        "ic_t_stat": round(ic_mean / (ic_std / np.sqrt(len(ics))), 3) if ic_std > 0 else 0.0,
        "positive_ic_ratio": round(float((ics > 0).mean()), 4),
        "top_bottom_spread": round(float(np.mean(spreads)), 5),
        "top_k_hit_rate": round(float(np.mean(top_hits)), 4),
    }


def verdict(binary, cross=None, min_gain_pp=1.0, alpha=0.05, min_icir=0.2, strong_gain_pp=2.0):
    """给出明确的可用性结论与未达标原因，避免把噪声当 alpha。"""
    reasons = []
    gain = binary["accuracy_gain_pp"]
    if gain < min_gain_pp:
        reasons.append(f"方向准确率提升 {gain:.2f}pp < {min_gain_pp:.1f}pp")
    if binary["p_value"] > alpha:
        reasons.append(f"准确率显著性 p={binary['p_value']:.4f} > {alpha}")
    if binary["brier_skill"] <= 0:
        reasons.append(f"Brier skill={binary['brier_skill']:.4f} <= 0（概率未优于常数基线）")
    if cross is not None:
        if cross["mean_rank_ic"] <= 0:
            reasons.append(f"Rank IC={cross['mean_rank_ic']:.4f} <= 0")
        if cross["icir"] < min_icir:
            reasons.append(f"ICIR={cross['icir']:.4f} < {min_icir}")
        if cross["ic_t_stat"] < 1.96:
            reasons.append(f"IC t 统计量={cross['ic_t_stat']:.3f} < 1.96")
    strong = (gain >= strong_gain_pp and binary["p_value"] <= 0.01 and binary["brier_skill"] > 0
              and (cross is None or (cross["mean_rank_ic"] > 0 and cross["icir"] >= 0.3)))
    if not reasons:
        label = "usable_edge" if strong else "weak_edge"
    else:
        label = "no_edge"
    return {"verdict": label, "reasons": reasons}


class PanelSequence:
    """按全局日期构造面板序列，标准化只在每折训练起点之前拟合。"""

    def __init__(self, panel, feature_cols=None, sequence_length=20, horizon=5):
        panel = panel.copy()
        panel["date"] = pd.to_datetime(panel["date"]).dt.strftime("%Y-%m-%d")
        self.feature_cols = list(feature_cols or FEATURE_COLS)
        self.sequence_length = sequence_length
        self.horizon = horizon
        self.dates = np.sort(panel["date"].unique())
        self.symbols = np.sort(panel["symbol"].unique())
        n_dates, n_symbols, n_features = len(self.dates), len(self.symbols), len(self.feature_cols)
        date_idx = {d: i for i, d in enumerate(self.dates)}
        sym_idx = {s: i for i, s in enumerate(self.symbols)}
        rows = panel["date"].map(date_idx).to_numpy()
        cols = panel["symbol"].map(sym_idx).to_numpy()

        raw = np.zeros((n_dates, n_symbols, n_features), dtype=np.float32)
        missing = [c for c in self.feature_cols if c not in panel.columns]
        if missing:
            raise ValueError(f"missing feature columns in panel: {missing}")
        raw[rows, cols] = panel[self.feature_cols].to_numpy(dtype=np.float32)
        self.raw_features = raw
        self.label_array = np.full((n_dates, n_symbols), np.nan, dtype=np.float32)
        self.excess_fwd_array = np.full((n_dates, n_symbols), np.nan, dtype=np.float32)
        if "label" in panel.columns:
            self.label_array[rows, cols] = panel["label"].to_numpy(dtype=np.float32)
        if "excess_fwd" in panel.columns:
            self.excess_fwd_array[rows, cols] = panel["excess_fwd"].to_numpy(dtype=np.float32)
        self.n_seq = max(0, n_dates - sequence_length - horizon + 1)

    def sequences(self, start, end, scaler=None):
        """返回 [start, end) 的 (X, label_pct, binary_label, excess_fwd, meta_date, meta_sym)。"""
        n_symbols = len(self.symbols)
        features = self.raw_features if scaler is None else scaler.transform(
            self.raw_features.reshape(-1, len(self.feature_cols))
        ).reshape(self.raw_features.shape)
        X = np.stack([
            features[i : i + self.sequence_length].transpose(1, 0, 2)
            for i in range(start, end)
        ]).reshape(-1, self.sequence_length, len(self.feature_cols))
        label_dates = np.arange(start, end) + self.sequence_length - 1
        label = np.stack([self.label_array[d] for d in label_dates]).ravel()
        excess = np.stack([self.excess_fwd_array[d] for d in label_dates]).ravel()
        meta_date = np.repeat(label_dates, n_symbols)
        meta_sym = np.tile(np.arange(n_symbols), end - start)
        return X, label, (label >= 0.5).astype(np.float32), excess, meta_date, meta_sym


def walk_forward_evaluate(panel, feature_cols=None, sequence_length=20, horizon=5,
                          initial_train=60, fold_dates=40, epochs=12, lr=0.01,
                          weight_decay=0.01, head="linear", batch_size=64, seed=42,
                          objective="probability", early_stopping=True, patience=3,
                          top_k=5, max_folds=None):
    """滚动扩展窗口样本外评估：每折只用起点前数据训练与标准化，返回准确率、IC 与 verdict。"""
    import torch

    torch.backends.mkldnn.enabled = False
    from ai_stocks.moduls import ClassifierModule
    from ai_stocks.utils import set_seed

    set_seed(seed)
    seq_data = PanelSequence(panel, feature_cols, sequence_length, horizon)
    purge = sequence_length + horizon - 1
    if seq_data.n_seq < initial_train + 2 * fold_dates:
        raise ValueError("panel too short for walk-forward evaluation")
    collected = {}

    def _fit_one(X_tr, y_tr, n_features, fold_seed):
        torch.manual_seed(fold_seed)
        model = ClassifierModule(input_size=n_features, output_size=1, head=head)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = (torch.nn.BCEWithLogitsLoss() if objective == "probability"
                     else torch.nn.MSELoss())
        val_size = max(1, int(len(X_tr) * 0.2)) if early_stopping else 0
        X_fit, y_fit = X_tr[:-val_size], y_tr[:-val_size]
        X_val, y_val = X_tr[-val_size:], y_tr[-val_size:]
        fit_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.tensor(X_fit), torch.tensor(y_fit, dtype=torch.float32)),
            batch_size=batch_size, shuffle=False,
        )
        best_state, best_loss, bad = None, float("inf"), 0
        for _ in range(epochs):
            model.train()
            for xb, yb in fit_loader:
                optimizer.zero_grad()
                loss = criterion(model(xb).squeeze(1), yb)
                loss.backward()
                optimizer.step()
            if val_size:
                model.eval()
                with torch.no_grad():
                    pred = model(torch.tensor(X_val)).squeeze(1)
                    val_loss = float(criterion(pred, torch.tensor(y_val, dtype=torch.float32)).item())
                if val_loss < best_loss - 1e-5:
                    best_loss, bad = val_loss, 0
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= patience:
                        break
        if best_state is not None:
            model.load_state_dict(best_state)
        return model

    test_start = initial_train
    n_folds = 0
    while test_start + fold_dates <= seq_data.n_seq and (max_folds is None or n_folds < max_folds):
        train_end = test_start - purge
        if train_end <= 0:
            test_start += fold_dates
            continue
        scaler = StandardScaler().fit(seq_data.raw_features[:test_start].reshape(-1, len(seq_data.feature_cols)))
        X_tr, y_tr_pct, y_tr_bin, _, _, _ = seq_data.sequences(0, train_end, scaler)
        y_tr = y_tr_bin if objective == "probability" else y_tr_pct
        model = _fit_one(X_tr, y_tr, X_tr.shape[2], seed + n_folds)
        X_te, _, _, excess_te, date_te, sym_te = seq_data.sequences(
            test_start, test_start + fold_dates, scaler
        )
        model.eval()
        with torch.no_grad():
            raw = model(torch.tensor(X_te)).squeeze(1).numpy().astype(np.float64)
        scores = 1 / (1 + np.exp(-np.clip(raw, -30, 30))) if objective == "probability" else raw
        for d, s, sc, ex in zip(date_te, sym_te, scores, excess_te):
            collected.setdefault((int(d), int(s)), (sc, ex))
        test_start += fold_dates
        n_folds += 1
    if n_folds == 0:
        raise ValueError("no valid walk-forward folds")

    probs = np.array([v[0] for v in collected.values()])
    excess = np.array([v[1] for v in collected.values()])
    dates = np.array([k[0] for k in collected.keys()])
    syms = np.array([k[1] for k in collected.keys()])
    labels = (seq_data.label_array[dates, syms] >= 0.5).astype(np.float64)
    b_metrics = binary_metrics(probs, labels)
    c_metrics = cross_section_metrics(probs, excess, dates, syms, top_k=top_k)
    return {
        "n_folds": n_folds,
        "head": head,
        "objective": objective,
        "n_features": len(seq_data.feature_cols),
        "verdict": verdict(b_metrics, c_metrics)["verdict"],
        "verdict_reasons": verdict(b_metrics, c_metrics)["reasons"],
        **b_metrics,
        **c_metrics,
    }
