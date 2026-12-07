"""Post-processing: CV-gated tail calibration, exact-copy grouping, and 4-tier repost adjustment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import mean_absolute_error

RAW_FIELDS: list[str] = [
    "balcony_area",
    "balcony_count",
    "bedrooms",
    "ceiling_height",
    "district_id",
    "floor_current",
    "floor_total",
    "is_addaptived",
    "is_mansard",
    "loggia_area",
    "prop_status_name",
    "rooms",
    "toilet",
    "total_square",
    "veranda_area",
]

REPOST_NUMERIC_COLS: tuple[str, ...] = (
    "district_id",
    "total_square",
    "rooms",
    "bedrooms",
    "toilets",
    "floor_current",
    "floor_total",
)
REPOST_CAT_COLS: tuple[str, ...] = ("condition", "property_status")

REPOST_RULES: list[tuple[list[str], float]] = [
    (
        [
            "district_id",
            "total_square",
            "rooms",
            "bedrooms",
            "toilets",
            "floor_current",
            "floor_total",
            "condition",
            "property_status",
        ],
        0.95,
    ),
    (["district_id", "total_square", "floor_current", "floor_total", "condition"], 0.85),
    (["district_id", "total_square", "rooms", "bedrooms", "toilets", "floor_current", "floor_total"], 0.50),
    (["district_id", "total_square", "floor_current", "floor_total"], 0.35),
]


def exact_copy_key(frame: pd.DataFrame) -> pd.Series:
    """Build exact-copy group keys across 15 structural fields + sorted amenity param IDs."""
    fields = pd.Series(
        ["|".join(map(str, row)) for row in frame[RAW_FIELDS].itertuples(index=False)],
        index=frame.index,
    )
    amenities = frame["params"].map(
        lambda v: ",".join(sorted(str(e.get("param_id")) for e in v if isinstance(e, dict)))
        if isinstance(v, list)
        else ""
    )
    return fields + "#" + amenities


def apply_tail_calibrator(preds, alpha: float, beta: float) -> np.ndarray:
    """Apply log-power tail calibration exp(alpha + beta * log(y_hat))."""
    log_p = np.log(np.maximum(np.asarray(preds, dtype=float), 1.0))
    return np.maximum(np.exp(float(alpha) + float(beta) * log_p), 1.0)


def fit_tail_calibrator(preds, y_true) -> tuple[float, float]:
    """Fit (alpha, beta) minimizing GEL MAE within safe bounds; fallback to identity if no gain."""
    preds = np.maximum(np.asarray(preds, dtype=float), 1.0)
    y_true = np.asarray(y_true, dtype=float)
    log_p = np.log(preds)
    best_params = (0.0, 1.0)
    best_mae = float(np.mean(np.abs(preds - y_true)))

    def loss(params):
        a = min(max(float(params[0]), -0.5), 0.5)
        b = min(max(float(params[1]), 0.95), 1.15)
        return float(np.mean(np.abs(np.exp(a + b * log_p) - y_true)))

    for init in [(0.0, 1.0), (-0.15, 1.015), (-0.35, 1.03)]:
        for method in ("L-BFGS-B", "Nelder-Mead"):
            kwargs = {"bounds": [(-0.5, 0.5), (0.95, 1.15)]} if method == "L-BFGS-B" else {}
            res = minimize(loss, init, method=method, **kwargs)
            a = float(min(max(res.x[0], -0.5), 0.5))
            b = float(min(max(res.x[1], 0.95), 1.15))
            cand_mae = float(np.mean(np.abs(apply_tail_calibrator(preds, a, b) - y_true)))
            if cand_mae < best_mae - 1e-6:
                best_mae = cand_mae
                best_params = (a, b)
    return best_params


def cv_tail_calibrate(oofs, y_arr):
    """Out-of-seed CV gate for log-power tail calibration."""
    oofs = np.asarray(oofs, dtype=float)
    n_seeds, _ = oofs.shape
    raw_mae = float(np.mean([mean_absolute_error(y_arr, oofs[s]) for s in range(n_seeds)]))

    if n_seeds >= 2:
        cal_oof = np.zeros_like(oofs)
        for s in range(n_seeds):
            train_seeds = [idx for idx in range(n_seeds) if idx != s]
            a_s, b_s = fit_tail_calibrator(oofs[train_seeds].ravel(), np.tile(y_arr, len(train_seeds)))
            cal_oof[s] = apply_tail_calibrator(oofs[s], a_s, b_s)
        cal_mae = float(np.mean([mean_absolute_error(y_arr, cal_oof[s]) for s in range(n_seeds)]))
    else:
        a0, b0 = fit_tail_calibrator(oofs[0], y_arr)
        cal_oof = apply_tail_calibrator(oofs, a0, b0)
        cal_mae = float(mean_absolute_error(y_arr, cal_oof[0]))

    if cal_mae < raw_mae - 1e-3:
        alpha, beta = fit_tail_calibrator(oofs.ravel(), np.tile(y_arr, n_seeds))
        return cal_oof, (float(alpha), float(beta)), True
    return oofs.copy(), (0.0, 1.0), False


def make_repost_frame(raw_frame: pd.DataFrame, clean_frame: pd.DataFrame) -> pd.DataFrame:
    """Build a cleaned repost-matching table using repaired areas/floors, district_id, and condition."""
    out = pd.DataFrame(index=clean_frame.index)
    dist_id = pd.to_numeric(raw_frame["district_id"], errors="coerce").astype(float)
    out["district_id"] = dist_id.where(np.isfinite(dist_id) & dist_id.gt(0))
    for col in ("total_square", "rooms", "bedrooms", "toilets", "floor_current", "floor_total"):
        out[col] = pd.to_numeric(clean_frame[col], errors="coerce").astype(float)
    for col in REPOST_CAT_COLS:
        vals = clean_frame[col].astype("string").str.strip()
        out[col] = vals.mask(vals.isna() | vals.eq("") | vals.eq("Unknown"))
    return out


def repost_key(frame: pd.DataFrame, columns: list[str]) -> tuple[pd.Series, np.ndarray]:
    """Build composite match keys while excluding any row with missing or Unknown key columns."""
    valid = frame[columns].notna().all(axis=1).to_numpy(dtype=bool)
    keys = pd.Series(pd.NA, index=frame.index, dtype="object")
    if not valid.any():
        return keys, valid
    sub = frame.loc[valid, columns]
    parts = [
        sub[col].astype(float).round(4).map(lambda v: f"{v:.4f}")
        if col in REPOST_NUMERIC_COLS
        else sub[col].astype(str)
        for col in columns
    ]
    joined = parts[0]
    for p in parts[1:]:
        joined = joined + "|" + p
    keys.loc[valid] = joined
    return keys, valid


def repost_adjust(
    predictions,
    known_rep: pd.DataFrame,
    known_prices,
    new_rep: pd.DataFrame,
    rules: list[tuple[list[str], float]] | None = None,
    return_stats: bool = False,
):
    """Shrink predictions toward median log asking price of verified cleaned-feature repost matches."""
    rules = REPOST_RULES if rules is None else rules
    adjusted = np.log(np.maximum(np.asarray(predictions, dtype=float), 1.0))
    log_known = np.log(np.maximum(np.asarray(known_prices, dtype=float), 1.0))
    done = np.zeros(len(adjusted), dtype=bool)
    tier_counts = []

    for columns, weight in rules:
        if weight <= 0:
            tier_counts.append(0)
            continue
        known_keys, known_valid = repost_key(known_rep, columns)
        new_keys, new_valid = repost_key(new_rep, columns)
        if not (known_valid.any() and new_valid.any()):
            tier_counts.append(0)
            continue
        median_price = (
            pd.Series(log_known[known_valid]).groupby(known_keys[known_valid].to_numpy()).median()
        )
        match = np.full(len(adjusted), np.nan, dtype=float)
        match[new_valid] = new_keys[new_valid].map(median_price).to_numpy(dtype=float)
        use = np.isfinite(match) & new_valid & ~done
        adjusted[use] = (1.0 - float(weight)) * adjusted[use] + float(weight) * match[use]
        done |= use
        tier_counts.append(int(use.sum()))

    result = np.maximum(np.exp(adjusted), 1.0)
    if return_stats:
        return result, {"tier_matches": tier_counts, "total_matches": int(done.sum())}
    return result


def tune_repost_weights(oofs, rep_train: pd.DataFrame, y_arr, folds_by_seed):
    """Leave-one-seed-out CV selection of 4-tier shrinkage weights strictly < 1.0."""
    oofs = np.asarray(oofs, dtype=float)
    n_seeds, n_rows = oofs.shape
    log_y = np.log(np.maximum(np.asarray(y_arr, dtype=float), 1.0))
    tier_cols = [cols for cols, _ in REPOST_RULES]

    tier_matches = np.full((len(tier_cols), n_seeds, n_rows), np.nan, dtype=float)
    for t_idx, cols in enumerate(tier_cols):
        keys_all, valid_all = repost_key(rep_train, cols)
        for s_idx, splits in enumerate(folds_by_seed):
            for fit_rows, val_rows in splits:
                fit_valid = valid_all[fit_rows]
                val_valid = valid_all[val_rows]
                if not (fit_valid.any() and val_valid.any()):
                    continue
                med = (
                    pd.Series(log_y[fit_rows][fit_valid])
                    .groupby(keys_all.iloc[fit_rows][fit_valid].to_numpy())
                    .median()
                )
                mapped = keys_all.iloc[val_rows][val_valid].map(med).to_numpy(dtype=float)
                target_slice = tier_matches[t_idx, s_idx, val_rows]
                target_slice[val_valid] = mapped
                tier_matches[t_idx, s_idx, val_rows] = target_slice

    masks = []
    prior = np.zeros((n_seeds, n_rows), dtype=bool)
    for t_idx in range(len(tier_cols)):
        m = ~prior & np.isfinite(tier_matches[t_idx])
        masks.append(m)
        prior |= m
    log_base = np.log(np.maximum(oofs, 1.0))

    candidates = [
        (w1, w2, w3, w4)
        for w1 in (0.70, 0.85, 0.92, 0.95)
        for w2 in (0.50, 0.70, 0.85)
        for w3 in (0.30, 0.50, 0.65)
        for w4 in (0.00, 0.20, 0.35)
        if w1 >= w2 >= w3 >= w4
    ]

    def eval_weights(seed_indices, ws):
        adj = log_base[seed_indices].copy()
        for t_idx, w in enumerate(ws):
            if w > 0:
                ms = masks[t_idx][seed_indices]
                adj[ms] = (1.0 - w) * adj[ms] + w * tier_matches[t_idx][seed_indices][ms]
        return float(np.mean(np.abs(np.exp(adj) - y_arr[None, :])))

    loso_oof = np.zeros_like(oofs)
    if n_seeds >= 2:
        for s in range(n_seeds):
            tr_seeds = [idx for idx in range(n_seeds) if idx != s]
            best_w = min(candidates, key=lambda ws: eval_weights(tr_seeds, ws))
            adj = log_base[s].copy()
            for t_idx, w in enumerate(best_w):
                ms = masks[t_idx][s]
                if w > 0 and ms.any():
                    adj[ms] = (1.0 - w) * adj[ms] + w * tier_matches[t_idx, s, ms]
            loso_oof[s] = np.exp(adj)
    else:
        best_w = min(candidates, key=lambda ws: eval_weights([0], ws))
        loso_oof[0] = repost_adjust(
            oofs[0], rep_train, y_arr, rep_train, rules=list(zip(tier_cols, best_w))
        )

    final_w = min(candidates, key=lambda ws: eval_weights(list(range(n_seeds)), ws))
    tuned_rules = [(cols, float(w)) for cols, w in zip(tier_cols, final_w)]
    return tuned_rules, loso_oof
