"""Unit-price target wrappers, GBDT estimators, and LOSO-weighted ensemble."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from .features import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, PREDICTORS

XGB_TUNED: dict[str, object] = dict(
    colsample_bytree=0.55,
    gamma=0.003,
    importance_type="gain",
    learning_rate=0.018,
    max_depth=6,
    min_child_weight=1,
    n_estimators=1200,
    n_jobs=4,
    objective="reg:squarederror",
    random_state=42,
    reg_alpha=0.03,
    reg_lambda=0.7,
    subsample=0.75,
    tree_method="hist",
)

LGB_TUNED: dict[str, object] = dict(
    n_estimators=1200,
    learning_rate=0.02,
    num_leaves=31,
    min_child_samples=5,
    subsample=0.75,
    subsample_freq=1,
    colsample_bytree=0.60,
    reg_alpha=0.1,
    reg_lambda=0.5,
    deterministic=True,
    force_col_wise=True,
    random_state=42,
    n_jobs=4,
    verbose=-1,
)

CAT_TUNED: dict[str, object] = dict(
    iterations=2000,
    learning_rate=0.030,
    depth=6,
    l2_leaf_reg=5.0,
    loss_function="MAE",
    thread_count=4,
)


def make_ohe_preprocess(
    numeric_cols: list[str] = NUMERIC_FEATURES,
    cat_cols: list[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Build a ColumnTransformer passing numeric/binary features and one-hot encoding categoricals."""
    return ColumnTransformer(
        [
            ("num", "passthrough", numeric_cols),
            ("binary", "passthrough", BINARY_FEATURES),
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


class CategoryFrameFormatter(BaseEstimator, TransformerMixin):
    """Format DataFrame with consistent training category levels for native LightGBM/XGBoost categoricals."""

    def __init__(
        self,
        cat_cols: tuple[str, ...] = tuple(CATEGORICAL_FEATURES),
        feature_order: tuple[str, ...] = tuple(PREDICTORS),
    ) -> None:
        self.cat_cols = cat_cols
        self.feature_order = feature_order

    def fit(self, X: pd.DataFrame, y=None) -> "CategoryFrameFormatter":
        self.categories_ = {col: pd.Index(X[col].astype(str).unique()) for col in self.cat_cols}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[list(self.feature_order)].copy()
        cat_set = set(self.cat_cols)
        for col in self.feature_order:
            if col in cat_set:
                series = out[col].astype(str)
                out[col] = pd.Categorical(
                    series.where(series.isin(self.categories_[col])),
                    categories=self.categories_[col],
                )
            else:
                out[col] = out[col].astype(float)
        return out


class NativeCatBoostRegressor(BaseEstimator, RegressorMixin):
    """Sklearn-clone-safe wrapper around CatBoostRegressor."""

    def __init__(
        self,
        iterations: int = 2000,
        learning_rate: float = 0.030,
        depth: int = 6,
        l2_leaf_reg: float = 5.0,
        loss_function: str = "MAE",
        random_seed: int = 42,
        thread_count: int = 4,
    ) -> None:
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.loss_function = loss_function
        self.random_seed = random_seed
        self.thread_count = thread_count

    def fit(self, X, y, sample_weight=None) -> "NativeCatBoostRegressor":
        self.model_ = CatBoostRegressor(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            loss_function=self.loss_function,
            random_seed=self.random_seed,
            thread_count=self.thread_count,
            allow_writing_files=False,
            verbose=False,
        )
        self.model_.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model_.predict(X)


class PricePerSquareMetreRegressor(BaseEstimator, RegressorMixin):
    """Fit log price per m² (times area at prediction) and blend 80/20 with a log-price model."""

    def __init__(
        self,
        regressor,
        area_column: str = "total_square",
        full_price_weight: float = 0.2,
        unit_weight_by_area: bool = False,
    ) -> None:
        self.regressor = regressor
        self.area_column = area_column
        self.full_price_weight = full_price_weight
        self.unit_weight_by_area = unit_weight_by_area

    def fit(self, X: pd.DataFrame, y) -> "PricePerSquareMetreRegressor":
        price = np.asarray(y, dtype=float)
        area = X[self.area_column].to_numpy(dtype=float)
        has_area = np.isfinite(area)
        if self.unit_weight_by_area and isinstance(self.regressor, Pipeline):
            last_step = self.regressor.steps[-1][0]
            self.per_m2_ = clone(self.regressor).fit(
                X[has_area],
                np.log(price[has_area] / area[has_area]),
                **{f"{last_step}__sample_weight": area[has_area]},
            )
        elif self.unit_weight_by_area:
            self.per_m2_ = clone(self.regressor).fit(
                X[has_area],
                np.log(price[has_area] / area[has_area]),
                sample_weight=area[has_area],
            )
        else:
            self.per_m2_ = clone(self.regressor).fit(
                X[has_area],
                np.log(price[has_area] / area[has_area]),
            )
        self.full_price_ = clone(self.regressor).fit(X, np.log1p(price))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        area = X[self.area_column].to_numpy(dtype=float)
        has_area = np.isfinite(area)
        price = np.maximum(np.expm1(self.full_price_.predict(X)).astype(float), 1.0)
        if has_area.any():
            per_m2_price = np.maximum(np.exp(self.per_m2_.predict(X[has_area])) * area[has_area], 1.0)
            weight = self.full_price_weight
            price[has_area] = np.exp((1 - weight) * np.log(per_m2_price) + weight * np.log(price[has_area]))
        return np.maximum(price, 1.0)


def make_component_estimators(seed: int = 42) -> list[PricePerSquareMetreRegressor]:
    """Instantiate the five diverse 42-feature estimators for one random seed."""
    xgb_ppm_ohe = PricePerSquareMetreRegressor(
        Pipeline(
            [
                ("preprocess", make_ohe_preprocess(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                ("model", XGBRegressor(**{**XGB_TUNED, "random_state": seed})),
            ]
        ),
        full_price_weight=0.20,
    )
    xgb_ppm_native = PricePerSquareMetreRegressor(
        Pipeline(
            [
                ("preprocess", CategoryFrameFormatter()),
                ("model", XGBRegressor(**{**XGB_TUNED, "enable_categorical": True, "random_state": seed})),
            ]
        ),
        full_price_weight=0.20,
    )
    xgb_ppm_areawt_l1 = PricePerSquareMetreRegressor(
        Pipeline(
            [
                ("preprocess", make_ohe_preprocess(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                ("model", XGBRegressor(**{**XGB_TUNED, "objective": "reg:absoluteerror", "random_state": seed})),
            ]
        ),
        full_price_weight=0.20,
        unit_weight_by_area=True,
    )
    lgb_ppm_l1_native = PricePerSquareMetreRegressor(
        Pipeline(
            [
                ("preprocess", CategoryFrameFormatter()),
                ("model", LGBMRegressor(objective="regression_l1", **{**LGB_TUNED, "random_state": seed})),
            ]
        ),
        full_price_weight=0.20,
    )
    cat_mae_ppm = PricePerSquareMetreRegressor(
        Pipeline(
            [
                ("preprocess", make_ohe_preprocess(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                ("model", NativeCatBoostRegressor(**{**CAT_TUNED, "random_seed": seed})),
            ]
        ),
        full_price_weight=0.20,
    )
    return [xgb_ppm_ohe, xgb_ppm_native, xgb_ppm_areawt_l1, lgb_ppm_l1_native, cat_mae_ppm]


class CombinedPriceEnsemble(BaseEstimator, RegressorMixin):
    """Weighted multi-algorithm ensemble averaged across random seeds."""

    def __init__(
        self,
        weights: tuple[float, ...] = (0.30, 0.25, 0.10, 0.15, 0.20),
        seeds: tuple[int, ...] = (42,),
    ) -> None:
        self.weights = weights
        self.seeds = seeds

    def fit(self, X: pd.DataFrame, y) -> "CombinedPriceEnsemble":
        self.seed_models_ = []
        for seed in self.seeds:
            fitted = [est.fit(X, y) for est in make_component_estimators(seed)]
            self.seed_models_.append(fitted)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        seed_preds = []
        for fitted_group in self.seed_models_:
            comp_preds = np.stack([est.predict(X) for est in fitted_group], axis=0)
            seed_preds.append(np.sum(np.asarray(self.weights, dtype=float)[:, None] * comp_preds, axis=0))
        return np.mean(seed_preds, axis=0)


def _fit_simplex_weights(comp_matrix: np.ndarray, y_true: np.ndarray, init_weights) -> np.ndarray:
    """Minimize GEL MAE over non-negative weights summing to 1."""
    k = comp_matrix.shape[0]
    w0 = np.asarray(init_weights, dtype=float)
    w0 = w0 / w0.sum()
    scale = max(float(np.mean(np.abs(y_true))), 1.0)

    def loss(w: np.ndarray) -> float:
        pred = np.dot(w, comp_matrix)
        return float(np.mean(np.abs(pred - y_true))) / scale

    best_w = w0
    best_loss = loss(w0)
    starts = [w0, np.full(k, 1.0 / k)] + [np.eye(k)[i] for i in range(k)]
    for start in starts:
        res = minimize(
            loss,
            start,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * k,
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
            options={"maxiter": 400, "ftol": 1e-9},
        )
        cand = np.clip(res.x, 0.0, 1.0)
        if cand.sum() > 0:
            cand /= cand.sum()
            cand_loss = loss(cand)
            if cand_loss < best_loss:
                best_loss = cand_loss
                best_w = cand
    return best_w


def optimize_ensemble_weights(
    comp_oof_list: list[np.ndarray],
    y_arr: np.ndarray,
    fallback_weights: tuple[float, ...] = (0.30, 0.25, 0.10, 0.15, 0.20),
):
    """Select simplex ensemble weights via leave-one-seed-out CV verification."""
    stacked = np.stack([np.asarray(o, dtype=float) for o in comp_oof_list], axis=0)
    _, n_seeds, n_rows = stacked.shape
    fallback = np.asarray(fallback_weights, dtype=float)
    fallback = fallback / fallback.sum()

    fallback_oof = np.tensordot(fallback, stacked, axes=(0, 0))
    fallback_mae = float(np.mean([mean_absolute_error(y_arr, fallback_oof[s]) for s in range(n_seeds)]))

    if n_seeds >= 2:
        loso_oof = np.zeros((n_seeds, n_rows), dtype=float)
        for s in range(n_seeds):
            train_seeds = [idx for idx in range(n_seeds) if idx != s]
            train_mat = stacked[:, train_seeds, :].reshape(len(comp_oof_list), -1)
            train_y = np.tile(y_arr, len(train_seeds))
            w_s = _fit_simplex_weights(train_mat, train_y, fallback)
            loso_oof[s] = np.dot(w_s, stacked[:, s, :])
        loso_mae = float(np.mean([mean_absolute_error(y_arr, loso_oof[s]) for s in range(n_seeds)]))
    else:
        loso_oof = fallback_oof
        loso_mae = fallback_mae

    if loso_mae < fallback_mae:
        full_mat = stacked.reshape(len(comp_oof_list), -1)
        full_y = np.tile(y_arr, n_seeds)
        final_w = _fit_simplex_weights(full_mat, full_y, fallback)
        return tuple(float(x) for x in np.round(final_w, 6)), loso_oof, True
    return tuple(float(x) for x in fallback), fallback_oof, False
