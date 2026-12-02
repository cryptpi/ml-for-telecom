"""
surrogates.py — Unified ML Surrogate Registry & Paper 04-Style Benchmarking.

Implements the leak-free Pipeline pattern from Chapter 02 (Section A5):
  - Every scale-sensitive regressor (KNN, SVR, MLP) bundles `StandardScaler()`
    inside a scikit-learn `Pipeline` so test statistics never leak during SAEA rounds.
  - Supports both single-target (PSLL only) and dual-target ([PSLL, HPBW]) regression
    via `MultiOutputRegressor`, keeping a uniform `.fit(X, Y)` / `.predict(X)` contract.
  - Dynamically registers `XGBRegressor` and `CatBoostRegressor` (Paper 04's winner)
    when installed, while running cleanly out-of-the-box with scikit-learn alone.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


class DualTargetSurrogate(BaseEstimator, RegressorMixin):
    """
    Thin wrapper that exposes a uniform `.fit(X, Y)` / `.predict(X)` interface
    for both 1D targets (N,) and 2D multi-KPI targets (N, K) such as [PSLL, HPBW].
    """

    def __init__(self, base_estimator: BaseEstimator) -> None:
        self.base_estimator = base_estimator
        self.model_: Any = None
        self.is_multioutput_: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DualTargetSurrogate":
        y_arr = np.asarray(y, dtype=float)
        if y_arr.ndim == 2 and y_arr.shape[1] > 1:
            self.is_multioutput_ = True
            self.model_ = MultiOutputRegressor(clone(self.base_estimator))
            self.model_.fit(X, y_arr)
        else:
            self.is_multioutput_ = False
            self.model_ = clone(self.base_estimator)
            self.model_.fit(X, y_arr.ravel())
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model_.predict(np.atleast_2d(X)), dtype=float)


def build_registry(random_state: int = 42, include_optional: bool = True) -> Dict[str, DualTargetSurrogate]:
    """
    Build the benchmark registry of antenna surrogate models (mirroring Paper 04 Table 3).
    """
    registry: Dict[str, BaseEstimator] = {
        "DecisionTree": DecisionTreeRegressor(random_state=random_state),
        "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=7, weights="distance")),
        "SVR_RBF": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=30.0, epsilon=0.10, gamma="scale")),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, random_state=random_state, n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=200, random_state=random_state, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=250, max_depth=4, learning_rate=0.06, random_state=random_state
        ),
        "MLP_ANN": make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                alpha=1e-3,
                max_iter=600,
                early_stopping=True,
                n_iter_no_change=20,
                random_state=random_state,
            ),
        ),
    }

    if include_optional:
        try:
            from xgboost import XGBRegressor  # type: ignore

            registry["XGBoost"] = XGBRegressor(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.9,
                random_state=random_state,
                n_jobs=-1,
                verbosity=0,
            )
        except ImportError:
            pass

        try:
            from catboost import CatBoostRegressor  # type: ignore

            registry["CatBoost"] = CatBoostRegressor(
                iterations=500,
                depth=6,
                learning_rate=0.05,
                random_seed=random_state,
                verbose=0,
            )
        except ImportError:
            pass

    return {name: DualTargetSurrogate(est) for name, est in registry.items()}


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true), 1e-6)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def benchmark_and_select(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    random_state: int = 42,
    registry: Dict[str, DualTargetSurrogate] | None = None,
) -> Tuple[str, DualTargetSurrogate, pd.DataFrame]:
    """
    Train, time, and evaluate all registered surrogates on the exact same 80/20 split.

    Metrics match Paper 04 (Table 3): R2, MSE, MAE, MAPE, Fit Time (s), Pred Time (s)
    evaluated on the primary target (PSLL in dB), plus HPBW R2/MAE when multi-output.

    Returns
    -------
    best_name : str
    best_model : DualTargetSurrogate
    bench_df : DataFrame sorted by descending PSLL R2
    """
    models = registry if registry is not None else build_registry(random_state=random_state)

    rows: List[Dict[str, Any]] = []
    fitted: Dict[str, DualTargetSurrogate] = {}

    y_te_arr = np.asarray(y_te, dtype=float)
    is_multi = y_te_arr.ndim == 2 and y_te_arr.shape[1] >= 2

    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        y_hat = model.predict(X_te)
        pred_s = time.perf_counter() - t0

        if is_multi:
            y_psll_true, y_psll_hat = y_te_arr[:, 0], y_hat[:, 0]
            y_hpbw_true, y_hpbw_hat = y_te_arr[:, 1], y_hat[:, 1]
            hpbw_r2 = float(r2_score(y_hpbw_true, y_hpbw_hat))
            hpbw_mae = float(mean_absolute_error(y_hpbw_true, y_hpbw_hat))
        else:
            y_psll_true, y_psll_hat = y_te_arr.ravel(), y_hat.ravel()
            hpbw_r2 = np.nan
            hpbw_mae = np.nan

        psll_r2 = float(r2_score(y_psll_true, y_psll_hat))
        psll_mse = float(mean_squared_error(y_psll_true, y_psll_hat))
        psll_mae = float(mean_absolute_error(y_psll_true, y_psll_hat))
        psll_mape = _safe_mape(y_psll_true, y_psll_hat)

        rows.append(
            {
                "Model": name,
                "PSLL_R2": psll_r2,
                "PSLL_MSE": psll_mse,
                "PSLL_MAE_dB": psll_mae,
                "PSLL_MAPE_pct": psll_mape,
                "HPBW_R2": hpbw_r2,
                "HPBW_MAE_deg": hpbw_mae,
                "Fit_Time_s": fit_s,
                "Pred_Time_s": pred_s,
            }
        )
        fitted[name] = model

    bench_df = pd.DataFrame(rows).sort_values("PSLL_R2", ascending=False).reset_index(drop=True)
    best_name = str(bench_df.loc[0, "Model"])
    best_model = fitted[best_name]
    return best_name, best_model, bench_df
