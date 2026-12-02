"""
infill_loop.py — Closed-Loop SAEA Controller & Rule-of-2 Failure-Mode Audit.

Implements the 6-stage Surrogate-Assisted Evolutionary Algorithm (SAEA) loop from
Chapter 02 (Sections A2 & A5):
  1. Space-filling initial DoE (LHS)
  2. Authoritative ground-truth physics evaluation
  3. Leak-free 80/20 split & multi-model surrogate benchmarking
  4. Fast constrained GA / PSO global search on winning surrogate
  5. Mandatory Infill Verification Gate (re-evaluate top-k diverse elites in exact AF(theta))
  6. Stop if mean infill residual |y_hat - y_true| < tol_db; else augment dataset & retrain

Also provides `run_exploitation_trap_demo()` to concretely demonstrate Chapter 02's
"Rule of 2" Surrogate Exploitation Trap (sparse dataset + unconstrained optimizer +
no EM infill verification).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .dataset import append_samples, pack_targets, sample_lhs, split_80_20
from .optimizer import OptimizationResult, run_ga, run_pso, select_diverse_elites
from .simulator import LinearArraySimulator
from .surrogates import DualTargetSurrogate, benchmark_and_select


@dataclass
class SAEAResult:
    """Structured output of a closed-loop SAEA optimization run."""

    X_all: np.ndarray
    Y_all: np.ndarray
    best_x: np.ndarray
    best_true_kpi: Dict[str, float]
    best_pred_psll: float
    best_pred_hpbw: float
    final_surrogate_name: str
    final_surrogate: DualTargetSurrogate
    initial_benchmark: pd.DataFrame
    final_benchmark: pd.DataFrame
    history_df: pd.DataFrame
    total_true_evals: int
    total_surrogate_evals: int
    simulation_reduction_factor: float


def _pick_best_verified(
    X: np.ndarray, Y: np.ndarray, hpbw_max: float
) -> Tuple[np.ndarray, float, float]:
    """Return best verified feasible design (or lowest-violation fallback)."""
    feasible = Y[:, 1] <= hpbw_max
    if np.any(feasible):
        feas_idx = np.where(feasible)[0]
        best_i = int(feas_idx[np.argmin(Y[feas_idx, 0])])
    else:
        scores = Y[:, 0] + 25.0 * np.maximum(0.0, Y[:, 1] - hpbw_max) ** 2
        best_i = int(np.argmin(scores))
    return X[best_i].copy(), float(Y[best_i, 0]), float(Y[best_i, 1])


def run_saea(
    simulator: LinearArraySimulator,
    n_init: int = 600,
    max_rounds: int = 6,
    min_rounds: int = 3,
    k_infill: int = 5,
    tol_db: float = 0.25,
    hpbw_max: float = 11.0,
    optimizer_type: str = "pso",
    pop_size: int = 60,
    n_iters: int = 150,
    seed: int = 42,
    initial_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    verbose: bool = True,
) -> SAEAResult:
    """
    Execute the closed-loop Surrogate-Assisted Evolutionary Algorithm (SAEA).
    """
    bounds = simulator.spec.bounds
    simulator.reset_counter()

    if initial_data is not None:
        X = np.array(initial_data[0], dtype=float, copy=True)
        Y = np.array(initial_data[1], dtype=float, copy=True)
        n_init_evals = len(X)
    else:
        X = sample_lhs(bounds, n_samples=n_init, seed=seed)
        Y = pack_targets(simulator.evaluate(X))
        n_init_evals = len(X)

    total_surrogate_evals = 0
    history_rows: List[Dict[str, Any]] = []
    initial_bench: Optional[pd.DataFrame] = None
    final_bench: Optional[pd.DataFrame] = None
    surrogate: Optional[DualTargetSurrogate] = None
    surrogate_name = ""

    for r in range(1, max_rounds + 1):
        # 1. Fresh leak-free 80/20 split on every round
        X_tr, X_te, Y_tr, Y_te = split_80_20(X, Y, test_size=0.20, seed=seed + r)

        # 2. Benchmark & select best surrogate (scaling encapsulated inside Pipeline)
        surrogate_name, surrogate, bench_df = benchmark_and_select(
            X_tr, X_te, Y_tr, Y_te, random_state=seed + r
        )
        if initial_bench is None:
            initial_bench = bench_df.copy()
        final_bench = bench_df.copy()

        # Refit winning model on ALL verified data before global optimization
        surrogate.fit(X, Y)

        # 3. Global constrained search ON SURROGATE (milliseconds)
        if optimizer_type.lower() == "pso":
            opt_res: OptimizationResult = run_pso(
                predict_fn=surrogate.predict,
                bounds=bounds,
                hpbw_max=hpbw_max,
                pop_size=pop_size,
                n_iters=n_iters,
                clamp_bounds=True,
                seed=seed + 100 * r,
            )
        elif optimizer_type.lower() == "ga":
            opt_res = run_ga(
                predict_fn=surrogate.predict,
                bounds=bounds,
                hpbw_max=hpbw_max,
                pop_size=pop_size,
                n_gens=n_iters,
                seed=seed + 100 * r,
            )
        else:
            raise ValueError(f"Unsupported optimizer_type '{optimizer_type}'. Use 'pso' or 'ga'.")

        total_surrogate_evals += opt_res.n_surrogate_evals

        # 4. Select top-k diverse elite candidates
        elite_X, elite_pred_psll, elite_pred_hpbw = select_diverse_elites(
            opt_res.ranked_X,
            opt_res.ranked_pred_psll,
            opt_res.ranked_pred_hpbw,
            bounds=bounds,
            k=k_infill,
        )

        # 5. Mandatory Infill Verification Gate on authoritative AF(theta) simulator
        true_dict = simulator.evaluate(elite_X)
        elite_true_Y = pack_targets(true_dict)

        psll_err = float(np.mean(np.abs(elite_pred_psll - elite_true_Y[:, 0])))
        hpbw_err = float(np.mean(np.abs(elite_pred_hpbw - elite_true_Y[:, 1])))
        top1_pred_psll = float(elite_pred_psll[0])
        top1_true_psll = float(elite_true_Y[0, 0])

        # 6. Augment dataset with verified points
        X, Y = append_samples(X, Y, elite_X, elite_true_Y)
        _, best_true_psll, best_true_hpbw = _pick_best_verified(X, Y, hpbw_max)

        row = {
            "round": r,
            "optimizer": optimizer_type.upper(),
            "surrogate": surrogate_name,
            "dataset_size": len(X),
            "test_psll_r2": float(bench_df.loc[0, "PSLL_R2"]),
            "infill_psll_mae_dB": psll_err,
            "infill_hpbw_mae_deg": hpbw_err,
            "top1_pred_psll_dB": top1_pred_psll,
            "top1_true_psll_dB": top1_true_psll,
            "best_verified_psll_dB": best_true_psll,
            "best_verified_hpbw_deg": best_true_hpbw,
        }
        history_rows.append(row)

        if verbose:
            print(
                f"  [SAEA-{optimizer_type.upper()} | Round {r}/{max_rounds}] "
                f"Model={surrogate_name:<16s} | N={len(X):4d} | "
                f"Infill MAE={psll_err:5.2f} dB | "
                f"Top1 Pred={top1_pred_psll:6.2f} vs True={top1_true_psll:6.2f} dB | "
                f"Best Feasible={best_true_psll:6.2f} dB (HPBW={best_true_hpbw:5.2f} deg)"
            )

        if r >= min_rounds and psll_err < tol_db:
            if verbose:
                print(f"  -> Converged at round {r}: infill error {psll_err:.3f} dB < {tol_db:.2f} dB.")
            break

    assert surrogate is not None and initial_bench is not None and final_bench is not None

    # Final refit on all verified samples and final audit
    surrogate.fit(X, Y)
    best_x, _, _ = _pick_best_verified(X, Y, hpbw_max)
    best_true_kpi = simulator.evaluate_single(best_x, count=False)
    best_pred = surrogate.predict(best_x.reshape(1, -1))[0]

    total_true_evals = n_init_evals + (len(X) - n_init_evals)
    reduction_factor = total_surrogate_evals / max(total_true_evals, 1)

    return SAEAResult(
        X_all=X,
        Y_all=Y,
        best_x=best_x,
        best_true_kpi=best_true_kpi,
        best_pred_psll=float(best_pred[0]),
        best_pred_hpbw=float(best_pred[1]),
        final_surrogate_name=surrogate_name,
        final_surrogate=surrogate,
        initial_benchmark=initial_bench,
        final_benchmark=final_bench,
        history_df=pd.DataFrame(history_rows),
        total_true_evals=total_true_evals,
        total_surrogate_evals=total_surrogate_evals,
        simulation_reduction_factor=reduction_factor,
    )


def run_exploitation_trap_demo(
    simulator: LinearArraySimulator,
    hpbw_max: float = 11.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Reproduce Chapter 02's "Rule of 2" Surrogate Exploitation Trap:
      1) Sparse, biased training set (only 40 samples in a narrow sub-box),
      2) Unconstrained global optimizer (`clamp_bounds=False`, extrapolating OOD),
      3) No EM infill verification during search.

    Returns a dictionary comparing the hallucinated surrogate prediction against
    the authoritative AF(theta) physics check.
    """
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    bounds = simulator.spec.bounds
    # Intentionally narrow/biased sub-box with sparse N=40 samples
    biased_lo = bounds[:, 0] + 0.25 * (bounds[:, 1] - bounds[:, 0])
    biased_hi = bounds[:, 1]
    biased_bounds = np.column_stack([biased_lo, biased_hi])

    X_sparse = sample_lhs(biased_bounds, n_samples=40, seed=seed)
    Y_sparse = pack_targets(simulator.evaluate(X_sparse, count=False))

    # Smooth MLP extrapolates aggressively outside training domain when unconstrained
    naive_surrogate = DualTargetSurrogate(
        make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(64, 64),
                activation="relu",
                max_iter=800,
                random_state=seed,
            ),
        )
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        naive_surrogate.fit(X_sparse, Y_sparse)

    trap_opt = run_pso(
        predict_fn=naive_surrogate.predict,
        bounds=bounds,
        hpbw_max=hpbw_max,
        pop_size=60,
        n_iters=120,
        clamp_bounds=False,  # Deliberately break the hard-bounds safeguard!
        seed=seed + 7,
    )

    hallucinated_x = trap_opt.best_x
    hallucinated_psll = trap_opt.best_pred_psll
    hallucinated_hpbw = trap_opt.best_pred_hpbw

    # Post-hoc authoritative physics audit exposes the hallucination
    true_kpi = simulator.evaluate_single(hallucinated_x, count=False)
    gap_db = abs(hallucinated_psll - true_kpi["psll_db"])

    return {
        "x_trap": hallucinated_x,
        "pred_psll_db": hallucinated_psll,
        "pred_hpbw_deg": hallucinated_hpbw,
        "true_psll_db": true_kpi["psll_db"],
        "true_hpbw_deg": true_kpi["hpbw_deg"],
        "true_directivity_dbi": true_kpi["directivity_dbi"],
        "hallucination_gap_db": gap_db,
        "out_of_bounds_dims": int(
            np.sum((hallucinated_x < bounds[:, 0]) | (hallucinated_x > bounds[:, 1]))
        ),
    }
