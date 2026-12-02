"""
optimizer.py — Constrained PSO, Genetic Algorithm (GA), and Pareto Front Search.

All optimizers interact strictly with an abstract `predict_fn(X)` callable returning
shape (N, 2) predictions `[psll_db, hpbw_deg]` (or shape (N,) if single-target),
matching the decoupled software contract in Chapter 02 (Section A5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np


@dataclass
class OptimizationResult:
    """Container returned by constrained global surrogate optimizers."""

    best_x: np.ndarray
    best_pred_psll: float
    best_pred_hpbw: float
    ranked_X: np.ndarray
    ranked_pred_psll: np.ndarray
    ranked_pred_hpbw: np.ndarray
    ranked_scores: np.ndarray
    convergence: np.ndarray
    n_surrogate_evals: int


def _evaluate_penalized(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    hpbw_max: float,
    penalty_weight: float = 25.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate surrogate predictions and apply a smooth quadratic HPBW constraint penalty:
        J(x) = PSLL_hat(x) + penalty_weight * max(0, HPBW_hat(x) - hpbw_max)^2
    """
    preds = np.asarray(predict_fn(X), dtype=float)
    if preds.ndim == 2 and preds.shape[1] >= 2:
        psll = preds[:, 0]
        hpbw = preds[:, 1]
    else:
        psll = preds.ravel()
        hpbw = np.zeros_like(psll)

    violation = np.maximum(0.0, hpbw - hpbw_max)
    score = psll + penalty_weight * (violation ** 2) + 2.0 * violation
    return score, psll, hpbw


def select_diverse_elites(
    ranked_X: np.ndarray,
    ranked_pred_psll: np.ndarray,
    ranked_pred_hpbw: np.ndarray,
    bounds: np.ndarray,
    k: int = 5,
    min_norm_dist: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Select top-k candidates with a minimum normalized spacing filter so SAEA infill
    rounds verify diverse high-performing basins rather than near-duplicate particles.
    """
    bounds = np.asarray(bounds, dtype=float)
    span = np.maximum(bounds[:, 1] - bounds[:, 0], 1e-12)
    X_norm = (ranked_X - bounds[:, 0]) / span

    chosen_idx: List[int] = []
    for i in range(len(ranked_X)):
        if len(chosen_idx) == 0:
            chosen_idx.append(i)
        else:
            dists = np.linalg.norm(X_norm[chosen_idx] - X_norm[i], axis=1)
            if np.all(dists >= min_norm_dist):
                chosen_idx.append(i)
        if len(chosen_idx) >= k:
            break

    # Fallback: top up with next-best candidates if diversity filter was too strict
    for i in range(len(ranked_X)):
        if len(chosen_idx) >= k:
            break
        if i not in chosen_idx:
            chosen_idx.append(i)

    idx = np.array(chosen_idx, dtype=int)
    return ranked_X[idx], ranked_pred_psll[idx], ranked_pred_hpbw[idx]


def run_pso(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    bounds: np.ndarray,
    hpbw_max: float = 11.0,
    pop_size: int = 60,
    n_iters: int = 150,
    penalty_weight: float = 25.0,
    w_start: float = 0.80,
    w_end: float = 0.40,
    c1: float = 1.6,
    c2: float = 1.6,
    clamp_bounds: bool = True,
    seed: int = 42,
) -> OptimizationResult:
    """
    Vectorized Constrained Particle Swarm Optimization (PSO) on a fast surrogate.

    Setting `clamp_bounds=False` intentionally disables the hard-bounds safeguard
    (used exclusively in the Chapter 02 'Rule of 2' Surrogate Exploitation Trap demo).
    """
    bounds = np.asarray(bounds, dtype=float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    span = hi - lo
    dim = bounds.shape[0]
    rng = np.random.default_rng(seed)

    # Initialize swarm uniformly inside bounds
    pos = rng.uniform(lo, hi, size=(pop_size, dim))
    vel = rng.uniform(-0.15 * span, 0.15 * span, size=(pop_size, dim))

    scores, psll, hpbw = _evaluate_penalized(predict_fn, pos, hpbw_max, penalty_weight)
    n_evals = pop_size

    pbest_pos = pos.copy()
    pbest_score = scores.copy()
    pbest_psll = psll.copy()
    pbest_hpbw = hpbw.copy()

    g_idx = int(np.argmin(pbest_score))
    gbest_pos = pbest_pos[g_idx].copy()
    gbest_score = float(pbest_score[g_idx])
    gbest_psll = float(pbest_psll[g_idx])
    gbest_hpbw = float(pbest_hpbw[g_idx])

    convergence = np.empty(n_iters, dtype=float)
    v_max = 0.25 * span

    for it in range(n_iters):
        w = w_start - (w_start - w_end) * (it / max(n_iters - 1, 1))
        r1 = rng.random((pop_size, dim))
        r2 = rng.random((pop_size, dim))

        vel = w * vel + c1 * r1 * (pbest_pos - pos) + c2 * r2 * (gbest_pos - pos)
        vel = np.clip(vel, -v_max, v_max)
        pos = pos + vel

        if clamp_bounds:
            hit_lo = pos < lo
            hit_hi = pos > hi
            pos = np.clip(pos, lo, hi)
            vel[hit_lo | hit_hi] *= -0.3
        else:
            # Allow wide out-of-distribution drift (only for Rule-of-2 failure-mode audit)
            pos = np.clip(pos, lo - 1.5 * span, hi + 1.5 * span)

        scores, psll, hpbw = _evaluate_penalized(predict_fn, pos, hpbw_max, penalty_weight)
        n_evals += pop_size

        improved = scores < pbest_score
        pbest_pos[improved] = pos[improved]
        pbest_score[improved] = scores[improved]
        pbest_psll[improved] = psll[improved]
        pbest_hpbw[improved] = hpbw[improved]

        curr_g = int(np.argmin(pbest_score))
        if pbest_score[curr_g] < gbest_score:
            gbest_score = float(pbest_score[curr_g])
            gbest_pos = pbest_pos[curr_g].copy()
            gbest_psll = float(pbest_psll[curr_g])
            gbest_hpbw = float(pbest_hpbw[curr_g])

        convergence[it] = gbest_score

    order = np.argsort(pbest_score)
    return OptimizationResult(
        best_x=gbest_pos,
        best_pred_psll=gbest_psll,
        best_pred_hpbw=gbest_hpbw,
        ranked_X=pbest_pos[order],
        ranked_pred_psll=pbest_psll[order],
        ranked_pred_hpbw=pbest_hpbw[order],
        ranked_scores=pbest_score[order],
        convergence=convergence,
        n_surrogate_evals=n_evals,
    )


def run_ga(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    bounds: np.ndarray,
    hpbw_max: float = 11.0,
    pop_size: int = 60,
    n_gens: int = 150,
    penalty_weight: float = 25.0,
    crossover_prob: float = 0.85,
    mutation_prob: float = 0.20,
    mutation_scale: float = 0.08,
    elite_count: int = 4,
    seed: int = 42,
) -> OptimizationResult:
    """
    Real-Coded Genetic Algorithm (GA) with tournament selection, BLX-alpha crossover,
    Gaussian mutation, and elitism.
    """
    bounds = np.asarray(bounds, dtype=float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    span = hi - lo
    dim = bounds.shape[0]
    rng = np.random.default_rng(seed)

    pop = rng.uniform(lo, hi, size=(pop_size, dim))
    scores, psll, hpbw = _evaluate_penalized(predict_fn, pop, hpbw_max, penalty_weight)
    n_evals = pop_size

    convergence = np.empty(n_gens, dtype=float)

    for gen in range(n_gens):
        order = np.argsort(scores)
        elites = pop[order[:elite_count]].copy()
        convergence[gen] = float(scores[order[0]])

        # Binary tournament selection
        n_children = pop_size - elite_count
        children = np.empty((n_children, dim), dtype=float)

        idx = 0
        while idx < n_children:
            a1, a2 = rng.integers(0, pop_size, size=2)
            b1, b2 = rng.integers(0, pop_size, size=2)
            p1 = pop[a1] if scores[a1] < scores[a2] else pop[a2]
            p2 = pop[b1] if scores[b1] < scores[b2] else pop[b2]

            if rng.random() < crossover_prob:
                alpha = rng.uniform(-0.25, 1.25, size=dim)
                c1 = alpha * p1 + (1.0 - alpha) * p2
                c2 = (1.0 - alpha) * p1 + alpha * p2
            else:
                c1, c2 = p1.copy(), p2.copy()

            for child in (c1, c2):
                if idx >= n_children:
                    break
                mut_mask = rng.random(dim) < mutation_prob
                if np.any(mut_mask):
                    child[mut_mask] += rng.normal(0.0, mutation_scale * span[mut_mask])
                children[idx] = np.clip(child, lo, hi)
                idx += 1

        pop = np.vstack([elites, children])
        scores, psll, hpbw = _evaluate_penalized(predict_fn, pop, hpbw_max, penalty_weight)
        n_evals += pop_size

    order = np.argsort(scores)
    return OptimizationResult(
        best_x=pop[order[0]].copy(),
        best_pred_psll=float(psll[order[0]]),
        best_pred_hpbw=float(hpbw[order[0]]),
        ranked_X=pop[order],
        ranked_pred_psll=psll[order],
        ranked_pred_hpbw=hpbw[order],
        ranked_scores=scores[order],
        convergence=convergence,
        n_surrogate_evals=n_evals,
    )


def extract_pareto_mask(psll_db: np.ndarray, hpbw_deg: np.ndarray) -> np.ndarray:
    """
    Return boolean mask of non-dominated solutions jointly minimizing (psll_db, hpbw_deg).
    """
    pts = np.column_stack([psll_db, hpbw_deg])
    n = len(pts)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        # Point j dominates i if j <= i in both objectives and strictly < in at least one
        dominated = np.all(pts <= pts[i], axis=1) & np.any(pts < pts[i], axis=1)
        if np.any(dominated):
            is_pareto[i] = False
    return is_pareto


def sweep_pareto_front(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    bounds: np.ndarray,
    hpbw_targets: np.ndarray,
    pop_size: int = 50,
    n_iters: int = 100,
    seed: int = 42,
) -> Tuple[np.ndarray, int]:
    """
    Trace the PSLL vs. HPBW Pareto frontier by running constrained PSO across a grid
    of beamwidth caps (epsilon-constraint multi-objective synthesis).
    """
    candidates = []
    total_evals = 0
    for idx, cap in enumerate(hpbw_targets):
        res = run_pso(
            predict_fn=predict_fn,
            bounds=bounds,
            hpbw_max=float(cap),
            pop_size=pop_size,
            n_iters=n_iters,
            seed=seed + idx,
        )
        candidates.append(res.best_x)
        total_evals += res.n_surrogate_evals
    return np.vstack(candidates), total_evals
