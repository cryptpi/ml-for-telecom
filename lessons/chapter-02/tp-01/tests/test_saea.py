"""Student self-check tests for Tasks 4 & 5: Constrained PSO/GA, Infill Loop & Rule-of-2."""

import numpy as np

from chapter02_antenna_ml.infill_loop import run_exploitation_trap_demo
from chapter02_antenna_ml.optimizer import run_ga, run_pso, select_diverse_elites
from chapter02_antenna_ml.simulator import LinearArraySimulator


def _dummy_surrogate(X: np.ndarray) -> np.ndarray:
    """Fast synthetic surrogate predicting [psll_db, hpbw_deg] for unit tests."""
    X_arr = np.atleast_2d(X)
    psll = -25.0 + 10.0 * np.mean((X_arr - 0.55) ** 2, axis=1)
    hpbw = 9.0 + 3.0 * (0.75 - X_arr[:, -1])
    return np.column_stack([psll, hpbw])


def test_diverse_elites_respect_minimum_spacing() -> None:
    bounds = np.array([[0.0, 1.0], [0.0, 1.0]])
    ranked_X = np.array(
        [
            [0.50, 0.50],
            [0.51, 0.50],  # near-duplicate of index 0
            [0.10, 0.90],
            [0.90, 0.10],
        ]
    )
    ranked_psll = np.array([-30.0, -29.9, -28.0, -27.0])
    ranked_hpbw = np.array([10.0, 10.0, 10.2, 10.4])

    elites_X, _, _ = select_diverse_elites(
        ranked_X, ranked_psll, ranked_hpbw, bounds=bounds, k=3, min_norm_dist=0.15
    )
    assert len(elites_X) == 3
    # Near-duplicate [0.51, 0.50] should be skipped in favor of distinct basins
    assert not np.any(np.all(np.isclose(elites_X, [0.51, 0.50]), axis=1))


def test_pso_and_ga_respect_hard_bounds() -> None:
    sim = LinearArraySimulator(n_elements=12)
    bounds = sim.spec.bounds

    pso_res = run_pso(
        _dummy_surrogate,
        bounds=bounds,
        hpbw_max=11.0,
        pop_size=20,
        n_iters=25,
        clamp_bounds=True,
        seed=42,
    )
    ga_res = run_ga(
        _dummy_surrogate,
        bounds=bounds,
        hpbw_max=11.0,
        pop_size=20,
        n_gens=25,
        seed=42,
    )

    for res in (pso_res, ga_res):
        assert np.all(res.best_x >= bounds[:, 0])
        assert np.all(res.best_x <= bounds[:, 1])
        assert res.n_surrogate_evals > 0


def test_rule_of_2_exploitation_trap_exposes_hallucination() -> None:
    sim = LinearArraySimulator(n_elements=12)
    trap = run_exploitation_trap_demo(sim, hpbw_max=11.0, seed=42)

    assert trap["out_of_bounds_dims"] >= 1
    assert trap["hallucination_gap_db"] > 10.0
