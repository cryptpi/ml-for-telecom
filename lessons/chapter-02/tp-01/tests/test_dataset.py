"""Student self-check tests for Task 2: LHS DoE, CSV I/O & Leak-Free Splitting."""

from pathlib import Path

import numpy as np

from chapter02_antenna_ml.dataset import (
    append_samples,
    compute_discrepancy,
    generate_dataset,
    load_dataset,
    sample_lhs,
    sample_random,
    split_80_20,
)
from chapter02_antenna_ml.simulator import LinearArraySimulator


def test_lhs_respects_bounds_and_beats_random_discrepancy() -> None:
    sim = LinearArraySimulator(n_elements=12)
    bounds = sim.spec.bounds

    X_lhs = sample_lhs(bounds, n_samples=600, seed=42)
    X_rnd = sample_random(bounds, n_samples=600, seed=42)

    assert X_lhs.shape == (600, sim.spec.dim)
    assert np.all(X_lhs >= bounds[:, 0])
    assert np.all(X_lhs <= bounds[:, 1])

    disc_lhs = compute_discrepancy(X_lhs, bounds)
    disc_rnd = compute_discrepancy(X_rnd, bounds)
    assert disc_lhs < disc_rnd


def test_dataset_csv_round_trip(tmp_path: Path) -> None:
    sim = LinearArraySimulator(n_elements=12)
    csv_path = tmp_path / "lhs_sample.csv"

    X_gen, Y_gen, df_gen = generate_dataset(
        sim, n_samples=25, method="lhs", seed=42, save_path=csv_path
    )
    assert csv_path.exists()

    X_loaded, Y_loaded, df_loaded = load_dataset(csv_path, sim.spec.feature_names)
    assert len(df_loaded) == len(df_gen) == 25
    np.testing.assert_allclose(X_loaded, X_gen)
    np.testing.assert_allclose(Y_loaded, Y_gen)


def test_split_80_20_preserves_unscaled_features_and_append() -> None:
    sim = LinearArraySimulator(n_elements=12)
    X, Y, _ = generate_dataset(sim, n_samples=50, method="lhs", seed=42)

    X_tr, X_te, Y_tr, Y_te = split_80_20(X, Y, test_size=0.20, seed=42)
    assert X_tr.shape == (40, sim.spec.dim)
    assert X_te.shape == (10, sim.spec.dim)
    assert Y_tr.shape == (40, 2)
    assert Y_te.shape == (10, 2)

    # Confirm raw feature bounds are untouched (no pre-split scaling leakage)
    assert np.all(X_tr >= sim.spec.lower_bounds)
    assert np.all(X_tr <= sim.spec.upper_bounds)

    X_aug, Y_aug = append_samples(X_tr, Y_tr, X_te[:3], Y_te[:3])
    assert X_aug.shape == (43, sim.spec.dim)
    assert Y_aug.shape == (43, 2)
