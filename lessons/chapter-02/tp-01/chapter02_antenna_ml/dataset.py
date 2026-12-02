"""
dataset.py — Design of Experiments (DoE), Dataset I/O & Leak-Free Splits.

Provides:
  - Space-filling Latin Hypercube Sampling (`sample_lhs`) via scipy.stats.qmc
  - Uniform Monte-Carlo baseline sampling (`sample_random`) for DoE comparison
  - Dataset generation, CSV persistence, and loading
  - Leak-free 80/20 train/test splitting (`split_80_20`)
  - Dataset augmentation (`append_samples`) for closed-loop SAEA infill rounds
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.model_selection import train_test_split

from .simulator import LinearArraySimulator


def sample_lhs(bounds: np.ndarray, n_samples: int, seed: int = 42) -> np.ndarray:
    """
    Generate a space-filling Latin Hypercube design inside `bounds`.

    Parameters
    ----------
    bounds : ndarray of shape (D, 2)
        [lower, upper] bounds for each design dimension.
    n_samples : int
        Number of array configurations to sample.
    seed : int
        Random seed for reproducibility.
    """
    bounds = np.asarray(bounds, dtype=float)
    dim = bounds.shape[0]
    sampler = qmc.LatinHypercube(d=dim, seed=seed)
    unit_samples = sampler.random(n=n_samples)
    return qmc.scale(unit_samples, bounds[:, 0], bounds[:, 1])


def sample_random(bounds: np.ndarray, n_samples: int, seed: int = 42) -> np.ndarray:
    """Generate uniform i.i.d. random samples inside `bounds` (baseline for DoE comparison)."""
    bounds = np.asarray(bounds, dtype=float)
    rng = np.random.default_rng(seed)
    return rng.uniform(bounds[:, 0], bounds[:, 1], size=(n_samples, bounds.shape[0]))


def compute_discrepancy(X: np.ndarray, bounds: np.ndarray) -> float:
    """Compute centered L2 discrepancy on [0, 1]^D (lower = better space-filling coverage)."""
    bounds = np.asarray(bounds, dtype=float)
    X_unit = (X - bounds[:, 0]) / np.maximum(bounds[:, 1] - bounds[:, 0], 1e-12)
    X_unit = np.clip(X_unit, 0.0, 1.0 - 1e-12)
    return float(qmc.discrepancy(X_unit, method="CD"))


def compute_min_pairwise_distance(X: np.ndarray, bounds: np.ndarray) -> float:
    """Compute normalized minimum pairwise Euclidean distance (space-filling quality metric)."""
    bounds = np.asarray(bounds, dtype=float)
    X_norm = (X - bounds[:, 0]) / np.maximum(bounds[:, 1] - bounds[:, 0], 1e-12)
    diff = X_norm[:, None, :] - X_norm[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dists, np.inf)
    return float(np.min(dists))


def pack_targets(y_dict: Dict[str, np.ndarray]) -> np.ndarray:
    """Pack primary optimization KPIs [psll_db, hpbw_deg] into shape (N, 2) array."""
    return np.column_stack([y_dict["psll_db"], y_dict["hpbw_deg"]])


def generate_dataset(
    simulator: LinearArraySimulator,
    n_samples: int = 600,
    method: str = "lhs",
    seed: int = 42,
    save_path: Optional[Union[str, Path]] = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Sample array configurations, evaluate exact AF(theta) physics, and optionally export CSV.

    Returns
    -------
    X : ndarray of shape (n_samples, D)
    Y : ndarray of shape (n_samples, 2)  -> columns [psll_db, hpbw_deg]
    df : DataFrame containing all features and all 5 KPIs
    """
    bounds = simulator.spec.bounds
    if method.lower() == "lhs":
        X = sample_lhs(bounds, n_samples=n_samples, seed=seed)
    elif method.lower() == "random":
        X = sample_random(bounds, n_samples=n_samples, seed=seed)
    else:
        raise ValueError(f"Unknown DoE method '{method}'. Choose 'lhs' or 'random'.")

    y_dict = simulator.evaluate(X)
    Y = pack_targets(y_dict)

    data = {name: X[:, idx] for idx, name in enumerate(simulator.spec.feature_names)}
    for k, v in y_dict.items():
        data[k] = v
    df = pd.DataFrame(data)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    return X, Y, df


def load_dataset(
    csv_path: Union[str, Path],
    feature_names: Tuple[str, ...],
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load an existing antenna dataset CSV into (X, Y=[psll_db, hpbw_deg], df)."""
    df = pd.read_csv(csv_path)
    X = df[list(feature_names)].to_numpy(dtype=float)
    Y = df[["psll_db", "hpbw_deg"]].to_numpy(dtype=float)
    return X, Y, df


def split_80_20(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.20,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Leak-free 80/20 hold-out split.

    Note: Feature scaling is deliberately NOT performed here; it is encapsulated inside
    each scikit-learn Pipeline in `surrogates.py` so test statistics never leak into training.
    """
    return train_test_split(X, y, test_size=test_size, random_state=seed)


def append_samples(
    X: np.ndarray,
    y: np.ndarray,
    new_X: np.ndarray,
    new_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Append verified infill points to the active training dataset."""
    X_aug = np.vstack([X, np.atleast_2d(new_X)])
    if y.ndim == 1:
        y_aug = np.concatenate([y, np.atleast_1d(new_y)])
    else:
        y_aug = np.vstack([y, np.atleast_2d(new_y)])
    return X_aug, y_aug


if __name__ == "__main__":
    sim = LinearArraySimulator(n_elements=12)
    X_lhs, Y_lhs, df = generate_dataset(sim, n_samples=600, method="lhs", seed=42)
    X_rnd = sample_random(sim.spec.bounds, n_samples=600, seed=42)
    print(f"Generated LHS dataset: shape X={X_lhs.shape}, Y={Y_lhs.shape}")
    print(f"PSLL range: [{Y_lhs[:, 0].min():.2f}, {Y_lhs[:, 0].max():.2f}] dB")
    print(f"HPBW range: [{Y_lhs[:, 1].min():.2f}, {Y_lhs[:, 1].max():.2f}] deg")
    print(
        f"Space-filling min pairwise dist (norm): "
        f"LHS={compute_min_pairwise_distance(X_lhs, sim.spec.bounds):.4f} vs "
        f"Random={compute_min_pairwise_distance(X_rnd, sim.spec.bounds):.4f}"
    )
