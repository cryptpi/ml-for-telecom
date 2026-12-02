"""
simulator.py — Authoritative Electromagnetic Proxy for TP 1.

Implements an analytical N-element symmetric broadside linear antenna array
Array Factor AF(theta) evaluator that stands in for an expensive full-wave
CEM solver (ANSYS HFSS / CST Studio / FEKO).

Design vector (default uniform-spacing mode, N=12 => M=6 symmetric pairs):
    x = [w_2, w_3, ..., w_M, d]
  where:
    - w_1 = 1.0 (fixed innermost pair excitation to remove scale invariance)
    - w_2..w_M in [0.10, 1.00] (normalized outer amplitude weights)
    - d in [0.45, 0.75] (uniform inter-element spacing in wavelengths lambda)

Optional non-uniform spacing mode (`non_uniform_spacing=True`):
    x = [w_2, ..., w_M, dx_1, ..., dx_M]
  where dx_m is the incremental spacing gap from element m-1 to m.

Returned Antenna KPIs:
    - psll_db         : Peak Sidelobe Level relative to main lobe (dB, lower is better)
    - hpbw_deg        : Half-Power (-3 dB) Beamwidth (degrees, lower is narrower)
    - fnbw_deg        : First-Null Beamwidth (degrees)
    - directivity_dbi : Approximate 3D isotropic-element directivity (dBi, higher is better)
    - aperture_wl     : Total physical array aperture length in wavelengths
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal.windows import chebwin


@dataclass(frozen=True)
class ArraySpec:
    """Design-space bounds and metadata for the symmetric linear array."""

    n_elements: int
    feature_names: Tuple[str, ...]
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray

    @property
    def bounds(self) -> np.ndarray:
        """Return shape (D, 2) array of [low, high] bounds."""
        return np.column_stack([self.lower_bounds, self.upper_bounds])

    @property
    def dim(self) -> int:
        return len(self.feature_names)


class LinearArraySimulator:
    """Authoritative analytical Array Factor AF(theta) simulator."""

    def __init__(
        self,
        n_elements: int = 12,
        n_theta_half: int = 1801,
        non_uniform_spacing: bool = False,
        weight_bounds: Tuple[float, float] = (0.10, 1.00),
        spacing_bounds: Tuple[float, float] = (0.45, 0.75),
    ) -> None:
        if n_elements < 4 or n_elements % 2 != 0:
            raise ValueError("n_elements must be an even integer >= 4.")

        self.n_elements = n_elements
        self.n_pairs = n_elements // 2
        self.non_uniform_spacing = non_uniform_spacing
        self.weight_bounds = weight_bounds
        self.spacing_bounds = spacing_bounds

        # Half-angle grid [0, 90] deg (symmetric array => AF(-theta) == AF(theta))
        self.theta_half_deg = np.linspace(0.0, 90.0, n_theta_half)
        self.theta_half_rad = np.deg2rad(self.theta_half_deg)
        self._sin_theta = np.sin(self.theta_half_rad)
        self._cos_theta = np.cos(self.theta_half_rad)

        # Full grid [-90, +90] deg for plotting
        self.theta_full_deg = np.concatenate(
            [-self.theta_half_deg[:0:-1], self.theta_half_deg]
        )

        # Build feature names and bounds
        w_names = [f"w{m}" for m in range(2, self.n_pairs + 1)]
        w_lo = [weight_bounds[0]] * (self.n_pairs - 1)
        w_hi = [weight_bounds[1]] * (self.n_pairs - 1)

        if non_uniform_spacing:
            d_names = [f"dx{m}" for m in range(1, self.n_pairs + 1)]
            d_lo = [spacing_bounds[0]] * self.n_pairs
            d_hi = [spacing_bounds[1]] * self.n_pairs
        else:
            d_names = ["d_wl"]
            d_lo = [spacing_bounds[0]]
            d_hi = [spacing_bounds[1]]

        self.spec = ArraySpec(
            n_elements=n_elements,
            feature_names=tuple(w_names + d_names),
            lower_bounds=np.array(w_lo + d_lo, dtype=float),
            upper_bounds=np.array(w_hi + d_hi, dtype=float),
        )

        # Authoritative call counter for speedup / budget auditing
        self.eval_count: int = 0

    def reset_counter(self) -> None:
        """Reset the ground-truth evaluation counter."""
        self.eval_count = 0

    def unpack_design(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Convert design vector x into full symmetric weights w[1..M] and positions pos[1..M]."""
        x = np.asarray(x, dtype=float).ravel()
        if x.size != self.spec.dim:
            raise ValueError(f"Expected design vector of length {self.spec.dim}, got {x.size}.")

        weights = np.empty(self.n_pairs, dtype=float)
        weights[0] = 1.0
        weights[1:] = x[: self.n_pairs - 1]

        if self.non_uniform_spacing:
            gaps = x[self.n_pairs - 1 :]
            # First pair sits at +/- 0.5 * dx_1, subsequent elements add dx_m
            positions = np.empty(self.n_pairs, dtype=float)
            positions[0] = 0.5 * gaps[0]
            if self.n_pairs > 1:
                positions[1:] = positions[0] + np.cumsum(gaps[1:])
        else:
            d = float(x[-1])
            positions = (np.arange(1, self.n_pairs + 1, dtype=float) - 0.5) * d

        return weights, positions

    def compute_pattern(self, x: np.ndarray, floor_db: float = -60.0) -> Tuple[np.ndarray, np.ndarray]:
        """Compute full [-90, +90] deg normalized radiation pattern in dB."""
        weights, positions = self.unpack_design(x)
        phase = 2.0 * np.pi * np.outer(positions, self._sin_theta)
        af_half = 2.0 * np.dot(weights, np.cos(phase))
        af_abs = np.abs(af_half)
        peak = max(float(af_abs[0]), 1e-12)
        norm_half = af_abs / peak
        p_db_half = np.maximum(20.0 * np.log10(np.maximum(norm_half, 1e-12)), floor_db)
        p_db_full = np.concatenate([p_db_half[:0:-1], p_db_half])
        return self.theta_full_deg.copy(), p_db_full

    def _evaluate_one_raw(self, x: np.ndarray) -> Tuple[float, float, float, float, float]:
        """Core single-design physics computation (returns psll, hpbw, fnbw, directivity, aperture)."""
        weights, positions = self.unpack_design(x)
        phase = 2.0 * np.pi * np.outer(positions, self._sin_theta)
        af_half = 2.0 * np.dot(weights, np.cos(phase))
        af_abs = np.abs(af_half)

        # Broadside reference (theta = 0)
        af0 = float(af_abs[0])
        if af0 <= 1e-12:
            # Degenerate zero-broadside excitation
            return 0.0, 180.0, 180.0, 0.0, float(2.0 * positions[-1])

        norm_af = af_abs / af0
        p_db = 20.0 * np.log10(np.maximum(norm_af, 1e-12))

        # 1. Half-Power Beamwidth (HPBW) via linear interpolation around -3.0103 dB
        target_3db = -3.010299956639812
        below_3db = np.where(p_db <= target_3db)[0]
        if below_3db.size == 0:
            hpbw_deg = 180.0
            idx_3db = len(p_db) - 1
        else:
            idx_3db = int(below_3db[0])
            if idx_3db == 0:
                theta_3db = 0.0
            else:
                y0, y1 = p_db[idx_3db - 1], p_db[idx_3db]
                t0, t1 = self.theta_half_deg[idx_3db - 1], self.theta_half_deg[idx_3db]
                frac = (target_3db - y0) / (y1 - y0) if abs(y1 - y0) > 1e-12 else 0.0
                theta_3db = t0 + frac * (t1 - t0)
            hpbw_deg = float(2.0 * theta_3db)

        # 2. First Null (first local minimum of |AF| after the -3 dB point)
        #    Starting from idx_3db prevents confusing numerical flatness at 0 deg with a null.
        idx_null = None
        for i in range(max(idx_3db, 1), len(norm_af) - 1):
            if norm_af[i] <= norm_af[i - 1] and norm_af[i] < norm_af[i + 1]:
                idx_null = i
                break

        if idx_null is None:
            # Monotonically decreasing main lobe across entire [0, 90] deg
            fnbw_deg = 180.0
            psll_db = float(p_db[-1])
        else:
            fnbw_deg = float(2.0 * self.theta_half_deg[idx_null])
            # Peak sidelobe across all angles strictly outside the main-lobe first null
            psll_db = float(np.max(p_db[idx_null + 1 :])) if idx_null + 1 < len(p_db) else float(p_db[-1])

        # 3. 3D Directivity (isotropic elements rotated around array axis)
        #    D0 = |AF(0)|^2 / integral_0^{pi/2} |AF(theta)|^2 cos(theta) d(theta)
        integrand = (norm_af ** 2) * self._cos_theta
        denom = float(np.trapezoid(integrand, self.theta_half_rad))
        d0 = 1.0 / max(denom, 1e-12)
        directivity_dbi = float(10.0 * np.log10(d0))

        # 4. Physical aperture length (distance between outermost elements)
        aperture_wl = float(2.0 * positions[-1])

        return psll_db, hpbw_deg, fnbw_deg, directivity_dbi, aperture_wl

    def evaluate_single(self, x: np.ndarray, count: bool = True) -> Dict[str, float]:
        """Evaluate a single antenna design vector and return its KPI dictionary."""
        if count:
            self.eval_count += 1
        psll, hpbw, fnbw, dir_dbi, ap_wl = self._evaluate_one_raw(x)
        return {
            "psll_db": psll,
            "hpbw_deg": hpbw,
            "fnbw_deg": fnbw,
            "directivity_dbi": dir_dbi,
            "aperture_wl": ap_wl,
        }

    def evaluate(self, X: np.ndarray, count: bool = True) -> Dict[str, np.ndarray]:
        """
        Evaluate a batch of design vectors X of shape (N, D) or (D,).

        Returns a dictionary of 1D NumPy arrays:
            psll_db, hpbw_deg, fnbw_deg, directivity_dbi, aperture_wl
        """
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        n = X_arr.shape[0]
        if count:
            self.eval_count += n

        psll = np.empty(n, dtype=float)
        hpbw = np.empty(n, dtype=float)
        fnbw = np.empty(n, dtype=float)
        directivity = np.empty(n, dtype=float)
        aperture = np.empty(n, dtype=float)

        for i in range(n):
            psll[i], hpbw[i], fnbw[i], directivity[i], aperture[i] = self._evaluate_one_raw(X_arr[i])

        return {
            "psll_db": psll,
            "hpbw_deg": hpbw,
            "fnbw_deg": fnbw,
            "directivity_dbi": directivity,
            "aperture_wl": aperture,
        }

    def uniform_baseline(self, d: float = 0.5) -> Tuple[np.ndarray, Dict[str, float]]:
        """Return design vector and exact KPIs for a uniform-amplitude baseline array."""
        if self.non_uniform_spacing:
            x = np.concatenate([np.ones(self.n_pairs - 1), np.full(self.n_pairs, d)])
        else:
            x = np.concatenate([np.ones(self.n_pairs - 1), [d]])
        return x, self.evaluate_single(x, count=False)

    def chebyshev_baseline(
        self, target_sll_db: float = 25.0, d: float = 0.5
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Return design vector and exact KPIs for an analytical Dolph-Chebyshev array."""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            full_win = chebwin(self.n_elements, at=abs(target_sll_db))
        # Take symmetric right half (innermost to outermost) and normalize by w_1
        half_win = full_win[self.n_pairs :]
        half_win = half_win / half_win[0]
        outer_w = half_win[1:]

        if self.non_uniform_spacing:
            x = np.concatenate([outer_w, np.full(self.n_pairs, d)])
        else:
            x = np.concatenate([outer_w, [d]])
        return x, self.evaluate_single(x, count=False)


if __name__ == "__main__":
    sim = LinearArraySimulator(n_elements=12)
    x_uni, kpi_uni = sim.uniform_baseline(d=0.5)
    x_chb, kpi_chb = sim.chebyshev_baseline(target_sll_db=25.0, d=0.5)

    print("=== LinearArraySimulator Physics Sanity Check (N=12, d=0.5 lambda) ===")
    print(f"Design space ({sim.spec.dim}D): {sim.spec.feature_names}")
    print(
        f"Uniform Baseline         : PSLL = {kpi_uni['psll_db']:7.2f} dB | "
        f"HPBW = {kpi_uni['hpbw_deg']:5.2f} deg | "
        f"Directivity = {kpi_uni['directivity_dbi']:5.2f} dBi (theory: {10*np.log10(12):.2f} dBi)"
    )
    print(
        f"Dolph-Chebyshev (-25 dB) : PSLL = {kpi_chb['psll_db']:7.2f} dB | "
        f"HPBW = {kpi_chb['hpbw_deg']:5.2f} deg | "
        f"Directivity = {kpi_chb['directivity_dbi']:5.2f} dBi"
    )
