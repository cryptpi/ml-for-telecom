"""Student self-check tests for Task 1: Physics Proxy & Analytical Baselines."""

import numpy as np
import pytest

from chapter02_antenna_ml.simulator import LinearArraySimulator


def test_uniform_baseline_matches_theory() -> None:
    sim = LinearArraySimulator(n_elements=12)
    _, kpi = sim.uniform_baseline(d=0.5)

    assert kpi["psll_db"] == pytest.approx(-13.06, abs=0.05)
    assert kpi["hpbw_deg"] == pytest.approx(8.49, abs=0.10)
    assert kpi["directivity_dbi"] == pytest.approx(10.0 * np.log10(12), abs=0.05)
    assert kpi["aperture_wl"] == pytest.approx(5.50, abs=1e-6)


def test_dolph_chebyshev_baseline_sidelobe_and_beamwidth() -> None:
    sim = LinearArraySimulator(n_elements=12)
    _, kpi_uni = sim.uniform_baseline(d=0.5)
    _, kpi_chb = sim.chebyshev_baseline(target_sll_db=25.0, d=0.5)

    assert kpi_chb["psll_db"] == pytest.approx(-25.00, abs=0.15)
    assert kpi_chb["hpbw_deg"] > kpi_uni["hpbw_deg"]
    assert kpi_chb["directivity_dbi"] < kpi_uni["directivity_dbi"]


def test_grating_lobe_onset_at_large_spacing() -> None:
    sim = LinearArraySimulator(n_elements=12)
    _, kpi_half = sim.uniform_baseline(d=0.50)
    _, kpi_grating = sim.uniform_baseline(d=0.95)

    assert kpi_grating["psll_db"] > kpi_half["psll_db"] + 5.0


def test_eval_counter_and_non_uniform_dimension() -> None:
    sim = LinearArraySimulator(n_elements=12)
    assert sim.spec.dim == 6

    X = np.tile(sim.uniform_baseline(d=0.5)[0], (4, 1))
    sim.reset_counter()
    sim.evaluate(X)
    assert sim.eval_count == 4

    sim_non_uniform = LinearArraySimulator(n_elements=12, non_uniform_spacing=True)
    assert sim_non_uniform.spec.dim == 11
