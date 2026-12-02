"""
run_tp1.py — CLI Entry Point, Experiments, Speedup Audit & Plots for TP 1.

Executes all 5 TP 1 milestones from Chapter 02 (Section A5) plus the Rule-of-2 audit:
  1. Physics baselines (Uniform & Dolph-Chebyshev -25 dB) & LHS vs. Random DoE
  2. Multi-model surrogate benchmark (Paper 04 Table 3 format) + parity plot
  3. Closed-loop Constrained SAEA with PSO and GA (5+ infill verification rounds)
  4. Multi-objective Pareto front sweep (PSLL vs. HPBW) & radiation pattern overlay
  5. "Rule of 2" Surrogate Exploitation Trap audit vs. Safeguarded SAEA

Usage:
    python3 -m chapter02_antenna_ml.run_tp1 --n-init 600 --rounds 6 --hpbw-max 11.0
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .dataset import (
    compute_discrepancy,
    compute_min_pairwise_distance,
    generate_dataset,
    sample_random,
    split_80_20,
)
from .infill_loop import run_exploitation_trap_demo, run_saea
from .optimizer import extract_pareto_mask, sweep_pareto_front
from .simulator import LinearArraySimulator
from .surrogates import benchmark_and_select


def _configure_plot_style() -> None:
    """Clean, high-contrast, monochrome/print-safe matplotlib style matching Chapter 02."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "black",
            "axes.linewidth": 0.9,
            "grid.color": "#CCCCCC",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "legend.frameon": True,
            "legend.edgecolor": "black",
            "legend.facecolor": "white",
            "figure.dpi": 180,
            "savefig.bbox": "tight",
        }
    )


def plot_baselines_and_doe(
    sim: LinearArraySimulator,
    x_uni: np.ndarray,
    x_chb: np.ndarray,
    X_lhs: np.ndarray,
    X_rnd: np.ndarray,
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))

    # Left: Radiation patterns
    theta, p_uni = sim.compute_pattern(x_uni)
    _, p_chb = sim.compute_pattern(x_chb)

    ax = axes[0]
    ax.plot(theta, p_uni, color="#555555", linestyle="--", lw=1.4, label="Uniform (PSLL = -13.1 dB)")
    ax.plot(theta, p_chb, color="black", linestyle="-", lw=1.6, label="Dolph-Chebyshev (-25 dB)")
    ax.axhline(-25.0, color="#888888", linestyle=":", lw=0.9)
    ax.set_xlim(-90, 90)
    ax.set_ylim(-50, 2)
    ax.set_xlabel("Broadside Angle $\\theta$ (deg)")
    ax.set_ylabel("Normalized Array Factor (dB)")
    ax.set_title("A) Analytical Linear Array Baselines (N = 12, d = 0.5$\\lambda$)")
    ax.grid(True)
    ax.legend(loc="lower center", fontsize=8.5)

    # Right: 2D projection of LHS vs Random DoE (first 120 points for visual clarity)
    ax = axes[1]
    n_show = min(120, len(X_lhs))
    ax.scatter(
        X_rnd[:n_show, 0],
        X_rnd[:n_show, -1],
        marker="x",
        s=24,
        color="#777777",
        alpha=0.85,
        label="Random Monte Carlo",
    )
    ax.scatter(
        X_lhs[:n_show, 0],
        X_lhs[:n_show, -1],
        marker="o",
        s=22,
        facecolors="none",
        edgecolors="black",
        lw=1.0,
        label="Latin Hypercube (LHS)",
    )
    ax.set_xlabel("Outer Weight $w_2$")
    ax.set_ylabel("Element Spacing $d / \\lambda$")
    ax.set_title("B) Design of Experiments Coverage (2D Projection)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_baselines_and_doe.png")
    plt.close(fig)


def plot_surrogate_benchmark(
    bench_df: pd.DataFrame,
    best_model,
    best_name: str,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Left: R2 bar chart + annotation of inference latency
    ax = axes[0]
    df_plot = bench_df.sort_values("PSLL_R2", ascending=True)
    y_pos = np.arange(len(df_plot))
    colors = ["#222222" if m == best_name else "#BBBBBB" for m in df_plot["Model"]]
    bars = ax.barh(y_pos, df_plot["PSLL_R2"], color=colors, edgecolor="black", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["Model"], fontsize=8.5)
    ax.set_xlabel("Hold-Out Test $R^2$ on PSLL ($\\uparrow$ better)")
    ax.set_title("A) Multi-Model Surrogate Benchmark (80/20 Split)")
    ax.set_xlim(min(0.0, float(df_plot["PSLL_R2"].min()) - 0.05), 1.38)
    ax.grid(True, axis="x")

    for bar, (_, row) in zip(bars, df_plot.iterrows()):
        ax.text(
            bar.get_width() + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"R2={row['PSLL_R2']:.3f} ({row['Pred_Time_s']*1e3:.1f} ms)",
            va="center",
            fontsize=7.5,
        )

    # Right: Parity plot of best surrogate
    ax = axes[1]
    y_hat = best_model.predict(X_te)
    psll_true = Y_te[:, 0]
    psll_pred = y_hat[:, 0]
    lims = [min(psll_true.min(), psll_pred.min()) - 1.0, max(psll_true.max(), psll_pred.max()) + 1.0]

    ax.scatter(psll_true, psll_pred, s=20, facecolors="none", edgecolors="black", lw=0.9, alpha=0.85)
    ax.plot(lims, lims, color="black", linestyle="--", lw=1.1, label="Ideal Parity ($y = \\hat{y}$)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Exact AF($\\theta$) True PSLL (dB)")
    ax.set_ylabel(f"{best_name} Predicted PSLL (dB)")
    ax.set_title(f"B) Surrogate Parity Plot ({best_name})")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_surrogate_benchmark.png")
    plt.close(fig)


def plot_saea_convergence(
    hist_pso: pd.DataFrame,
    hist_ga: pd.DataFrame,
    tol_db: float,
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Left: Infill verification residual across rounds
    ax = axes[0]
    ax.plot(
        hist_pso["round"],
        hist_pso["infill_psll_mae_dB"],
        "-o",
        color="black",
        lw=1.6,
        markersize=5,
        label="SAEA-PSO Infill MAE",
    )
    ax.plot(
        hist_ga["round"],
        hist_ga["infill_psll_mae_dB"],
        "--s",
        color="#555555",
        lw=1.4,
        markersize=5,
        label="SAEA-GA Infill MAE",
    )
    ax.axhline(tol_db, color="black", linestyle=":", lw=1.0, label=f"Tolerance ({tol_db:.2f} dB)")
    ax.set_xlabel("SAEA Infill Round")
    ax.set_ylabel("Mean Infill Residual $|\\hat{y} - y_{\\mathrm{true}}|$ (dB)")
    ax.set_title("A) Mandatory Infill Verification Gate Convergence")
    ax.grid(True)
    ax.legend(fontsize=8.5)

    # Right: Best verified feasible PSLL across rounds
    ax = axes[1]
    ax.plot(
        hist_pso["round"],
        hist_pso["best_verified_psll_dB"],
        "-o",
        color="black",
        lw=1.6,
        markersize=5,
        label="SAEA-PSO Verified Optimum",
    )
    ax.plot(
        hist_ga["round"],
        hist_ga["best_verified_psll_dB"],
        "--s",
        color="#555555",
        lw=1.4,
        markersize=5,
        label="SAEA-GA Verified Optimum",
    )
    ax.axhline(-25.0, color="#777777", linestyle=":", lw=1.0, label="Dolph-Chebyshev (-25 dB)")
    ax.set_xlabel("SAEA Infill Round")
    ax.set_ylabel("Best Verified Feasible PSLL (dB)")
    ax.set_title("B) Verified Peak Sidelobe Reduction Over Rounds")
    ax.grid(True)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_saea_convergence.png")
    plt.close(fig)


def plot_final_patterns_and_pareto(
    sim: LinearArraySimulator,
    x_uni: np.ndarray,
    x_chb: np.ndarray,
    x_pso: np.ndarray,
    x_ga: np.ndarray,
    Y_all: np.ndarray,
    pareto_Y: np.ndarray,
    hpbw_max: float,
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Left: Radiation pattern comparison
    theta, p_uni = sim.compute_pattern(x_uni)
    _, p_chb = sim.compute_pattern(x_chb)
    _, p_pso = sim.compute_pattern(x_pso)
    _, p_ga = sim.compute_pattern(x_ga)

    kpi_pso = sim.evaluate_single(x_pso, count=False)
    kpi_ga = sim.evaluate_single(x_ga, count=False)

    ax = axes[0]
    ax.plot(theta, p_uni, color="#999999", linestyle=":", lw=1.3, label="Uniform (-13.1 dB)")
    ax.plot(theta, p_chb, color="#555555", linestyle="--", lw=1.3, label="Chebyshev (-25.0 dB)")
    ax.plot(
        theta,
        p_pso,
        color="black",
        linestyle="-",
        lw=1.7,
        label=f"SAEA-PSO ({kpi_pso['psll_db']:.1f} dB, {kpi_pso['hpbw_deg']:.1f}°)",
    )
    ax.plot(
        theta,
        p_ga,
        color="#333333",
        linestyle="-.",
        lw=1.3,
        label=f"SAEA-GA ({kpi_ga['psll_db']:.1f} dB, {kpi_ga['hpbw_deg']:.1f}°)",
    )
    ax.set_xlim(-90, 90)
    ax.set_ylim(-50, 2)
    ax.set_xlabel("Broadside Angle $\\theta$ (deg)")
    ax.set_ylabel("Normalized Array Factor (dB)")
    ax.set_title("A) Exact AF($\\theta$) Verified Radiation Patterns")
    ax.grid(True)
    ax.legend(loc="lower center", fontsize=7.8)

    # Right: Pareto front (PSLL vs HPBW)
    ax = axes[1]
    ax.scatter(
        Y_all[:, 1],
        Y_all[:, 0],
        s=10,
        color="#CCCCCC",
        alpha=0.75,
        label="Verified LHS + Infill Pool",
    )

    order = np.argsort(pareto_Y[:, 1])
    p_sorted = pareto_Y[order]
    ax.plot(
        p_sorted[:, 1],
        p_sorted[:, 0],
        "-o",
        color="black",
        lw=1.6,
        markersize=5,
        label="Verified Pareto Front",
    )
    ax.axvline(hpbw_max, color="#444444", linestyle="--", lw=1.0, label=f"HPBW Cap ({hpbw_max:.1f}°)")
    ax.scatter(
        [kpi_pso["hpbw_deg"]],
        [kpi_pso["psll_db"]],
        marker="*",
        s=130,
        color="black",
        zorder=5,
        label="Selected SAEA-PSO Winner",
    )
    ax.set_xlabel("Half-Power Beamwidth HPBW (deg) [$\\leftarrow$ narrower]")
    ax.set_ylabel("Peak Sidelobe Level PSLL (dB) [$\\downarrow$ lower]")
    ax.set_title("B) Multi-Objective Pareto Front (PSLL vs. HPBW)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_final_patterns_and_pareto.png")
    plt.close(fig)


def plot_rule_of_2_trap(
    sim: LinearArraySimulator,
    trap_info: dict,
    saea_pso_res,
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Left: Bar chart of Surrogate Prediction vs True Physics (Trap vs Safeguarded SAEA)
    ax = axes[0]
    labels = ["Rule-of-2 Trap\n(Sparse + Unclamped)", "Safeguarded SAEA\n(LHS + Clamped + Infill)"]
    pred_vals = [trap_info["pred_psll_db"], saea_pso_res.best_pred_psll]
    true_vals = [trap_info["true_psll_db"], saea_pso_res.best_true_kpi["psll_db"]]

    x = np.arange(len(labels))
    width = 0.34
    ax.bar(x - width / 2, pred_vals, width, color="#DDDDDD", edgecolor="black", hatch="///", label="Surrogate Predicted PSLL")
    ax.bar(x + width / 2, true_vals, width, color="#222222", edgecolor="black", label="Exact AF($\\theta$) Verified PSLL")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Peak Sidelobe Level PSLL (dB)")
    ax.set_title("A) Hallucinated vs. Verified Performance")
    ax.set_ylim(min(pred_vals + true_vals) - 7.5, 3.0)
    ax.grid(True, axis="y")
    ax.legend(loc="lower right", fontsize=8.2)

    for xi, pv, tv in zip(x, pred_vals, true_vals):
        pv_str = "0.0" if abs(pv) < 0.05 else f"{pv:.1f}"
        tv_str = "0.0" if abs(tv) < 0.05 else f"{tv:.1f}"
        ax.text(xi - width / 2, pv - 1.5, pv_str, ha="center", va="top", fontsize=8, fontweight="bold")
        ax.text(xi + width / 2, tv - 1.5, tv_str, ha="center", va="top", fontsize=8, fontweight="bold")

    # Right: True radiation pattern of trap design vs Safeguarded SAEA design
    theta, p_trap = sim.compute_pattern(trap_info["x_trap"])
    _, p_safe = sim.compute_pattern(saea_pso_res.best_x)
    trap_true_str = "0.0" if abs(trap_info["true_psll_db"]) < 0.05 else f"{trap_info['true_psll_db']:.1f}"

    ax = axes[1]
    ax.plot(
        theta,
        p_trap,
        color="#666666",
        linestyle="--",
        lw=1.4,
        label=f"Trap Actual AF (PSLL = {trap_true_str} dB)",
    )
    ax.plot(
        theta,
        p_safe,
        color="black",
        linestyle="-",
        lw=1.6,
        label=f"Safeguarded SAEA (PSLL = {saea_pso_res.best_true_kpi['psll_db']:.1f} dB)",
    )
    ax.set_xlim(-90, 90)
    ax.set_ylim(-50, 2)
    ax.set_xlabel("Broadside Angle $\\theta$ (deg)")
    ax.set_ylabel("Normalized Array Factor (dB)")
    ax.set_title("B) True Physics Audit: Trap Failure vs. SAEA Success")
    ax.grid(True)
    ax.legend(loc="lower center", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_dir / "fig5_rule_of_2_trap.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TP 1: ML for Linear Antenna Array Optimization (Chapter 02)"
    )
    parser.add_argument("--n-elements", type=int, default=12, help="Even number of array elements (default: 12)")
    parser.add_argument("--n-init", type=int, default=600, help="Initial LHS DoE sample count (default: 600)")
    parser.add_argument("--rounds", type=int, default=6, help="Maximum SAEA infill rounds (default: 6)")
    parser.add_argument("--k-infill", type=int, default=5, help="Elite designs verified per round (default: 5)")
    parser.add_argument("--tol-db", type=float, default=0.25, help="Infill residual stopping tolerance in dB")
    parser.add_argument("--hpbw-max", type=float, default=11.0, help="Max allowed HPBW constraint in degrees")
    parser.add_argument("--pop-size", type=int, default=60, help="GA/PSO population size (default: 60)")
    parser.add_argument("--iters", type=int, default=150, help="GA/PSO iterations per round (default: 150)")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed (default: 42)")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for results & figures")
    args = parser.parse_args()

    tp_root = Path(__file__).resolve().parent.parent
    data_dir = tp_root / "data"
    out_dir = Path(args.out_dir) if args.out_dir else tp_root / "results"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    _configure_plot_style()
    t_start = time.perf_counter()

    print("=" * 78)
    print("  MODULE S3 // CHAPTER 02 — TP 1: ML FOR LINEAR ANTENNA ARRAY OPTIMIZATION")
    print("=" * 78)

    # ------------------------------------------------------------------
    # MILESTONE 1: Authoritative Physics Proxy & Baselines
    # ------------------------------------------------------------------
    sim = LinearArraySimulator(n_elements=args.n_elements)
    x_uni, kpi_uni = sim.uniform_baseline(d=0.5)
    x_chb, kpi_chb = sim.chebyshev_baseline(target_sll_db=25.0, d=0.5)

    print(f"\n[1/5] PHYSICS BASELINES (N={args.n_elements} symmetric broadside array, {sim.spec.dim}D design space)")
    print(f"  Uniform (d=0.50 wl)       : PSLL={kpi_uni['psll_db']:7.2f} dB | HPBW={kpi_uni['hpbw_deg']:5.2f} deg | Dir={kpi_uni['directivity_dbi']:5.2f} dBi")
    print(f"  Dolph-Chebyshev (-25 dB)  : PSLL={kpi_chb['psll_db']:7.2f} dB | HPBW={kpi_chb['hpbw_deg']:5.2f} deg | Dir={kpi_chb['directivity_dbi']:5.2f} dBi")

    # ------------------------------------------------------------------
    # MILESTONE 2: Space-Filling LHS Dataset Generation
    # ------------------------------------------------------------------
    print(f"\n[2/5] DESIGN OF EXPERIMENTS (LHS vs. Random, N_init={args.n_init})")
    csv_path = data_dir / f"tp1_linear_array_lhs_N{args.n_elements}_{args.n_init}.csv"
    t0 = time.perf_counter()
    X_lhs, Y_lhs, df_lhs = generate_dataset(
        sim, n_samples=args.n_init, method="lhs", seed=args.seed, save_path=csv_path
    )
    physics_batch_s = time.perf_counter() - t0
    X_rnd = sample_random(sim.spec.bounds, n_samples=args.n_init, seed=args.seed)

    d_lhs = compute_min_pairwise_distance(X_lhs, sim.spec.bounds)
    d_rnd = compute_min_pairwise_distance(X_rnd, sim.spec.bounds)
    disc_lhs = compute_discrepancy(X_lhs, sim.spec.bounds)
    disc_rnd = compute_discrepancy(X_rnd, sim.spec.bounds)
    print(f"  Saved dataset -> {csv_path}")
    print(f"  LHS eval time ({args.n_init} calls): {physics_batch_s:.3f} s ({physics_batch_s/args.n_init*1e3:.3f} ms/call)")
    print(
        f"  Centered L2 Discrepancy (lower=better): LHS={disc_lhs:.5f} vs Random={disc_rnd:.5f} | "
        f"Min dist: LHS={d_lhs:.4f} vs Random={d_rnd:.4f}"
    )

    plot_baselines_and_doe(sim, x_uni, x_chb, X_lhs, X_rnd, out_dir)

    # ------------------------------------------------------------------
    # MILESTONE 3: Multi-Model Surrogate Benchmark (Paper 04 Table 3)
    # ------------------------------------------------------------------
    print("\n[3/5] MULTI-MODEL SURROGATE BENCHMARK (80/20 Leak-Free Hold-Out Split)")
    X_tr, X_te, Y_tr, Y_te = split_80_20(X_lhs, Y_lhs, test_size=0.20, seed=args.seed)
    best_name, best_model, bench_df = benchmark_and_select(X_tr, X_te, Y_tr, Y_te, random_state=args.seed)
    bench_df.to_csv(out_dir / "surrogate_benchmark.csv", index=False)

    print(
        bench_df[
            ["Model", "PSLL_R2", "PSLL_MAE_dB", "HPBW_R2", "Fit_Time_s", "Pred_Time_s"]
        ].to_string(index=False, float_format=lambda v: f"{v:.4f}")
    )
    print(f"  -> Selected Top Surrogate: {best_name} (PSLL R2 = {bench_df.loc[0, 'PSLL_R2']:.4f})")

    plot_surrogate_benchmark(bench_df, best_model, best_name, X_te, Y_te, out_dir)

    # ------------------------------------------------------------------
    # MILESTONE 4: Closed-Loop Constrained SAEA (PSO & GA)
    # ------------------------------------------------------------------
    print(f"\n[4/5] CLOSED-LOOP CONSTRAINED SAEA (HPBW <= {args.hpbw_max:.1f} deg, k_infill={args.k_infill}, tol={args.tol_db} dB)")
    print("  --- Running SAEA with Particle Swarm Optimization (PSO) ---")
    saea_pso = run_saea(
        simulator=sim,
        n_init=args.n_init,
        max_rounds=args.rounds,
        k_infill=args.k_infill,
        tol_db=args.tol_db,
        hpbw_max=args.hpbw_max,
        optimizer_type="pso",
        pop_size=args.pop_size,
        n_iters=args.iters,
        seed=args.seed,
        initial_data=(X_lhs, Y_lhs),
        verbose=True,
    )
    saea_pso.history_df.to_csv(out_dir / "saea_pso_history.csv", index=False)

    print("\n  --- Running SAEA with Real-Coded Genetic Algorithm (GA) ---")
    saea_ga = run_saea(
        simulator=sim,
        n_init=args.n_init,
        max_rounds=args.rounds,
        k_infill=args.k_infill,
        tol_db=args.tol_db,
        hpbw_max=args.hpbw_max,
        optimizer_type="ga",
        pop_size=args.pop_size,
        n_iters=args.iters,
        seed=args.seed + 50,
        initial_data=(X_lhs, Y_lhs),
        verbose=True,
    )
    saea_ga.history_df.to_csv(out_dir / "saea_ga_history.csv", index=False)

    plot_saea_convergence(saea_pso.history_df, saea_ga.history_df, args.tol_db, out_dir)

    # ------------------------------------------------------------------
    # MILESTONE 5: Pareto Front, Rule-of-2 Audit & Speedup Summary
    # ------------------------------------------------------------------
    print("\n[5/5] PARETO FRONT, RULE-OF-2 AUDIT & SPEEDUP REPORT")
    hpbw_caps = np.linspace(8.2, 13.0, 13)
    pareto_cands, pareto_surr_evals = sweep_pareto_front(
        predict_fn=saea_pso.final_surrogate.predict,
        bounds=sim.spec.bounds,
        hpbw_targets=hpbw_caps,
        pop_size=45,
        n_iters=100,
        seed=args.seed,
    )
    pareto_true_dict = sim.evaluate(pareto_cands, count=False)
    pareto_cand_Y = np.column_stack([pareto_true_dict["psll_db"], pareto_true_dict["hpbw_deg"]])

    # Combine verified SAEA-PSO pool + verified Pareto sweep to extract exact Pareto frontier
    all_Y_verified = np.vstack([saea_pso.Y_all, pareto_cand_Y])
    all_X_verified = np.vstack([saea_pso.X_all, pareto_cands])
    pmask = extract_pareto_mask(all_Y_verified[:, 0], all_Y_verified[:, 1])
    pareto_Y = all_Y_verified[pmask]
    pareto_X = all_X_verified[pmask]
    p_order = np.argsort(pareto_Y[:, 1])
    pareto_df = pd.DataFrame(pareto_X[p_order], columns=list(sim.spec.feature_names))
    pareto_df["psll_db"] = pareto_Y[p_order, 0]
    pareto_df["hpbw_deg"] = pareto_Y[p_order, 1]
    pareto_df.to_csv(out_dir / "pareto_front_verified.csv", index=False)

    plot_final_patterns_and_pareto(
        sim,
        x_uni,
        x_chb,
        saea_pso.best_x,
        saea_ga.best_x,
        saea_pso.Y_all,
        pareto_Y,
        args.hpbw_max,
        out_dir,
    )

    # Rule-of-2 Surrogate Exploitation Trap Audit
    trap_info = run_exploitation_trap_demo(sim, hpbw_max=args.hpbw_max, seed=args.seed)
    plot_rule_of_2_trap(sim, trap_info, saea_pso, out_dir)

    # Summary Table
    summary_rows = [
        {
            "Design": "Uniform Baseline (d=0.50 wl)",
            "Pred_PSLL_dB": np.nan,
            "True_PSLL_dB": kpi_uni["psll_db"],
            "True_HPBW_deg": kpi_uni["hpbw_deg"],
            "Directivity_dBi": kpi_uni["directivity_dbi"],
            "Aperture_wl": kpi_uni["aperture_wl"],
        },
        {
            "Design": "Dolph-Chebyshev (-25 dB)",
            "Pred_PSLL_dB": np.nan,
            "True_PSLL_dB": kpi_chb["psll_db"],
            "True_HPBW_deg": kpi_chb["hpbw_deg"],
            "Directivity_dBi": kpi_chb["directivity_dbi"],
            "Aperture_wl": kpi_chb["aperture_wl"],
        },
        {
            "Design": f"SAEA-PSO ({saea_pso.final_surrogate_name})",
            "Pred_PSLL_dB": saea_pso.best_pred_psll,
            "True_PSLL_dB": saea_pso.best_true_kpi["psll_db"],
            "True_HPBW_deg": saea_pso.best_true_kpi["hpbw_deg"],
            "Directivity_dBi": saea_pso.best_true_kpi["directivity_dbi"],
            "Aperture_wl": saea_pso.best_true_kpi["aperture_wl"],
        },
        {
            "Design": f"SAEA-GA ({saea_ga.final_surrogate_name})",
            "Pred_PSLL_dB": saea_ga.best_pred_psll,
            "True_PSLL_dB": saea_ga.best_true_kpi["psll_db"],
            "True_HPBW_deg": saea_ga.best_true_kpi["hpbw_deg"],
            "Directivity_dBi": saea_ga.best_true_kpi["directivity_dbi"],
            "Aperture_wl": saea_ga.best_true_kpi["aperture_wl"],
        },
        {
            "Design": "Rule-of-2 Trap (Unclamped)",
            "Pred_PSLL_dB": trap_info["pred_psll_db"],
            "True_PSLL_dB": trap_info["true_psll_db"],
            "True_HPBW_deg": trap_info["true_hpbw_deg"],
            "Directivity_dBi": trap_info["true_directivity_dbi"],
            "Aperture_wl": np.nan,
        },
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "tp1_summary_report.csv", index=False)

    print("\n--- FINAL DESIGN COMPARISON ---")
    print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print("\n--- OPTIMAL SAEA-PSO DESIGN VECTOR ---")
    for name, val in zip(sim.spec.feature_names, saea_pso.best_x):
        print(f"  {name:<6s} = {val:.4f}")

    print("\n--- COMPUTATIONAL SPEEDUP & RULE-OF-2 AUDIT ---")
    print(
        f"  SAEA-PSO Surrogate Evaluations : {saea_pso.total_surrogate_evals:,d}\n"
        f"  SAEA-PSO True Physics Calls    : {saea_pso.total_true_evals:,d}\n"
        f"  Simulation Reduction Factor    : {saea_pso.simulation_reduction_factor:.1f}x\n"
        f"  Rule-of-2 Hallucination Gap    : {trap_info['hallucination_gap_db']:.2f} dB "
        f"(Pred {trap_info['pred_psll_db']:.2f} dB vs True {trap_info['true_psll_db']:.2f} dB, "
        f"{trap_info['out_of_bounds_dims']} OOD dims)\n"
        f"  Verified Pareto Front Size     : {len(pareto_df)} non-dominated arrays\n"
        f"  Total End-to-End Runtime       : {time.perf_counter() - t_start:.2f} s\n"
        f"  Outputs & Plots Saved In       : {out_dir}"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
