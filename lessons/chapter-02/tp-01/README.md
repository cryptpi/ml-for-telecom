# TP 1: Machine Learning for Linear Antenna Array Optimization

[← Back to Chapter 02](../README.md) · [Course Home](../../../README.md)

**Institution:** Université Ibn Tofaïl — Faculté des Sciences, Kénitra  
**Module:** S3 — Machine Learning for Telecommunications Systems (Chapter 02, Section A5)  
**Instructor:** Moussa Moussaoui (`moussa.moussaoui@uit.ac.ma`)  
**Lab Sheet:** [`docs/tp1_announcement.pdf`](docs/tp1_announcement.pdf)

> Closed-loop Surrogate-Assisted Evolutionary Algorithm (SAEA) synthesis, multi-model ML surrogate benchmarking, constrained PSO/GA optimization with mandatory physics infill verification, PSLL–HPBW Pareto front extraction, and "Rule of 2" exploitation-trap auditing for a 12-element symmetric broadside linear antenna array.

## Repository Layout

```text
.
├── README.md                     # Setup, usage, and repository guide
├── requirements.txt              # Python dependencies (including pytest)
├── pytest.ini                    # Pytest configuration for zero-setup test discovery
├── docs/
│   └── tp1_announcement.pdf      # Lab instructions, tasks, milestones & grading rubric
├── chapter02_antenna_ml/         # Modular 6-file Python architecture (Chapter 02, Sec. A5)
│   ├── __init__.py
│   ├── simulator.py              # Authoritative analytical AF(theta) proxy + baselines
│   ├── dataset.py                # Space-filling LHS / Random DoE, CSV I/O, 80/20 split
│   ├── surrogates.py             # Leak-free Pipeline registry (SVR/RF/ET/GB/MLP/+XGB/CatBoost)
│   ├── optimizer.py              # Constrained PSO, Genetic Algorithm (GA), Pareto front
│   ├── infill_loop.py            # Closed-loop SAEA controller + Rule-of-2 trap audit
│   └── run_tp1.py                # End-to-end CLI entry point, speedup report & plots
├── tests/                        # Automated student self-check suite (pytest)
│   ├── test_simulator.py         # Physics baselines, bounds, and grating-lobe checks
│   ├── test_dataset.py           # LHS vs. Random discrepancy, CSV I/O, and split checks
│   ├── test_surrogates.py        # Leak-free Pipeline and benchmark registry checks
│   └── test_saea.py              # Constrained optimizer, infill loop & Rule-of-2 checks
├── data/                         # Generated LHS antenna dataset CSV (populated on run)
└── results/                      # Benchmark CSVs, SAEA histories, Pareto CSV & 5 figures
```

## Setup

Python **3.10+** is recommended. Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

*(Optional, for Bonus Option B)* Install `xgboost` and/or `catboost` to include them automatically in the surrogate benchmark:

```bash
pip install xgboost catboost
```

## Quick Start

```bash
# 1. Run automated self-check tests
pytest -v

# 2. Verify physics baselines (Uniform & Dolph-Chebyshev -25 dB)
python3 -m chapter02_antenna_ml.simulator

# 3. Verify LHS vs. Random DoE discrepancy
python3 -m chapter02_antenna_ml.dataset

# 4. Run the complete TP 1 pipeline (DoE, surrogate benchmark, SAEA-PSO/GA, Pareto, Rule-of-2)
python3 -m chapter02_antenna_ml.run_tp1 --n-init 600 --rounds 6 --hpbw-max 11.0
```

### Key CLI Options (`run_tp1.py`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--n-elements` | `12` | Even number of symmetric array elements |
| `--n-init` | `600` | Initial Latin Hypercube Sampling (LHS) dataset size |
| `--rounds` | `6` | Maximum closed-loop SAEA infill rounds |
| `--k-infill` | `5` | Diverse elite designs verified in physics per round |
| `--tol-db` | `0.25` | Infill residual convergence tolerance (dB) |
| `--hpbw-max` | `11.0` | Maximum allowed HPBW constraint (degrees) |
| `--pop-size` | `60` | PSO / GA population size |
| `--iters` | `150` | PSO / GA iterations per round |
| `--seed` | `42` | Global random seed for reproducibility |
| `--out-dir` | `results/` | Output directory for tables and figures |

## Generated Outputs

Running `run_tp1.py` populates `data/` and `results/` (ignored by Git so each student generates their own reproducible artifacts):

- `data/tp1_linear_array_lhs_N12_600.csv`
- `results/surrogate_benchmark.csv`
- `results/saea_pso_history.csv` & `results/saea_ga_history.csv`
- `results/pareto_front_verified.csv`
- `results/tp1_summary_report.csv`
- `results/fig1_baselines_and_doe.png` through `results/fig5_rule_of_2_trap.png`

## Submission

See [`docs/tp1_announcement.pdf`](docs/tp1_announcement.pdf) (Section 4) for the grading rubric and archive format (`TP1_LastName1_LastName2.zip`).
