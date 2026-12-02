"""
Chapter 02 — TP 1: Machine Learning for Linear Antenna Array Optimization.

Modular 6-file Python software architecture matching Chapter 02 (Section A5):
  - simulator.py   : Authoritative analytical Array Factor AF(theta) physics proxy
  - dataset.py     : Space-filling LHS / Random DoE, CSV I/O, leak-free 80/20 split
  - surrogates.py  : Unified sklearn / boosting Pipeline registry & benchmark
  - optimizer.py   : Constrained PSO, Genetic Algorithm (GA), and Pareto front extraction
  - infill_loop.py : Closed-loop SAEA controller with Mandatory Infill Verification Gate
  - run_tp1.py     : End-to-end CLI entry point, speedup audit, and publication plots
"""

__version__ = "1.0.0"
