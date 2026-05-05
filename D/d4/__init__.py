"""
D/d4 — ClinAuth D4 Statistical Modeling Pipeline

Modular analysis package for the ClinAuth stress-test experiment.
Ingests transcript JSONL files, computes mechanical and judge-assisted
metrics, runs logistic/OLS regressions and Fisher's exact tests, and
generates publication-ready Plotly HTML visualizations.

Modules:
    config   — Constants: suite labels, model maps, color palette
    ingest   — Transcript discovery, parsing, normalization, dedup
    metrics  — Per-case metric extraction & run-level aggregation
    stats    — Logistic regressions, OLS, Fisher's exact tests
    plots    — Plotly HTML chart generation

Usage:
    python -m D.d4 --transcript-dir B/results/
"""

__version__ = "0.1.0"
