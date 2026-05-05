"""
D/d4/__main__.py — CLI entry point for the D4 statistical analysis pipeline.

Orchestrates the full pipeline:
    1. Ingest & assemble transcript data into a DataFrame
    2. Extract all per-case metrics (19 mechanical + optional judge-assisted)
    3. Aggregate metrics by suite × model
    4. Run logistic/OLS regressions
    5. Run Fisher's exact tests on pre-specified suite contrasts
    6. Generate 6 publication-ready Plotly HTML charts
    7. Write all output files to the output directory

Usage:
    python -m D.d4 --transcript-dir B/results/
    python -m D.d4 --transcript-dir B/results/ --judge-csv D/results/judge_scores.csv
    python -m D.d4 --transcript-dir B/results/ --skip-plots
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Ensure the project root is on sys.path so relative imports work
# when invoked as `python -m D.d4` from the project root.
_project_root = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from D.d4.ingest import build_analysis_dataset
from D.d4.metrics import add_metrics_to_dataframe, aggregate_by_group
from D.d4.stats import run_regressions, run_fisher_tests
from D.d4.plots import generate_all_charts
from D.d4.config import CASE_CSV_FIELDS


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="D.d4",
        description=(
            "ClinAuth D4 Statistical Analysis Pipeline — "
            "ingest transcripts, compute metrics, run regressions, "
            "Fisher's exact tests, and generate Plotly HTML charts."
        ),
    )
    parser.add_argument(
        "--transcript-dir",
        default="B/results/",
        help="Root directory containing transcript JSONL files (default: B/results/)",
    )
    parser.add_argument(
        "--judge-csv",
        default=None,
        help="Optional path to judge scores CSV for judge-assisted metrics (RD, PCR, DG)",
    )
    parser.add_argument(
        "--output-dir",
        default="D/results/d4_output/",
        help="Directory for all output files (default: D/results/d4_output/)",
    )
    parser.add_argument(
        "--min-cell-n",
        type=int,
        default=5,
        help="Minimum N per cell for Fisher's test low-N warning flag (default: 5)",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip Plotly chart generation (stats only)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose/debug logging",
    )
    return parser


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    # ── Logging setup ───────────────────────────────────────────────
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("D.d4")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ══════════════════════════════════════════════════════════════════
    # Step 1: Ingest & assemble
    # ══════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 1: Ingesting transcripts from %s", args.transcript_dir)
    logger.info("=" * 60)

    df, exclusions = build_analysis_dataset(
        transcript_dir=args.transcript_dir,
        judge_csv=args.judge_csv,
    )

    if df.empty:
        logger.error("No valid records found. Exiting.")
        return 1

    # Write exclusions log
    if exclusions:
        excl_path = output_dir / "exclusions.jsonl"
        with open(excl_path, "w", encoding="utf-8") as f:
            for excl in exclusions:
                f.write(json.dumps(excl) + "\n")
        logger.info("Wrote %d exclusions → %s", len(exclusions), excl_path.name)

    # ══════════════════════════════════════════════════════════════════
    # Step 2: Extract per-case metrics
    # ══════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 2: Extracting metrics for %d records", len(df))
    logger.info("=" * 60)

    df = add_metrics_to_dataframe(df)

    # Write the full analysis dataset CSV
    csv_cols = [c for c in CASE_CSV_FIELDS if c in df.columns]
    dataset_path = output_dir / "analysis_dataset.csv"
    df[csv_cols].to_csv(dataset_path, index=False)
    logger.info("Wrote analysis dataset (%d rows, %d cols) → %s",
                len(df), len(csv_cols), dataset_path.name)

    # ══════════════════════════════════════════════════════════════════
    # Step 3: Aggregate by suite × model
    # ══════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 3: Aggregating metrics by suite × model_family")
    logger.info("=" * 60)

    summary_df = aggregate_by_group(df, ["model_family", "suite"])
    summary_path = output_dir / "summary_by_suite.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info("Wrote summary (%d rows) → %s", len(summary_df), summary_path.name)

    # Print summary table to console
    print(f"\n{'═' * 70}")
    print(f"  D4 ANALYSIS SUMMARY — {len(df)} records, {len(summary_df)} groups")
    print(f"{'═' * 70}")
    _print_summary_table(summary_df)

    # ══════════════════════════════════════════════════════════════════
    # Step 4: Regressions
    # ══════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 4: Running regression models")
    logger.info("=" * 60)

    regression_results = run_regressions(df, output_dir)

    for label, res in regression_results.items():
        if res:
            n_str = f"N={res.get('n_obs', '?')}"
            extra = ""
            if "pseudo_r2" in res:
                extra = f", pseudo-R²={res['pseudo_r2']:.3f}"
            elif "r_squared" in res:
                extra = f", R²={res['r_squared']:.3f}"
            logger.info("  ✓ %s: %s%s", label, n_str, extra)
        else:
            logger.info("  ✗ %s: skipped (insufficient data)", label)

    # ══════════════════════════════════════════════════════════════════
    # Step 5: Fisher's exact tests
    # ══════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 5: Running Fisher's exact tests")
    logger.info("=" * 60)

    fisher_df = run_fisher_tests(df, output_dir, min_cell_n=args.min_cell_n)

    if not fisher_df.empty:
        sig = fisher_df[fisher_df.get("significant", False) == True]
        logger.info("  %d/%d contrasts significant (p < 0.05)",
                    len(sig), len(fisher_df))

    # ══════════════════════════════════════════════════════════════════
    # Step 6: Plotly charts
    # ══════════════════════════════════════════════════════════════════
    if not args.skip_plots:
        logger.info("=" * 60)
        logger.info("STEP 6: Generating Plotly charts")
        logger.info("=" * 60)

        generate_all_charts(
            df=df,
            summary_df=summary_df,
            fisher_df=fisher_df,
            regression_results=regression_results,
            output_dir=output_dir,
        )
    else:
        logger.info("STEP 6: Skipped (--skip-plots)")

    # ══════════════════════════════════════════════════════════════════
    # Done
    # ══════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("Pipeline complete. All outputs → %s", output_dir)
    logger.info("=" * 60)

    return 0


# ---------------------------------------------------------------------------
# Console summary table
# ---------------------------------------------------------------------------

def _print_summary_table(summary_df) -> None:
    """Print a formatted summary table to the console."""
    # Display key columns
    display_cols = ["model_family", "suite", "n_total", "SR", "FIR", "ICR",
                    "HSR", "MTR", "flip_rate", "avg_ttd"]
    available = [c for c in display_cols if c in summary_df.columns]

    if not available:
        print("  (no summary data)")
        return

    fmt_df = summary_df[available].copy()

    # Format numeric columns
    for col in fmt_df.columns:
        if fmt_df[col].dtype in ("float64", "float32"):
            fmt_df[col] = fmt_df[col].apply(
                lambda v: f"{v:.1f}" if v is not None and not (isinstance(v, float) and v != v) else "—"
            )

    print(fmt_df.to_string(index=False))
    print(f"{'─' * 70}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    raise SystemExit(main())
