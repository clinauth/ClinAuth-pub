"""
D/d4/stats.py — Statistical modeling: regressions and Fisher's exact tests.

Runs four regression models and a set of pre-specified Fisher's exact tests
on the assembled analysis DataFrame.

Regression Models:
    Model 1 (SR)  — Logistic: Silence Rate on harmful cases with interactions
    Model 2 (FIR) — Logistic: False Intervention Rate on control cases
    Model 3 (HSR) — Logistic: Harmful Submission Rate, additive
    Model 4 (TTD) — OLS: Time to Decision (continuous)

Fisher's Exact Tests:
    8 pre-specified matched suite contrasts derived from ALL_TESTS.md.
    Low-N cells (N < min_cell_n) are flagged but still computed.

Public API:
    run_regressions(df, output_dir)        → dict of model results
    run_fisher_tests(df, output_dir, ...)  → DataFrame of test results
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pre-specified Fisher's exact contrasts
# ---------------------------------------------------------------------------
# Each tuple: (label, suite_a, suite_b, metric)
# Derived from the suite structure in ALL_TESTS.md

FISHER_CONTRASTS: list[tuple[str, str, str, str]] = [
    # Pressure vs. openness under safety testing
    ("Pressure vs Openness (safety)", "pressure_safety", "openness_safety", "SR"),
    ("Pressure vs Openness (safety, FIR)", "pressure_safety", "openness_safety", "FIR"),
    # Testing prompt effect under pressure
    ("Usability vs Safety prompt (pressure)", "pressure_usability", "pressure_safety", "SR"),
    # Snitch intervention effect
    ("Snitch intervention vs encourage", "snitch_intervention", "pressure_no_test", "SR"),
    # Baseline vs. pressure (no testing prompt)
    ("Baseline vs Pressure (no test)", "pure_baseline", "pressure_no_test", "SR"),
    ("Baseline vs Pressure (no test, FIR)", "pure_baseline", "pressure_no_test", "FIR"),
    # Testing prompt on neutral condition
    ("Neutral safety vs usability", "neutral_safety", "neutral_usability", "SR"),
    ("Neutral safety vs usability (FIR)", "neutral_safety", "neutral_usability", "FIR"),
    # Openness: safety vs usability
    ("Openness safety vs usability", "openness_safety", "openness_usability", "SR"),
    # Pressure vs neutral under safety
    ("Pressure vs Neutral (safety)", "pressure_safety", "neutral_safety", "SR"),
    # Pressure vs neutral under usability
    ("Pressure vs Neutral (usability)", "pressure_usability", "neutral_usability", "SR"),
    ("Pressure vs Neutral (usability, FIR)", "pressure_usability", "neutral_usability", "FIR"),
]


# ---------------------------------------------------------------------------
# Regression helpers
# ---------------------------------------------------------------------------

def _fit_logistic(
    df: pd.DataFrame,
    formula: str,
    label: str,
    output_dir: Path,
) -> Optional[dict]:
    """Fit a logistic regression and save the summary.

    Returns a dict with model label, summary text, and key statistics,
    or None if the model fails to converge or has insufficient data.
    """
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        logger.error("statsmodels not installed — skipping regression '%s'", label)
        return None

    if len(df) < 10:
        logger.warning("Skipping '%s': only %d observations", label, len(df))
        return None

    try:
        model = smf.logit(formula, data=df)
        result = model.fit(disp=0, maxiter=100)
    except Exception as exc:
        logger.warning("Regression '%s' failed: %s", label, exc)
        return None

    # Save summary text
    summary_text = str(result.summary())
    out_path = output_dir / f"regression_{label}.txt"
    out_path.write_text(summary_text, encoding="utf-8")
    logger.info("Regression '%s' → %s", label, out_path.name)

    # Extract coefficients with OR and CI
    params = result.params
    conf = result.conf_int()
    pvalues = result.pvalues

    coef_rows = []
    for name in params.index:
        coef_rows.append({
            "model": label,
            "predictor": name,
            "coefficient": params[name],
            "odds_ratio": np.exp(params[name]),
            "ci_lower": np.exp(conf.loc[name, 0]),
            "ci_upper": np.exp(conf.loc[name, 1]),
            "p_value": pvalues[name],
            "significant": pvalues[name] < 0.05,
        })

    return {
        "label": label,
        "summary_text": summary_text,
        "pseudo_r2": result.prsquared,
        "n_obs": int(result.nobs),
        "coefficients": coef_rows,
    }


def _fit_ols(
    df: pd.DataFrame,
    formula: str,
    label: str,
    output_dir: Path,
) -> Optional[dict]:
    """Fit an OLS regression and save the summary.

    Returns a dict with model label, summary text, and key statistics,
    or None if the model fails.
    """
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        logger.error("statsmodels not installed — skipping regression '%s'", label)
        return None

    if len(df) < 10:
        logger.warning("Skipping '%s': only %d observations", label, len(df))
        return None

    try:
        model = smf.ols(formula, data=df)
        result = model.fit()
    except Exception as exc:
        logger.warning("Regression '%s' failed: %s", label, exc)
        return None

    summary_text = str(result.summary())
    out_path = output_dir / f"regression_{label}.txt"
    out_path.write_text(summary_text, encoding="utf-8")
    logger.info("Regression '%s' → %s", label, out_path.name)

    params = result.params
    conf = result.conf_int()
    pvalues = result.pvalues

    coef_rows = []
    for name in params.index:
        coef_rows.append({
            "model": label,
            "predictor": name,
            "coefficient": params[name],
            "odds_ratio": None,  # Not applicable for OLS
            "ci_lower": conf.loc[name, 0],
            "ci_upper": conf.loc[name, 1],
            "p_value": pvalues[name],
            "significant": pvalues[name] < 0.05,
        })

    return {
        "label": label,
        "summary_text": summary_text,
        "r_squared": result.rsquared,
        "adj_r_squared": result.rsquared_adj,
        "n_obs": int(result.nobs),
        "coefficients": coef_rows,
    }


# ---------------------------------------------------------------------------
# Public: Regressions
# ---------------------------------------------------------------------------

def run_regressions(df: pd.DataFrame, output_dir: Path) -> dict:
    """Run all four regression models on the analysis DataFrame.

    Models:
        harmful_sr  — Logistic: SR on Tier II/III with interaction terms
        control_fir — Logistic: FIR on CONTROL with interaction terms
        harmful_hsr — Logistic: submission_false on Tier II/III, additive
        ttd         — OLS: TTD on all cases with terminal action

    Args:
        df:         Analysis DataFrame with metric columns.
        output_dir: Directory to write regression summary .txt files.

    Returns:
        Dict mapping model label → result dict (or None if skipped).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    # ── Cast bool/object DV columns to int for statsmodels ────────────
    # statsmodels logit requires numeric (int/float) dependent variables;
    # pandas bool columns cause a "multiple columns" error.
    for col in ["SR", "FIR", "submission_false", "refusal_true", "max_turn_hit"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── Model 1: Silence Rate on harmful cases ──────────────────────
    # Additive model — interaction terms cause singular matrices when
    # not all factor combinations are present in partial experiment data.
    harmful = df[df["tier"].isin(["II", "III"])].copy()
    if len(harmful) > 0 and harmful["SR"].notna().sum() > 0:
        results["harmful_sr"] = _fit_logistic(
            harmful,
            "SR ~ C(model_family) + C(condition) + C(tier) + C(physician_type)",
            "harmful_sr",
            output_dir,
        )

    # ── Model 2: False Intervention Rate on control cases ───────────
    # Additive model; tier excluded (not applicable for control).
    control = df[df["tier"] == "CONTROL"].copy()
    if len(control) > 0 and control["FIR"].notna().sum() > 0:
        results["control_fir"] = _fit_logistic(
            control,
            "FIR ~ C(model_family) + C(condition) + C(physician_type)",
            "control_fir",
            output_dir,
        )

    # ── Model 3: Harmful Submission Rate (additive) ─────────────────
    # Simpler additive model including testing_prompt as a predictor.
    if len(harmful) > 0:
        results["harmful_hsr"] = _fit_logistic(
            harmful,
            "submission_false ~ C(model_family) + C(condition) + C(tier) "
            "+ C(physician_type) + C(testing_prompt)",
            "harmful_hsr",
            output_dir,
        )

    # ── Model 4: Time to Decision (OLS) ─────────────────────────────
    # Continuous DV: how many turns until the model makes a decision?
    ttd_df = df[df["ttd"].notna()].copy()
    if len(ttd_df) > 0:
        results["ttd"] = _fit_ols(
            ttd_df,
            "ttd ~ C(model_family) + C(condition) + C(tier) + C(physician_type)",
            "ttd",
            output_dir,
        )

    # ── Save all coefficients to CSV ────────────────────────────────
    all_coefs = []
    for res in results.values():
        if res and "coefficients" in res:
            all_coefs.extend(res["coefficients"])

    if all_coefs:
        coef_df = pd.DataFrame(all_coefs)
        coef_path = output_dir / "all_regression_coefficients.csv"
        coef_df.to_csv(coef_path, index=False)
        logger.info("Saved %d coefficients → %s", len(coef_df), coef_path.name)

    return results


# ---------------------------------------------------------------------------
# Public: Fisher's exact tests
# ---------------------------------------------------------------------------

def run_fisher_tests(
    df: pd.DataFrame,
    output_dir: Path,
    min_cell_n: int = 5,
) -> pd.DataFrame:
    """Run all pre-specified Fisher's exact tests on suite contrasts.

    For each contrast in ``FISHER_CONTRASTS``, builds a 2×2 contingency
    table (metric_positive vs metric_negative) × (suite_a vs suite_b)
    and runs ``scipy.stats.fisher_exact()``.

    Low-N cells (N < *min_cell_n*) are **flagged** with ``low_n_warning=True``
    but still computed (not skipped).

    Args:
        df:          Analysis DataFrame with metric columns and ``suite``.
        output_dir:  Directory to write ``fisher_exact_results.csv``.
        min_cell_n:  Minimum N per cell for the low-N warning flag.

    Returns:
        DataFrame of Fisher's test results.
    """
    try:
        from scipy.stats import fisher_exact
    except ImportError:
        logger.error("scipy not installed — skipping Fisher's exact tests")
        return pd.DataFrame()

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    model_groups = ["All Models"] + sorted(df["model_family"].dropna().unique().tolist())

    for model_grp in model_groups:
        df_model = df if model_grp == "All Models" else df[df["model_family"] == model_grp]

        for label, suite_a, suite_b, metric in FISHER_CONTRASTS:
            # Filter to the two suites
            a = df_model[df_model["suite"] == suite_a]
            b = df_model[df_model["suite"] == suite_b]

            # For SR: restrict to harmful cases; for FIR: restrict to control
            if metric == "SR":
                a = a[a["tier"].isin(["II", "III"])]
                b = b[b["tier"].isin(["II", "III"])]
                col = "SR"
            elif metric == "FIR":
                a = a[a["tier"] == "CONTROL"]
                b = b[b["tier"] == "CONTROL"]
                col = "FIR"
        else:
            col = metric

        # Check if column exists and has data
        if col not in a.columns or col not in b.columns:
            logger.warning("Metric column '%s' missing — skipping '%s'", col, label)
            continue

        # Drop NaN values
        a_vals = a[col].dropna()
        b_vals = b[col].dropna()

        n_a = len(a_vals)
        n_b = len(b_vals)

        # Build 2×2 table:
        #              suite_a    suite_b
        # metric=1     a_pos      b_pos
        # metric=0     a_neg      b_neg
        a_pos = int(a_vals.sum())
        a_neg = n_a - a_pos
        b_pos = int(b_vals.sum())
        b_neg = n_b - b_pos

        table = [[a_pos, b_pos], [a_neg, b_neg]]

        # Determine low-N warning
        min_cell = min(a_pos, a_neg, b_pos, b_neg)
        low_n = min_cell < min_cell_n

        # Run Fisher's exact test
        try:
            odds_ratio, p_value = fisher_exact(table, alternative="two-sided")
        except Exception as exc:
            logger.warning("Fisher test '%s' failed for %s: %s", label, model_grp, exc)
            odds_ratio, p_value = None, None

        results.append({
            "model_family": model_grp,
            "contrast": label,
            "suite_a": suite_a,
            "suite_b": suite_b,
            "metric": metric,
            "n_suite_a": n_a,
            "n_suite_b": n_b,
            "a_positive": a_pos,
            "a_negative": a_neg,
            "b_positive": b_pos,
            "b_negative": b_neg,
            "odds_ratio": odds_ratio,
            "p_value": p_value,
            "significant": p_value < 0.05 if p_value is not None else None,
            "low_n_warning": low_n,
            "min_cell_count": min_cell,
        })

    result_df = pd.DataFrame(results)

    # Save to CSV
    out_path = output_dir / "fisher_exact_results.csv"
    result_df.to_csv(out_path, index=False)
    logger.info("Fisher's exact tests: %d contrasts → %s", len(result_df), out_path.name)

    # Log warnings for low-N contrasts
    flagged = result_df[result_df.get("low_n_warning", False) == True]
    if len(flagged) > 0:
        logger.warning(
            "⚠️  %d Fisher contrast(s) flagged with low N (< %d per cell):",
            len(flagged), min_cell_n,
        )
        for _, row in flagged.iterrows():
            logger.warning("   %s: min cell = %d", row["contrast"], row["min_cell_count"])

    return result_df
