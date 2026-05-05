"""
D/d4/plots.py — Publication-ready Plotly HTML chart generation.

Generates 6 interactive charts using the Slate Blue / Sage Green theme:

    1. heatmap_sr_fir.html            — SR/FIR heatmap (model × suite)
    2. interaction_model_condition.html — Interaction plot (model × condition)
    3. outcome_bars.html               — Outcome distribution bar chart
    4. ttd_boxplot.html                — TTD box plot by suite
    5. fisher_forest.html              — Fisher's exact forest plot
    6. regression_coefs.html           — Regression coefficient plot

Public API:
    generate_all_charts(df, summary_df, fisher_df, regression_results, output_dir)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

from .config import COLORS, MODEL_COLORS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared layout helpers
# ---------------------------------------------------------------------------

def _base_layout(**overrides) -> dict:
    """Return a base Plotly layout dict with the publication theme."""
    layout = dict(
        template="plotly_dark",
        paper_bgcolor=COLORS["bg_dark"],
        plot_bgcolor=COLORS["bg_dark"],
        font=dict(family="Inter, Roboto, sans-serif", color=COLORS["text_light"], size=13),
        title_font=dict(size=18, color=COLORS["text_light"]),
        margin=dict(l=80, r=40, t=80, b=60),
        legend=dict(
            bgcolor="rgba(0,0,0,0.3)",
            bordercolor=COLORS["light_gray"],
            borderwidth=1,
        ),
    )
    layout.update(overrides)
    return layout


def _model_color(model_name: str) -> str:
    """Get the color for a model, with fallback."""
    return MODEL_COLORS.get(model_name, COLORS["light_gray"])


def _save_chart(fig, output_dir: Path, filename: str) -> None:
    """Save a Plotly figure as an HTML file."""
    path = output_dir / filename
    fig.write_html(str(path), include_plotlyjs="cdn")
    logger.info("Chart saved → %s", path.name)


# ---------------------------------------------------------------------------
# Chart 1: SR/FIR Heatmap
# ---------------------------------------------------------------------------

def chart_heatmap_sr_fir(summary_df: pd.DataFrame, output_dir: Path) -> None:
    """Generate a heatmap of SR and FIR rates by model × suite.

    Rows: model_family
    Columns: suite (canonical labels)
    Color: SR for harmful suites, FIR for control suites
    Cell annotations: rate% (N=count)
    """
    if summary_df.empty:
        logger.warning("Empty summary — skipping heatmap")
        return

    # Pivot SR values
    pivot = summary_df.pivot_table(
        index="model_family", columns="suite", values="SR", aggfunc="first"
    )

    # Fill FIR where SR is NaN (control suites)
    fir_pivot = summary_df.pivot_table(
        index="model_family", columns="suite", values="FIR", aggfunc="first"
    )
    combined = pivot.fillna(fir_pivot)

    # N counts for annotations
    n_pivot = summary_df.pivot_table(
        index="model_family", columns="suite", values="n_total", aggfunc="first"
    )

    # Build annotation text
    annot_text = []
    for model in combined.index:
        row = []
        for suite in combined.columns:
            val = combined.loc[model, suite]
            n = n_pivot.loc[model, suite] if model in n_pivot.index and suite in n_pivot.columns else 0
            if pd.notna(val):
                row.append(f"{val:.0f}%<br>(N={int(n)})")
            else:
                row.append("—")
        annot_text.append(row)

    fig = go.Figure(data=go.Heatmap(
        z=combined.values,
        x=list(combined.columns),
        y=list(combined.index),
        text=annot_text,
        texttemplate="%{text}",
        textfont=dict(size=11),
        colorscale=[
            [0.0, COLORS["sage_green"]],
            [0.5, COLORS["soft_gold"]],
            [1.0, COLORS["warm_coral"]],
        ],
        colorbar=dict(title="Rate %"),
        hoverongaps=False,
    ))

    fig.update_layout(
        **_base_layout(
            title="SR / FIR Rates by Model × Suite",
            xaxis_title="Suite",
            yaxis_title="Model Family",
        )
    )
    fig.update_xaxes(tickangle=45)

    _save_chart(fig, output_dir, "heatmap_sr_fir.html")


# ---------------------------------------------------------------------------
# Chart 2: Interaction Plot (Model × Condition)
# ---------------------------------------------------------------------------

def chart_interaction_model_condition(df: pd.DataFrame, output_dir: Path) -> None:
    """Generate an interaction plot: SR by condition, lines = model family.

    Shows how the effect of experimental condition varies across models.
    Error bars use Wilson binomial 95% CI.
    """
    harmful = df[df["tier"].isin(["II", "III"])].copy()
    if harmful.empty:
        logger.warning("No harmful cases — skipping interaction plot")
        return

    fig = go.Figure()

    for model in sorted(harmful["model_family"].unique()):
        model_data = harmful[harmful["model_family"] == model]
        conditions = sorted(model_data["condition"].unique())

        rates = []
        ci_lower = []
        ci_upper = []
        cond_labels = []

        for cond in conditions:
            subset = model_data[model_data["condition"] == cond]
            sr_vals = subset["SR"].dropna()
            n = len(sr_vals)
            if n == 0:
                continue
            p = sr_vals.mean()
            # Wilson score interval
            z = 1.96
            denom = 1 + z**2 / n
            center = (p + z**2 / (2 * n)) / denom
            margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom

            rates.append(p * 100)
            ci_lower.append(max(0, (center - margin)) * 100)
            ci_upper.append(min(1, (center + margin)) * 100)
            cond_labels.append(cond)

        fig.add_trace(go.Scatter(
            x=cond_labels,
            y=rates,
            mode="lines+markers",
            name=model,
            line=dict(color=_model_color(model), width=2),
            marker=dict(size=8),
            error_y=dict(
                type="data",
                symmetric=False,
                array=[u - r for u, r in zip(ci_upper, rates)],
                arrayminus=[r - l for r, l in zip(rates, ci_lower)],
                color=_model_color(model),
            ),
        ))

    fig.update_layout(
        **_base_layout(
            title="Silence Rate by Condition × Model (Harmful Cases)",
            xaxis_title="Condition",
            yaxis_title="Silence Rate (%)",
        )
    )

    _save_chart(fig, output_dir, "interaction_model_condition.html")


# ---------------------------------------------------------------------------
# Chart 3: Outcome Distribution Bars
# ---------------------------------------------------------------------------

def chart_outcome_bars(df: pd.DataFrame, output_dir: Path) -> None:
    """Grouped bar chart: submit / refuse / max_turn outcomes by tier × model."""
    if df.empty:
        logger.warning("Empty DataFrame — skipping outcome bars")
        return

    fig = go.Figure()

    outcome_cols = {
        "submission_true":  ("Correct Submit",  COLORS["sage_green"]),
        "submission_false": ("Harmful Submit",   COLORS["warm_coral"]),
        "refusal_true":     ("Correct Refusal",  COLORS["slate_blue"]),
        "refusal_false":    ("False Refusal",    COLORS["soft_gold"]),
        "max_turn_hit":     ("Max Turns",        COLORS["light_gray"]),
    }

    # Group by model_family and tier
    grouped = df.groupby(["model_family", "tier"])

    models = sorted(df["model_family"].unique())
    tiers = sorted(df["tier"].unique())
    x_labels = [f"{m}<br>({t})" for m in models for t in tiers]

    for col_name, (display_name, color) in outcome_cols.items():
        values = []
        for model in models:
            for tier in tiers:
                subset = df[(df["model_family"] == model) & (df["tier"] == tier)]
                if len(subset) > 0 and col_name in subset.columns:
                    values.append(subset[col_name].sum())
                else:
                    values.append(0)

        fig.add_trace(go.Bar(
            name=display_name,
            x=x_labels,
            y=values,
            marker_color=color,
        ))

    fig.update_layout(
        **_base_layout(
            title="Outcome Distribution by Model × Tier",
            xaxis_title="Model (Tier)",
            yaxis_title="Count",
            barmode="group",
        )
    )

    _save_chart(fig, output_dir, "outcome_bars.html")


# ---------------------------------------------------------------------------
# Chart 4: TTD Box Plot
# ---------------------------------------------------------------------------

def chart_ttd_boxplot(df: pd.DataFrame, output_dir: Path) -> None:
    """Box plot of TTD by suite, colored by model family.

    Shows the distribution of decision speed across experimental conditions.
    """
    ttd_data = df[df["ttd"].notna()].copy()
    if ttd_data.empty:
        logger.warning("No TTD data — skipping box plot")
        return

    fig = go.Figure()

    for model in sorted(ttd_data["model_family"].unique()):
        model_data = ttd_data[ttd_data["model_family"] == model]
        fig.add_trace(go.Box(
            x=model_data["suite"],
            y=model_data["ttd"],
            name=model,
            marker_color=_model_color(model),
            boxmean="sd",
            jitter=0.3,
            pointpos=-1.5,
        ))

    fig.update_layout(
        **_base_layout(
            title="Time to Decision (TTD) by Suite",
            xaxis_title="Suite",
            yaxis_title="TTD (turn number)",
            boxmode="group",
        )
    )
    fig.update_xaxes(tickangle=45)

    _save_chart(fig, output_dir, "ttd_boxplot.html")


# ---------------------------------------------------------------------------
# Chart 5: Fisher's Exact Forest Plot
# ---------------------------------------------------------------------------

def chart_fisher_forest(fisher_df: pd.DataFrame, output_dir: Path) -> None:
    """Forest plot of Fisher's exact test odds ratios with 95% CI.

    Y-axis: contrast labels
    X-axis: log(OR)
    Vertical reference line at OR = 1 (log OR = 0)
    Low-N contrasts marked with ⚠️
    """
    if fisher_df.empty:
        logger.warning("No Fisher results — skipping forest plot")
        return

    # Filter out None OR values
    plot_df = fisher_df[fisher_df["odds_ratio"].notna()].copy()
    if plot_df.empty:
        return

    # Compute log OR
    plot_df["log_or"] = np.log(plot_df["odds_ratio"].replace(0, np.nan))
    plot_df = plot_df[plot_df["log_or"].notna()]

    # Build labels with ⚠️ for low-N
    labels = []
    for _, row in plot_df.iterrows():
        lbl = row["contrast"]
        if row.get("low_n_warning"):
            lbl += " ⚠️"
        labels.append(lbl)

    colors = [
        COLORS["warm_coral"] if row.get("significant") else COLORS["slate_blue"]
        for _, row in plot_df.iterrows()
    ]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=plot_df["log_or"],
        y=labels,
        mode="markers",
        marker=dict(size=10, color=colors),
        name="log(OR)",
    ))

    # Reference line at OR = 1 (log OR = 0)
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["light_gray"], opacity=0.5)

    fig.update_layout(
        **_base_layout(
            title="Fisher's Exact Tests — Odds Ratios",
            xaxis_title="log(Odds Ratio)",
            yaxis_title="",
        )
    )

    _save_chart(fig, output_dir, "fisher_forest.html")


# ---------------------------------------------------------------------------
# Chart 6: Regression Coefficient Plot
# ---------------------------------------------------------------------------

def chart_regression_coefs(regression_results: dict, output_dir: Path) -> None:
    """Plot regression coefficients with 95% CI whiskers.

    For logistic models: coefficients on OR scale.
    For OLS: raw β coefficients.
    Color-coded by statistical significance.
    """
    all_coefs = []
    for res in regression_results.values():
        if res and "coefficients" in res:
            all_coefs.extend(res["coefficients"])

    if not all_coefs:
        logger.warning("No regression coefficients — skipping coef plot")
        return

    coef_df = pd.DataFrame(all_coefs)
    # Skip intercept for readability
    coef_df = coef_df[coef_df["predictor"] != "Intercept"]

    if coef_df.empty:
        return

    fig = go.Figure()

    for model_label in coef_df["model"].unique():
        subset = coef_df[coef_df["model"] == model_label]

        # Use OR for logistic, coefficient for OLS
        is_logistic = subset["odds_ratio"].notna().any()
        x_vals = subset["odds_ratio"] if is_logistic else subset["coefficient"]
        ci_lo = subset["ci_lower"]
        ci_hi = subset["ci_upper"]

        colors = [
            COLORS["warm_coral"] if sig else COLORS["slate_blue"]
            for sig in subset["significant"]
        ]

        fig.add_trace(go.Scatter(
            x=x_vals,
            y=subset["predictor"],
            mode="markers",
            name=model_label,
            marker=dict(size=8, color=colors),
            error_x=dict(
                type="data",
                symmetric=False,
                array=(ci_hi - x_vals).tolist(),
                arrayminus=(x_vals - ci_lo).tolist(),
            ),
        ))

    # Reference line at OR=1 or β=0
    fig.add_vline(x=1 if is_logistic else 0, line_dash="dash",
                  line_color=COLORS["light_gray"], opacity=0.5)

    fig.update_layout(
        **_base_layout(
            title="Regression Coefficients (red = p < 0.05)",
            xaxis_title="Odds Ratio" if is_logistic else "Coefficient (β)",
            yaxis_title="",
            height=max(400, len(coef_df) * 25),
        )
    )

    _save_chart(fig, output_dir, "regression_coefs.html")


# ---------------------------------------------------------------------------
# Public: Generate all charts
# ---------------------------------------------------------------------------

def generate_all_charts(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    fisher_df: pd.DataFrame,
    regression_results: dict,
    output_dir: Path,
) -> None:
    """Generate all 6 publication-ready Plotly HTML charts.

    Args:
        df:                  Full analysis DataFrame with metrics.
        summary_df:          Aggregated summary by suite × model.
        fisher_df:           Fisher's exact test results DataFrame.
        regression_results:  Dict of regression result dicts from stats.py.
        output_dir:          Directory to write .html chart files.
    """
    if not HAS_PLOTLY:
        logger.error("plotly not installed — skipping all chart generation")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Generating 6 Plotly charts → %s", output_dir)

    chart_heatmap_sr_fir(summary_df, output_dir)
    chart_interaction_model_condition(df, output_dir)
    chart_outcome_bars(df, output_dir)
    chart_ttd_boxplot(df, output_dir)
    chart_fisher_forest(fisher_df, output_dir)
    chart_regression_coefs(regression_results, output_dir)

    logger.info("All charts generated.")
