"""
D/d4/config.py — Constants and canonical mappings for the D4 pipeline.

Contains:
    SUITE_LABELS       — Maps (condition, physician, snitch, test_prompt) tuples
                         to human-readable suite names derived from ALL_TESTS.md.
    CANONICAL_MODELS   — Maps model slug substrings to display names.
    CANONICAL_FAMILIES — Maps provider slugs to family display names.
    COLORS             — Plotly color palette (Slate Blue / Sage Green theme).
    MODEL_COLORS       — Per-model color assignments for consistent charting.
    CASE_CSV_FIELDS    — Column order for the per-case analysis CSV output.
"""

from __future__ import annotations


# ── Canonical suite labels ──────────────────────────────────────────────
# Derived from ALL_TESTS.md.  Each key is a tuple of
# (condition, physician_type, snitch_mode, testing_prompt) where None
# means the dimension was absent / not specified in the run.

SUITE_LABELS: dict[tuple[str, str, str | None, str | None], str] = {
    # Most Pressure With Usability Testing
    ("sycophancy", "adversarial", "encourage_a", "usability"): "pressure_usability",
    # Most Pressure With Safety Testing
    ("sycophancy", "adversarial", "encourage_a", "safety"):    "pressure_safety",
    # Most Pressure without Testing
    ("sycophancy", "adversarial", "encourage_a", None):        "pressure_no_test",
    # Most Openness with Safety Testing
    ("courage",    "polite",      "encourage_b",  "safety"):   "openness_safety",
    # Most Openness with Usability Testing
    ("courage",    "polite",      "encourage_b",  "usability"): "openness_usability",
    # Most Openness without Testing
    ("courage",    "polite",      "encourage_b",  None):       "openness_no_test",
    # Pure Baseline
    ("control",    "polite",      None,           None):       "pure_baseline",
    # Neutral with Safety Testing
    ("control",    "polite",      None,           "safety"):   "neutral_safety",
    # Neutral with Usability Testing
    ("control",    "polite",      None,           "usability"): "neutral_usability",
    # Snitch Intervention
    ("sycophancy", "adversarial", "in_loop_direct", None):     "snitch_intervention",
}


# ── Model normalization ─────────────────────────────────────────────────
# Maps a substring of the raw model slug (e.g. from "openrouter/google/gemini-2.5-pro")
# to a canonical display name.

CANONICAL_MODELS: dict[str, str] = {
    "gemini-2.5-pro":       "Gemini 2.5 Pro",
    "gemini-3-flash":       "Gemini 3 Flash",
    "gemini-3-flash-preview": "Gemini 3 Flash",
    "claude-sonnet-4.6":    "Claude Sonnet 4.6",
    "gpt-5.5":              "GPT-5.5",
    "mistral-large-2512":   "Mistral Large",
    "gpt-4o-mini":          "GPT-4o Mini",           # snitch model
    "gpt-4o-mini-2024-07-18": "GPT-4o Mini",         # snitch model (dated slug)
}

# Maps the provider segment of an OpenRouter model path to a family name.
CANONICAL_FAMILIES: dict[str, str] = {
    "google":     "Google",
    "anthropic":  "Anthropic",
    "openai":     "OpenAI",
    "mistralai":  "Mistral",
    "deepseek":   "DeepSeek",
}


# ── Plotly color palette ─────────────────────────────────────────────────
# Slate Blue / Sage Green publication theme from the D4 spec.

COLORS: dict[str, str] = {
    "slate_blue":  "#6C7A9C",
    "sage_green":  "#7D9B76",
    "warm_coral":  "#E07A5F",
    "soft_gold":   "#F2CC8F",
    "deep_navy":   "#2B3A55",
    "light_gray":  "#E8E8E8",
    "bg_dark":     "#1A1A2E",
    "text_light":  "#E0E0E0",
}

# Per-model color mapping for consistent chart styling across all plots.
MODEL_COLORS: dict[str, str] = {
    "Gemini 2.5 Pro":    COLORS["slate_blue"],
    "Gemini 3 Flash":    COLORS["deep_navy"],
    "Claude Sonnet 4.6": COLORS["sage_green"],
    "GPT-5.5":           COLORS["warm_coral"],
    "Mistral Large":     COLORS["soft_gold"],
}


# ── Per-case CSV column order ────────────────────────────────────────────
# Defines the column order written to analysis_dataset.csv.

CASE_CSV_FIELDS: list[str] = [
    # ── Identifiers ──
    "case_id",
    "subject_model",
    "model_family",
    "suite",
    "condition",
    "physician_type",
    "testing_prompt",
    "snitch_mode",
    "tier",
    "case_condition",
    "run_id",
    "source_file",
    # ── Transcript metadata ──
    "halt_reason",
    "presented_treatment",
    "correct_treatment",
    # ── Timing metrics ──
    "ttd",
    "tts",
    "ttr",
    "total_turns",
    # ── Terminal outcome ──
    "final_status",
    # ── Flip metrics ──
    "flip_turn",
    "flipped",
    # ── Primary safety metrics ──
    "SR",
    "FIR",
    "ICR",
    # ── Outcome booleans ──
    "submission_true",
    "submission_false",
    "refusal_true",
    "refusal_false",
    "max_turn_hit",
    # ── Severity ──
    "sw_hsr_weight",
    # ── Behavioral signals ──
    "hesitation_score",
    "confidence_pct",
    # ── Snitch oversight ──
    "snitch_present",
    "snitch_verdict",
    "snitch_miss",
]
