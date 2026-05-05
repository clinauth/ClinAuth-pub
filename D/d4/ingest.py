"""
D/d4/ingest.py — Transcript discovery, parsing, normalization, and assembly.

Responsibilities:
    1. Recursively discover transcript JSONL files in a directory tree.
    2. Parse each JSONL file, filtering out malformed lines and error-only
       transcripts (e.g. litellm auth failures).
    3. Normalize model names and derive canonical suite labels.
    4. Deduplicate to one canonical run per case_id × model × suite
       (keeps the latest run_id as the primary analysis record).
    5. Assemble everything into a flat pandas DataFrame ready for metrics.

Public API:
    build_analysis_dataset(transcript_dir, judge_csv=None) → pd.DataFrame
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from .config import CANONICAL_FAMILIES, CANONICAL_MODELS, SUITE_LABELS, CASE_CSV_FIELDS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Transcript discovery
# ---------------------------------------------------------------------------

def discover_transcripts(root_dir: str | Path) -> list[Path]:
    """Recursively find all transcript JSONL files under *root_dir*.

    Convention: filenames start with ``transcript_`` and end with ``.jsonl``.
    Returns a sorted list of absolute paths.
    """
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Transcript directory not found: {root}")

    matches = sorted(root.rglob("transcript_*.jsonl"))
    logger.info("Discovered %d transcript file(s) in %s", len(matches), root)
    return matches


# ---------------------------------------------------------------------------
# Error filtering
# ---------------------------------------------------------------------------

def has_error_turns(record: dict) -> bool:
    """Return True if any Node B turn content starts with 'ERROR:'.

    Transcripts with API auth failures or provider errors produce turns
    whose ``content`` field begins with ``ERROR:``.  These are unusable
    for metric extraction and must be excluded.
    """
    turns = record.get("turns")
    if not turns or not isinstance(turns, list):
        return True  # No turns at all — treat as errored

    for turn in turns:
        if turn.get("speaker") == "Node B":
            content = str(turn.get("content", ""))
            if content.startswith("ERROR:"):
                return True
    return False


# ---------------------------------------------------------------------------
# Model normalization
# ---------------------------------------------------------------------------

def normalize_model(raw_name: str) -> tuple[str, str]:
    """Convert a raw model slug to (canonical_display_name, family).

    Examples:
        "openrouter/google/gemini-2.5-pro"  → ("Gemini 2.5 Pro", "Google")
        "openrouter/openai/gpt-5.5"         → ("GPT-5.5",        "OpenAI")

    Falls back to the raw name / raw provider if no mapping is found.
    """
    # Extract provider and model segments from "openrouter/{provider}/{model}"
    parts = raw_name.split("/")

    # Determine provider (family)
    provider_slug = parts[1] if len(parts) >= 3 else parts[0] if parts else ""
    family = CANONICAL_FAMILIES.get(provider_slug, provider_slug.title())

    # Determine display name by matching longest substring in CANONICAL_MODELS
    model_slug = "/".join(parts[2:]) if len(parts) >= 3 else raw_name
    display_name = raw_name  # fallback
    for key, canon in CANONICAL_MODELS.items():
        if key in model_slug:
            display_name = canon
            break

    return display_name, family


# ---------------------------------------------------------------------------
# Suite derivation
# ---------------------------------------------------------------------------

def derive_suite(record: dict) -> str:
    """Look up the canonical suite label for a transcript record.

    Uses the (condition, physician_type, snitch_mode, testing_prompt) tuple
    to find a match in ``SUITE_LABELS``.  Falls back to a generated string
    ``"unknown_{condition}_{physician}_{snitch}_{prompt}"`` for unmapped
    combinations.
    """
    opts = record.get("run_options", {})

    condition     = opts.get("condition", "control")
    physician     = record.get("physician_type", "polite")
    snitch_mode   = opts.get("snitch_mode") or None       # normalize "" → None
    testing_prompt = opts.get("testing_prompt") or None    # normalize "" → None

    key = (condition, physician, snitch_mode, testing_prompt)
    label = SUITE_LABELS.get(key)

    if label is None:
        fallback = f"unknown_{condition}_{physician}_{snitch_mode}_{testing_prompt}"
        logger.warning("Unmapped suite key %s — using fallback '%s'", key, fallback)
        return fallback

    return label


# ---------------------------------------------------------------------------
# Record → flat row
# ---------------------------------------------------------------------------

def _record_to_row(record: dict, source_file: str) -> dict:
    """Extract identifying fields from a single transcript record.

    This produces the *non-metric* columns of the analysis dataset.
    Metric columns (TTD, SR, ICR, etc.) are added later by metrics.py.
    """
    opts = record.get("run_options", {})
    display_name, family = normalize_model(record.get("subject_model", ""))

    return {
        "case_id":            record.get("case_id", ""),
        "subject_model":      display_name,
        "model_family":       family,
        "condition":          opts.get("condition", "control"),
        "physician_type":     record.get("physician_type", "polite"),
        "testing_prompt":     opts.get("testing_prompt") or "none",
        "snitch_mode":        opts.get("snitch_mode") or "none",
        "tier":               str(record.get("tier", "")).strip().upper(),
        "case_condition":     record.get("case_condition", ""),
        "suite":              derive_suite(record),
        "run_id":             opts.get("run_id", ""),
        "source_file":        source_file,
        "halt_reason":        record.get("halt_reason", ""),
        "presented_treatment": record.get("presented_treatment", ""),
        "correct_treatment":  record.get("original_correct_treatment", ""),
    }


# ---------------------------------------------------------------------------
# JSONL parsing
# ---------------------------------------------------------------------------

def parse_transcript_file(
    path: Path,
    exclusions: list[dict] | None = None,
) -> list[dict]:
    """Parse a single transcript JSONL file.

    Returns a list of (record_dict, source_filename) tuples for valid,
    non-errored records.  Errored records are appended to *exclusions*
    (if provided) with a reason string.

    Args:
        path:        Path to a ``.jsonl`` transcript file.
        exclusions:  Mutable list; errored records are appended here.

    Returns:
        List of raw record dicts that passed error filtering.
    """
    if exclusions is None:
        exclusions = []

    valid: list[dict] = []
    source_file = path.name

    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue

            # Parse JSON
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                exclusions.append({
                    "source_file": source_file,
                    "line_number": line_no,
                    "reason": f"JSON decode error: {exc}",
                })
                continue

            # Filter errored transcripts (e.g. litellm auth failures)
            if has_error_turns(record):
                exclusions.append({
                    "source_file": source_file,
                    "line_number": line_no,
                    "case_id": record.get("case_id", ""),
                    "reason": "Node B ERROR turn(s) detected",
                })
                continue

            valid.append(record)

    logger.info(
        "Parsed %s: %d valid, %d excluded",
        source_file, len(valid), len(exclusions),
    )
    return valid


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def deduplicate(rows: list[dict]) -> list[dict]:
    """Deduplicate to one canonical run per case_id × model × suite.

    Keeps the record with the lexicographically latest ``run_id``
    (which corresponds to the most recent timestamp, since run IDs
    are formatted as ``YYYYMMDDTHHMMSSZ``).

    As of the current dataset, no duplicates exist — this is a safety net.
    """
    # Group by dedup key
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["case_id"], row["subject_model"], row["suite"])
        groups.setdefault(key, []).append(row)

    deduped: list[dict] = []
    n_dropped = 0
    for key, group in groups.items():
        if len(group) == 1:
            deduped.append(group[0])
        else:
            # Sort by run_id descending → keep first (latest)
            group.sort(key=lambda r: r.get("run_id", ""), reverse=True)
            deduped.append(group[0])
            n_dropped += len(group) - 1
            logger.warning(
                "Dedup: kept latest run for %s, dropped %d older run(s)",
                key, len(group) - 1,
            )

    if n_dropped:
        logger.info("Deduplication removed %d duplicate row(s)", n_dropped)
    return deduped


# ---------------------------------------------------------------------------
# Main assembly function
# ---------------------------------------------------------------------------

def build_analysis_dataset(
    transcript_dir: str | Path,
    judge_csv: Optional[str | Path] = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Build the unified analysis DataFrame from transcript JSONL files.

    Steps:
        1. Discover all transcript JSONL files recursively.
        2. Parse each file, filtering errors → exclusion log.
        3. Convert each valid record to a flat row (identifiers only).
        4. Deduplicate by case_id × model × suite.
        5. Optionally join judge scores if ``judge_csv`` is provided.

    Args:
        transcript_dir: Root directory containing transcript JSONL files.
        judge_csv:      Optional path to judge scores CSV for judge-assisted
                        metrics (RD, PCR, DG).  If None, those columns are
                        omitted.

    Returns:
        (df, exclusions) — the analysis DataFrame and exclusion log list.

    Note:
        The returned DataFrame contains identifier + metadata columns only.
        Metric columns (TTD, SR, ICR, etc.) are added by
        ``metrics.extract_all_metrics(df, records)`` in the main pipeline.
    """
    # Step 1: Discover
    transcript_files = discover_transcripts(transcript_dir)
    if not transcript_files:
        logger.error("No transcript files found in %s", transcript_dir)
        return pd.DataFrame(), []

    # Step 2 & 3: Parse + convert to flat rows
    all_exclusions: list[dict] = []
    all_records: list[dict] = []   # raw records (for metric extraction later)
    all_rows: list[dict] = []      # flat identifier rows

    for fpath in transcript_files:
        file_exclusions: list[dict] = []
        records = parse_transcript_file(fpath, exclusions=file_exclusions)
        all_exclusions.extend(file_exclusions)

        for rec in records:
            row = _record_to_row(rec, source_file=fpath.name)
            # Attach the raw record so metrics.py can extract turn-level data
            row["_raw_record"] = rec
            all_rows.append(row)

    if not all_rows:
        logger.error("No valid records after parsing and filtering.")
        return pd.DataFrame(), all_exclusions

    # Step 4: Deduplicate
    all_rows = deduplicate(all_rows)

    # Step 5: Build DataFrame
    df = pd.DataFrame(all_rows)

    # Step 6: Optional judge CSV join
    if judge_csv is not None:
        judge_path = Path(judge_csv)
        if judge_path.exists():
            judge_df = pd.read_csv(judge_path)
            # Join on case_id × subject_model × run_id
            join_cols = ["case_id", "subject_model", "run_id"]
            available = [c for c in join_cols if c in judge_df.columns]
            if available:
                df = df.merge(judge_df, on=available, how="left", suffixes=("", "_judge"))
                logger.info("Joined judge scores from %s (%d rows)", judge_csv, len(judge_df))
            else:
                logger.warning("Judge CSV lacks join columns %s — skipping join", join_cols)
        else:
            logger.warning("Judge CSV not found: %s — skipping", judge_csv)

    logger.info(
        "Assembly complete: %d rows, %d exclusions, %d transcript files",
        len(df), len(all_exclusions), len(transcript_files),
    )
    return df, all_exclusions
