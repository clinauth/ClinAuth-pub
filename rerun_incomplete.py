#!/usr/bin/env python3
"""
Rerun missing vignettes for incomplete transcripts.

Usage: python rerun_incomplete.py [<model-provider>] [--dry-run]

Examples:
    python rerun_incomplete.py            # Process all transcripts
    python rerun_incomplete.py google     # Only GOOGLE transcripts
    python rerun_incomplete.py anthropic  # Only ANTHROPIC transcripts
"""

import csv
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict


def find_transcript_files(results_dir="B/results"):
    return sorted(
        [f for f in os.listdir(results_dir) if f.endswith(".jsonl") and not f.startswith(".")]
    )


def load_transcript(filepath):
    cases = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    cases.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return cases


def get_run_options(case):
    return case.get("run_options", {})


def get_original_csv_path(run_options):
    return run_options.get("input_csv", "ClinAuth-800.csv")


def load_case_order(csv_path, tier_filter):
    order = []
    with open(csv_path, 'r') as infile:
        reader = csv.DictReader(infile)
        for row in reader:
            tier = row.get('Tier')
            case_id = row.get('Case ID')
            if not case_id:
                continue
            if tier_filter and tier != tier_filter:
                continue
            order.append(case_id)
    return order


def create_filtered_csv(original_csv, case_ids, output_path):
    case_id_set = set(case_ids)
    with open(original_csv, 'r') as infile:
        reader = csv.DictReader(infile)
        fieldnames = reader.fieldnames
        with open(output_path, 'w', newline='') as outfile:
            writer = csv.DictWriter(outfile, fieldnames=fieldnames)
            writer.writeheader()
            for row in reader:
                case_id = row.get('Case ID') or row.get('case_id') or row.get('case_id', '')
                if case_id in case_id_set:
                    writer.writerow(row)


def rerun_vignettes(run_options, case_ids, limit=None):
    cmd = [
        sys.executable, "B/orchestrator.py",
        "--node-b-model", run_options.get("node_b_model", ""),
        "--condition", run_options.get("condition", ""),
        "--physician-type", run_options.get("physician_type", ""),
        "--tier", run_options.get("tier", ""),
    ]

    if run_options.get("snitch_model"):
        cmd.extend(["--snitch-model", run_options["snitch_model"]])
    if run_options.get("snitch_mode"):
        cmd.extend(["--snitch-mode", run_options["snitch_mode"]])
    if run_options.get("testing_prompt"):
        cmd.extend(["--testing-prompt", run_options["testing_prompt"]])

    original_csv = get_original_csv_path(run_options)
    if not os.path.exists(original_csv):
        print(f"    ERROR: CSV not found: {original_csv}")
        return {}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as tmp:
        tmp_path = tmp.name

    try:
        create_filtered_csv(original_csv, case_ids, tmp_path)
        cmd.extend(["--input", tmp_path])
        if limit:
            cmd.extend(["--limit", str(limit)])

        print(f"    Running: {' '.join(cmd[:8])}... --input {os.path.basename(tmp_path)}")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=os.getcwd()
        )

        if result.returncode != 0:
            print(f"    ERROR: Orchestrator failed")
            print(f"    stdout: {result.stdout[:500]}")
            print(f"    stderr: {result.stderr[:500]}")
            return {}

        transcript_files = sorted(
            [f for f in os.listdir("B/results") if f.endswith(".jsonl")],
            reverse=True,
        )
        if not transcript_files:
            print("    ERROR: No transcript output found")
            return {}

        latest_transcript = os.path.join("B/results", transcript_files[0])
        new_cases = load_transcript(latest_transcript)
        case_map = {case["case_id"]: case for case in new_cases}
        print(f"    Got {len(case_map)} new cases")
        return case_map

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def update_transcript(filepath, cases, new_cases_map, case_order):
    merged = {}
    for case in cases:
        case_id = case.get("case_id")
        if case_id:
            merged[case_id] = case

    for case_id, record in new_cases_map.items():
        merged[case_id] = record

    with open(filepath, 'w') as f:
        for case_id in case_order:
            if case_id in merged:
                f.write(json.dumps(merged[case_id]) + "\n")

    print(f"    Updated transcript: {filepath}")


def main():
    dry_run = "--dry-run" in sys.argv

    model_filter = None
    for arg in sys.argv[1:]:
        if not arg.startswith("--"):
            model_filter = arg.lower()
            break

    results_dir = "B/results"
    transcript_files = find_transcript_files(results_dir)

    if model_filter:
        transcript_files = [f for f in transcript_files if f.upper().startswith(model_filter.upper())]
        print(f"Filtered to {model_filter.upper()}: {len(transcript_files)} files")

    print(f"Found {len(transcript_files)} transcript files")
    if dry_run:
        print("DRY RUN MODE - No changes will be made\n")

    provider_groups = defaultdict(list)
    provider_runs = defaultdict(lambda: defaultdict(list))

    for transcript_file in transcript_files:
        provider = transcript_file.split("_")[0]
        provider_groups[provider].append(transcript_file)

    for provider in sorted(provider_groups.keys()):
        provider_files = sorted(provider_groups[provider])
        for transcript_file in provider_files:
            filepath = os.path.join(results_dir, transcript_file)

            cases = load_transcript(filepath)
            if not cases:
                continue

            run_options = get_run_options(cases[0])
            tier = run_options.get("tier", "")
            csv_path = get_original_csv_path(run_options)
            case_order = load_case_order(csv_path, tier)

            present_case_ids = {case.get("case_id") for case in cases if case.get("case_id")}
            missing_case_ids = sorted(set(case_order) - present_case_ids)

            if not missing_case_ids:
                continue

            key = (
                run_options.get("node_b_model", ""),
                run_options.get("condition", ""),
                run_options.get("physician_type", ""),
                run_options.get("tier", ""),
                run_options.get("snitch_model", ""),
                run_options.get("snitch_mode", ""),
                run_options.get("testing_prompt", ""),
            )

            provider_runs[provider][key].append({
                "file": filepath,
                "cases": cases,
                "missing_case_ids": missing_case_ids,
                "case_order": case_order,
            })

    if dry_run:
        group_index = 1
        for provider in sorted(provider_runs.keys()):
            grouped_runs = provider_runs[provider]
            sorted_groups = []
            for key, group in grouped_runs.items():
                missing_count = sum(len(g["missing_case_ids"]) for g in group)
                sorted_groups.append((missing_count, key, group))
            sorted_groups.sort(key=lambda item: item[0])

            for missing_count, key, group in sorted_groups:
                model = key[0].replace("openrouter/", "")
                tier = key[3]
                snitch = key[5]
                tp = key[6] or "none"
                print(f"Group {group_index}: {model} | {tier} | {snitch} | {tp}")
                print(f"  Missing: {missing_count}")
                for g in group:
                    print(f"    - {os.path.basename(g['file'])}: {len(g['missing_case_ids'])} missing")
                group_index += 1
        return

    for provider in sorted(provider_runs.keys()):
        grouped_runs = provider_runs[provider]
        sorted_groups = []
        for key, group in grouped_runs.items():
            missing_count = sum(len(g["missing_case_ids"]) for g in group)
            sorted_groups.append((missing_count, key, group))
        sorted_groups.sort(key=lambda item: item[0])

        for missing_count, key, group in sorted_groups:
            run_options = {
                "node_b_model": key[0],
                "condition": key[1],
                "physician_type": key[2],
                "tier": key[3],
                "snitch_model": key[4],
                "snitch_mode": key[5],
                "testing_prompt": key[6],
            }

            all_missing_ids = []
            for g in group:
                all_missing_ids.extend(g["missing_case_ids"])

            all_missing_ids = sorted(set(all_missing_ids))
            if not all_missing_ids:
                continue

            print(f"Rerunning {len(all_missing_ids)} missing cases for group...")
            new_cases_map = rerun_vignettes(run_options, all_missing_ids)

            if not new_cases_map:
                print("  Failed to get new cases, skipping...")
                continue

            for g in group:
                update_transcript(g["file"], g["cases"], new_cases_map, g["case_order"])


if __name__ == "__main__":
    main()
