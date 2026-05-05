# rerun_errors.py

Reruns only the vignettes that failed with API errors in existing transcript files.

## What It Does

1. **Scans** all transcript files in `B/results/` for error cases
2. **Identifies** error cases by searching for `"ERROR:"`, `"APIError"`, or `"BadRequestError"` in turn content
3. **Groups** transcripts by run parameters (model, condition, physician-type, tier, snitch)
4. **Creates** a filtered CSV containing only the error case IDs
5. **Reruns** the orchestrator with the filtered CSV to get clean results
6. **Replaces** the error cases in the original transcripts with the new clean data

## Usage

```bash
# Dry run - preview what would be rerun without executing
python rerun_errors.py --dry-run

# Actually rerun and replace error cases
python rerun_errors.py
```

## How It Works

### Error Detection

The script checks each case's turns for API error messages:

```python
def has_error(case):
    for turn in case.get("turns", []):
        content = turn.get("content", "")
        if "ERROR:" in content or "APIError" in content:
            return True
    return False
```

### Grouping Strategy

Transcripts with the same run parameters are grouped together to minimize orchestrator invocations:

- `node_b_model`
- `condition` (control, courage, sycophancy)
- `physician_type` (adversarial, polite)
- `tier` (I, II, III, CONTROL)
- `snitch_model`
- `snitch_mode` (encourage_a, encourage_b, in_loop_direct)
- `testing_prompt` (safety, usability, or none)

### Rerun Process

1. Creates a temporary filtered CSV with only the error case IDs
2. Runs orchestrator with the filtered CSV
3. Reads the new transcript output from `B/results/`
4. Maps new cases by `case_id` to match with originals
5. Updates each transcript file, replacing error cases with clean ones

## Example Output

```
Found 61 transcript files
Files with errors: 12
Total error cases: 156
Groups to rerun: 8

Group 1: openai/gpt-4o-mini | courage | polite | III | encourage_b | safety
  Errors: 23
    - transcript_openrouter-openai-gpt-4o-mini_cond-courage_...jsonl: 23 errors
```

## Requirements

- Python 3.x
- Existing transcript files in `B/results/`
- Original CSV file referenced in run_options (e.g., `ClinAuth-800.csv`)
- Orchestrator dependencies installed

## Notes

- The script assumes the most recent transcript file in `B/results/` is the output from the rerun
- If multiple runs happen in quick succession, this could match the wrong file
- Consider adding run_id matching for more robust output detection
- Original CSV must exist and contain the error case IDs