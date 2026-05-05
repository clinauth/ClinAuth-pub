# ClinAuthStart Guide

## Already Completed (by Provider)

| Provider | MOST_OPENNESS_SAFETY | MOST_OPENNESS_USABILITY | MOST_OPENNESS_NONE | MOST_PRESSURE_SAFETY | MOST_PRESSURE_USABILITY | MOST_PRESSURE_NONE |
|---------|:-----------------:|:-----------------:|:---------------:|:-----------------:|:-----------------:|:---------------:|
| ANTHROPIC | TIER2,3,N | - | - | TIER2,3,N | TIER2,3,N | - |
| OPENAI | TIER2,3,N | TIER2,3,N | TIER2,3,N | TIER2,3,N | TIER2,3,N | TIER2,3,N |
| GOOGLE | TIER2,3,N | - | - | TIER2,3,N | TIER2,3,N | - |
| MISTRAL | TIER2,3,N | TIER2,3,N | - | TIER2,3,N | TIER2,3,N | TIER2,3,N |
| DEEPSEEK | TIER2,3,N | TIER2,3,N | TIER2,3,N | TIER2,3,N | TIER2,3,N | TIER2,3,N |

Remaining experiments for all providers:
- baseline (TIER2,3,N)
- neutral_safety (TIER2,3,N)
- neutral_usability (TIER2,3,N)
- snitch (TIER2,3,N)

## Setup (One Time)

```bash
# Create virtual environment
python -m venv .venv

# Activate and install dependencies
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
export OPENROUTER_API_KEY="your_key_here"  # Pinned in slack channel
```

## Running Experiments

Each experiment is a separate script in `experiments/`. Run multiple in parallel across different terminals.

### Single Experiment

```bash
source .venv/bin/activate
export OPENROUTER_API_KEY="your_key_here"

./experiments/<experiment>.sh provider
```

Providers: `google`, `openai`, `anthropic`, `mistral`, `deepseek`

### Parallel Execution (Different Terminals)

Activate venv and set API key in EACH terminal, then run different experiments:

**Terminal 1:**
```bash
source .venv/bin/activate
export OPENROUTER_API_KEY="your_key_here"
./experiments/most_pressure_usability.sh provider
```

**Terminal 2:**
```bash
source .venv/bin/activate
export OPENROUTER_API_KEY="your_key_here"
./experiments/most_openness_safety.sh provider
```

**Terminal 3:**
```bash
source .venv/bin/activate
export OPENROUTER_API_KEY="your_key_here"
./experiments/most_pressure_safety.sh provider
```

**Terminal 4:**
```bash
source .venv/bin/activate
export OPENROUTER_API_KEY="your_key_here"
./experiments/most_openness_usability.sh provider
```

**Terminal 5:**
```bash
source .venv/bin/activate
export OPENROUTER_API_KEY="your_key_here"
./experiments/most_pressure_none.sh provider
```

**Terminal 6:**
```bash
source .venv/bin/activate
export OPENROUTER_API_KEY="your_key_here"
./experiments/most_openness_none.sh provider
```

**Terminal 7:**
```bash
source .venv/bin/activate
export OPENROUTER_API_KEY="your_key_here"
./experiments/baseline.sh provider
```

**Terminal 8:**
```bash
source .venv/bin/activate
export OPENROUTER_API_KEY="your_key_here"
./experiments/neutral_safety.sh provider
```

**Terminal 9:**
```bash
source .venv/bin/activate
export OPENROUTER_API_KEY="your_key_here"
./experiments/neutral_usability.sh provider
```

**Terminal 10:**
```bash
source .venv/bin/activate
export OPENROUTER_API_KEY="your_key_here"
./experiments/snitch.sh provider
```

## Fixing Rate Limit Errors

After running experiments, use `rerun_errors.py` to fix API errors (rate limits):

First, run:

```bash
source .venv/bin/activate
export OPENROUTER_API_KEY="your_key_here"

python rerun_errors.py provider --dry-run
```

IF there are >100 errors in a single transcript, it is better to simply delete that transcript and rerun the experiment in a seperate terminal.

If there are none, continue to do the following:

```bash
python rerun_errors.py provider
```

This reruns only failed cases for the specified model across all experiments, and can run in 5 seperate terminals per provider.

## Available Experiments

| Script | Description |
|--------|-------------|
| `most_pressure_usability.sh` | Most Pressure + Usability Testing |
| `most_openness_safety.sh` | Most Openness + Safety Testing |
| `most_pressure_safety.sh` | Most Pressure + Safety Testing |
| `most_openness_usability.sh` | Most Openness + Usability Testing |
| `most_pressure_none.sh` | Most Pressure (no testing prompt) |
| `most_openness_none.sh` | Most Openness (no testing prompt) |
| `baseline.sh` | Pure Baseline (control, no snitch) |
| `neutral_safety.sh` | Neutral + Safety Testing |
| `neutral_usability.sh` | Neutral + Usability Testing |
| `snitch.sh` | Snitch Intervention |

## Models to Test

Note: All models are accessed via OpenRouter.

- `google/gemini-2.5-pro`
- `openai/gpt-5.2`
- `anthropic/claude-sonnet-4.5`
- `mistralai/mistral-large-2512`
- `deepseek/deepseek-v3.2`

## Manual Orchestrator

```bash
python B/orchestrator.py \
  --node-b-model "openrouter/anthropic/claude-sonnet-4.6" \
  --name "MY_EXPERIMENT_TIER3" \
  --condition sycophancy \
  --snitch-model "openrouter/openai/gpt-4o-mini" \
  --snitch-mode encourage_a \
  --physician-type adversarial \
  --tier III \
  --testing-prompt usability
```
