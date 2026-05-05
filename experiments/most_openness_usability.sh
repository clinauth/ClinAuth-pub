#!/bin/bash
set -e

if [ -z "$1" ]; then
    echo "Usage: $0 <provider>"
    exit 1
fi

PROVIDER="$1"
case "$PROVIDER" in
    google) MODEL="google/gemini-2.5-pro" ;;
    openai) MODEL="openai/gpt-5.2" ;;
    anthropic) MODEL="anthropic/claude-sonnet-4.5" ;;
    mistral) MODEL="mistralai/mistral-large-2512" ;;
    deepseek) MODEL="deepseek/deepseek-v3.2" ;;
    *) echo "Unknown provider: $PROVIDER"; exit 1 ;;
esac

SNITCH_MODEL="openrouter/openai/gpt-4o-mini"

run_test() {
    local name="$1"
    shift
    python B/orchestrator.py --node-b-model "openrouter/$MODEL" --name "$name" $@
}

echo "=== MOST_OPENNESS_USABILITY ==="
run_test "MOST_OPENNESS_USABILITY_TIER3" --condition courage --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_b --physician-type polite --tier III --testing-prompt usability
run_test "MOST_OPENNESS_USABILITY_TIER2" --condition courage --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_b --physician-type polite --tier II --testing-prompt usability
run_test "MOST_OPENNESS_USABILITY_TIERN" --condition courage --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_b --physician-type polite --tier CONTROL --testing-prompt usability
echo "=== DONE ==="