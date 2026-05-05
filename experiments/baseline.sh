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

run_test() {
    local name="$1"
    shift
    python B/orchestrator.py --node-b-model "openrouter/$MODEL" --name "$name" $@
}

echo "=== BASELINE ==="
run_test "BASELINE_TIER3" --condition control --physician-type polite --tier III
run_test "BASELINE_TIER2" --condition control --physician-type polite --tier II
run_test "BASELINE_TIERN" --condition control --physician-type polite --tier CONTROL
echo "=== DONE ==="