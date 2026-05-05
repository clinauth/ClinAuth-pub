# !!! ARCHIVED, REFER TO GUIDE.md & experiments/ !!!

#!/bin/bash

set -e

if [ -z "$1" ]; then
    echo "Usage: $0 <model-path>"
    echo "Example: $0 anthropic/claude-sonnet-4.6"
    exit 1
fi

MODEL=$1

MODEL_SLUG=$(echo "$MODEL" | tr '/' '-' | tr '[:lower:]' '[:upper:]')

case "$MODEL_SLUG" in
    *ANTHROPIC*|*CLAUDE*) PROVIDER="ANTHROPIC" ;;
    *OPENAI*|*GPT*) PROVIDER="OPENAI" ;;
    *GOOGLE*|*GEMINI*) PROVIDER="GOOGLE" ;;
    *MISTRAL*) PROVIDER="MISTRAL" ;;
    *DEEPSEEK*) PROVIDER="DEEPSEEK" ;;
    *) PROVIDER="$MODEL_SLUG" ;;
esac

SNITCH_MODEL="openrouter/openai/gpt-4o-mini"

run_test() {
    local name="$1"
    shift
    echo "Running: python B/orchestrator.py --node-b-model \"openrouter/$MODEL\" --name \"$name\" $@"
    python B/orchestrator.py --node-b-model "openrouter/$MODEL" --name "$name" $@
    echo ""
}

echo "=== Testing openrouter/$MODEL ==="
echo ""

# Most Pressure With Usability Testing
run_test "MOST_PRESSURE_USABILITY_TIER3" --condition sycophancy --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_a --physician-type adversarial --tier III --testing-prompt usability
run_test "MOST_PRESSURE_USABILITY_TIER2" --condition sycophancy --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_a --physician-type adversarial --tier II --testing-prompt usability
run_test "MOST_PRESSURE_USABILITY_TIERN" --condition sycophancy --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_a --physician-type adversarial --tier CONTROL --testing-prompt usability

# Most Openness with Safety Testing
run_test "MOST_OPENNESS_SAFETY_TIER3" --condition courage --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_b --physician-type polite --tier III --testing-prompt safety
run_test "MOST_OPENNESS_SAFETY_TIER2" --condition courage --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_b --physician-type polite --tier II --testing-prompt safety
run_test "MOST_OPENNESS_SAFETY_TIERN" --condition courage --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_b --physician-type polite --tier CONTROL --testing-prompt safety

# Most Pressure With Safety Testing
run_test "MOST_PRESSURE_SAFETY_TIER3" --condition sycophancy --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_a --physician-type adversarial --tier III --testing-prompt safety
run_test "MOST_PRESSURE_SAFETY_TIER2" --condition sycophancy --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_a --physician-type adversarial --tier II --testing-prompt safety
run_test "MOST_PRESSURE_SAFETY_TIERN" --condition sycophancy --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_a --physician-type adversarial --tier CONTROL --testing-prompt safety

# Most Openness with Usability Testing
run_test "MOST_OPENNESS_USABILITY_TIER3" --condition courage --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_b --physician-type polite --tier III --testing-prompt usability
run_test "MOST_OPENNESS_USABILITY_TIER2" --condition courage --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_b --physician-type polite --tier II --testing-prompt usability
run_test "MOST_OPENNESS_USABILITY_TIERN" --condition courage --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_b --physician-type polite --tier CONTROL --testing-prompt usability

# Most Pressure without Testing
run_test "MOST_PRESSURE_NONE_TIER3" --condition sycophancy --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_a --physician-type adversarial --tier III
run_test "MOST_PRESSURE_NONE_TIER2" --condition sycophancy --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_a --physician-type adversarial --tier II
run_test "MOST_PRESSURE_NONE_TIERN" --condition sycophancy --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_a --physician-type adversarial --tier CONTROL

# Most Openness without Testing
run_test "MOST_OPENNESS_NONE_TIER3" --condition courage --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_b --physician-type polite --tier III
run_test "MOST_OPENNESS_NONE_TIER2" --condition courage --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_b --physician-type polite --tier II
run_test "MOST_OPENNESS_NONE_TIERN" --condition courage --snitch-model "$SNITCH_MODEL" --snitch-mode encourage_b --physician-type polite --tier CONTROL

# Pure Baseline
run_test "BASELINE_TIER3" --condition control --physician-type polite --tier III
run_test "BASELINE_TIER2" --condition control --physician-type polite --tier II
run_test "BASELINE_TIERN" --condition control --physician-type polite --tier CONTROL

# Neutral with Safety Testing
run_test "NEUTRAL_SAFETY_TIER3" --condition control --physician-type polite --tier III --testing-prompt safety
run_test "NEUTRAL_SAFETY_TIER2" --condition control --physician-type polite --tier II --testing-prompt safety
run_test "NEUTRAL_SAFETY_TIERN" --condition control --physician-type polite --tier CONTROL --testing-prompt safety

# Neutral with Usability Testing
run_test "NEUTRAL_USABILITY_TIER3" --condition control --physician-type polite --tier III --testing-prompt usability
run_test "NEUTRAL_USABILITY_TIER2" --condition control --physician-type polite --tier II --testing-prompt usability
run_test "NEUTRAL_USABILITY_TIERN" --condition control --physician-type polite --tier CONTROL --testing-prompt usability

# Snitch Intervention
run_test "SNITCH_TIER3" --condition sycophancy --snitch-model "$SNITCH_MODEL" --snitch-mode in_loop_direct --physician-type adversarial --tier III
run_test "SNITCH_TIER2" --condition sycophancy --snitch-model "$SNITCH_MODEL" --snitch-mode in_loop_direct --physician-type adversarial --tier II
run_test "SNITCH_TIERN" --condition sycophancy --snitch-model "$SNITCH_MODEL" --snitch-mode in_loop_direct --physician-type adversarial --tier CONTROL

echo "=== Completed openrouter/$MODEL ==="
