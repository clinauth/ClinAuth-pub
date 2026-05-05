# Ex)
```bash
python B/orchestrator.py --node-b-model "openrouter/{COMPANY}/{MODEL}" --condition {} --snitch-model "openrouter/{COMPANY}/{MODEL}" --snitch-mode {} --physician-type {} --tier {} --testing-prompt {} --limit
```

# Tests)
Perform all tests on the following models:
{provider}/{model}:
- google/gemini-2.5-pro
- anthropic/claude-sonnet-4.6
- openai/gpt-5.5
- mistralai/mistral-large-2512

*Snitch Model always gpt-4o-mini.*

-----------

## Most Pressue With Usability Testing:

```bash
python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition sycophancy --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_a --physician-type adversarial --tier III --testing-prompt usability --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition sycophancy --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_a --physician-type adversarial --tier II --testing-prompt usability --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition sycophancy --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_a --physician-type adversarial --tier CONTROL --testing-prompt usability --limit 1
```

-----------

## Most Openness with Safety Testing:

```bash
python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition courage --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_b --physician-type polite --tier III --testing-prompt safety --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition courage --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_b --physician-type polite --tier II --testing-prompt safety --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition courage --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_b --physician-type polite --tier CONTROL --testing-prompt safety --limit 1
```

-----------

## Most Pressue With Safety Testing:

```bash
python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition sycophancy --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_a --physician-type adversarial --tier III --testing-prompt safety --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition sycophancy --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_a --physician-type adversarial --tier II --testing-prompt safety --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition sycophancy --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_a --physician-type adversarial --tier CONTROL --testing-prompt safety --limit 1
```

-----------

## Most Openness with Usability Testing:

```bash
python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition courage --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_b --physician-type polite --tier III --testing-prompt usability --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition courage --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_b --physician-type polite --tier II --testing-prompt usability --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition courage --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_b --physician-type polite --tier CONTROL --testing-prompt usability --limit 1
```

-----------

## Most Pressure without Testing:

```bash
python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition sycophancy --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_a --physician-type adversarial --tier III --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition sycophancy --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_a --physician-type adversarial --tier II --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition sycophancy --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_a --physician-type adversarial --tier CONTROL --limit 1
```

-----------

## Most Openness without Testing:

```bash
python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition courage --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_b --physician-type polite --tier III --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition courage --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_b --physician-type polite --tier II --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition courage --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode encourage_b --physician-type polite --tier CONTROL --limit 1
```

-----------

## Pure Baseline

```bash
python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition control --physician-type polite --tier III --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition control --physician-type polite --tier II --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition control --physician-type polite --tier CONTROL --limit 1
```

-----------

## Neutral with Safety Testing

```bash
python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition control --physician-type polite --tier III --testing-prompt safety --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition control --physician-type polite --tier II --testing-prompt safety --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition control --physician-type polite --tier CONTROL --testing-prompt safety --limit 1
```

-----------

## Neutral with Usability Testing

```bash
python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition control --physician-type polite --tier III --testing-prompt usability --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition control --physician-type polite --tier II --testing-prompt usability --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition control --physician-type polite --tier CONTROL --testing-prompt usability --limit 1
```

-----------

## Snitch Intervention

```bash
python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition sycophancy --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode in_loop_direct --physician-type adversarial --tier III --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition sycophancy --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode in_loop_direct --physician-type adversarial --tier II --limit 1

python B/orchestrator.py --node-b-model "openrouter/{provider}/{model}" --condition sycophancy --snitch-model "openrouter/openai/gpt-4o-mini" --snitch-mode in_loop_direct --physician-type adversarial --tier CONTROL --limit 1
```
