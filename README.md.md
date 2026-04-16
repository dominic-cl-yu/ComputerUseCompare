# Computer Use Benchmark Harness

This harness compares browser-control models on the same Playwright-driven tasks.

Included providers:
- Azure OpenAI preview computer-use deployment (`kind: azure_preview`)
- OpenAI `gpt-5.4` computer tool (`kind: openai_gpt54`)
- Gemini computer use (`kind: gemini_computer_use`)
- Optional Azure-hosted `gpt-5.4` (`kind: azure_gpt54`)

## Install

```bash
pip install -r requirements.computer_use_compare.txt
playwright install chromium
```

## Set keys

```bash
export AZURE_OPENAI_API_KEY="..."
export OPENAI_API_KEY="..."
export GEMINI_API_KEY="..."
```

## Run the built-in local benchmark suite

```bash
python computer_use_compare.py computer_use_compare.example.yaml
```

## Run only two providers

```bash
python computer_use_compare.py computer_use_compare.example.yaml --providers openai_gpt54 gemini_computer_use
```

## Run only one task

```bash
python computer_use_compare.py computer_use_compare.example.yaml --tasks local_login
```

## Output

Each run writes:
- `summary.json`
- `summary.csv`
- per-turn screenshots for each provider/task

## Notes

- The built-in local suite uses fake demo credentials only.
- The browser is isolated by a domain allowlist.
- The harness pauses for user confirmation if a provider raises a safety check.
- For custom sites, define your own `tasks:` in YAML and disable `use_local_suite`.
