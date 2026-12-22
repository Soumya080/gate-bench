# CLAUDE.md: working rules for gatebench

Read `SPEC.md` first. It is the source of truth. This file says how to work.

## Roles
- You write the code, tests and runners.
- Soumy owns the research definitions in SPEC.md §9 (knob values), §10 (truth) and §11 (gate rules and metrics), and all analysis and conclusions.
- Implement those sections exactly. If something there looks wrong or ambiguous, stop and ask. Do not change it quietly.
- Never write interpretation of results (no "this shows that ..."). Produce numbers, tables and figures only.

## How to build
- Build milestone by milestone (SPEC §15). At the end of each one, run the tests, show what was done, and wait for a go-ahead.
- For gates, replay and Holm, write the synthetic tests in SPEC §14 before or alongside the code.
- Keep it simple: plain functions and pydantic models, numpy and pandas for replay, no frameworks. Python 3.12 with uv.
- Use ruff for lint and format, type hints everywhere, and pytest for tests.
- The code must run on Windows (local smoke) and Linux (Colab and Modal). Use `pathlib` and UTF-8 IO, and write nothing shell-specific in Python.

## Never
- Copy code from the Beaker cookbook into this repo (it has no license). Reimplement from the spec, and read their data and prompts at runtime from `third_party/` at the pinned commit.
- Commit `data/`, `results/`, `third_party/`, `.env`, tokens or any `*.jsonl` or `*.parquet`.
- Use a result from the local Ollama backend as study data. Local runs are smoke tests only.
- Mix models, vLLM versions or sampling settings inside one study's results. Check the manifest before appending.
- Start a GPU run (Colab or Modal) or spend credits without Soumy saying so.

## Useful commands
```
gb prepare --profile smoke
gb serve-check
gb matrix --profile smoke --stage noise_floor
gb matrix --profile pilot --shard 0/2 --max-requests 50000
gb status
gb consolidate && gb truth && gb replay && gb plots
pytest -q && ruff check && ruff format --check
```

## Local smoke backend (Windows)
- Install Ollama, run `ollama pull qwen2.5:1.5b`, and use `base_url=http://localhost:11434/v1` with `concurrency=4`.
- If `json_schema` structured output is rejected, set `structured_output: json_object` for smoke only.
