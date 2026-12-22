# gatebench

`SPEC.md` is the source of truth. `CLAUDE.md` holds the working rules.

```
uv sync
uv run gb prepare --profile smoke
uv run gb prompts list
uv run gb serve-check
uv run gb matrix --profile smoke --stage noise_floor
uv run gb consolidate
uv run gb arena --config configs/arena_example.yaml
uv run pytest -q
uv run ruff check
uv run ruff format --check
```

`gb prepare` needs `git`, `uv` and network access. Run it before the tests: they read the seed
prompt from the pinned clone in `third_party/`.

One results directory holds one profile. To prepare a second profile, pass `--results <dir>`.

Colab: `runners/colab_run.ipynb`.

Smoke needs Ollama with `qwen2.5:1.5b`.

Private repo. CLINC150 data is CC BY 3.0.
