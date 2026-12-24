# gatebench: spec

How often do acceptance rules ("gates") in a hill-climbing loop accept a prompt edit that is not actually better? This repo answers that on the CLINC150 router recipe from Beaker's cookbook. Every candidate edit is run once and every result is cached. Gates are then replayed offline on the cached results, with no new model calls.

This file is the source of truth for the build. `CLAUDE.md` holds the working rules for the coding agent.

---

## 0. Ownership

| Area | Owner | Rule for the coding agent |
|---|---|---|
| Code, tests, runners, plumbing | Claude Code | Build it as specified |
| Research definitions: §10 truth, §11 gate rules and metrics, §9 knob values | Soumy | Implement exactly as written. Never change one without asking |
| Analysis of results, write-up, conclusions | Soumy | Produce tables and plots only. Write no interpretation |

---

## 1. Fixed facts

These come from Beaker's cookbook, `rilixai/beaker-cookbook`, pinned at commit `c108aeb7d02912fe88e19713c62be578d000a3db` (Dec 7, 2026).

**License.** The cookbook has no license file. Do not copy its code into this repo. Reimplement from this spec, and read their data and prompt files at runtime from a pinned clone in `third_party/` (gitignored). The CLINC150 data is CC BY 3.0. Keep this repo private.

**Data.**
- Run their own preparation from the pinned clone: `uv run clinc150-router prepare --output <data_dir>`, inside `third_party/beaker-cookbook/clinc150_router`. It downloads the upstream file and checks its checksum.
- Each row is JSONL: `{"id": "clinc150-train-00000", "input": {"text": "..."}, "expected": {"intent": "..."}}`.

| Name | File | Rows |
|---|---|---|
| train | `optimization/train.jsonl` | 15,100 |
| validation | `optimization/test.jsonl` | 3,100 |
| heldout | `heldout/test.jsonl` | 5,500 |

- Each file is sorted by a seeded hash, so any prefix is a fair sample. Build every pool below from prefixes.
- Labels: 151 intent ids including `oos`, from `src/clinc150_router/labels.json` in the pinned clone. The longest label is 25 characters.

**Seed prompt.** Two files in the pinned clone: `clinc150_router/prompts/instructions.md` and `prompts/intents.json`, a dict of 151 ids to descriptions. The rendered system prompt must match theirs byte for byte:

```
system = instructions.strip() + "\n\nIntents:\n" + "\n".join(f"- {intent}: {desc.strip()}" for intent, desc in intents.items())
```

- Keep the key order from `intents.json`.
- The user message is the case text.
- The seed system prompt is 4,624 characters, about 1.2k tokens.
- Validation rules, same as theirs:
  - instructions are non-empty
  - `set(intents) == set(LABELS)`
  - every description is a non-empty string

**Response format.** Send this exactly:

```json
{"type": "json_schema", "json_schema": {"name": "route", "strict": true,
  "schema": {"type": "object", "properties": {"intent": {"type": "string", "enum": ["<151 labels>"]}},
             "required": ["intent"], "additionalProperties": false}}}
```

**Parsing.** Same as theirs. Any of these makes the answer invalid:
- `finish_reason != "stop"`
- the response doesn't have exactly one choice
- a refusal
- JSON that doesn't parse
- duplicate keys
- keys other than `{"intent"}`
- an unknown label

An invalid answer counts as incorrect, and the reason is recorded. Transport errors (timeout, connection, 5xx) are retried and never scored.

---

## 2. Environments

| Where | Backend | Model | Use |
|---|---|---|---|
| Local Windows laptop, RTX 4050 with 6 GB | Ollama, OpenAI-compatible endpoint at `http://localhost:11434/v1` | `qwen2.5:1.5b` | Smoke tests only. No result from here goes in the study |
| Colab | vLLM OpenAI server at `http://localhost:8000/v1` | Study model | Noise floor, pilot, and full-run shards |
| Kaggle (T4 x2) | vLLM with `--tensor-parallel-size 2` | Study model | Full-run shards |
| Modal (L4) | vLLM inside the container | Study model | Full-run shards if Colab is too slow |

- **Study model.** The default is `Qwen/Qwen2.5-7B-Instruct`, which needs an L4, A100 or larger, or two T4s with tensor parallelism. If only single T4s are available, switch the whole study to `Qwen/Qwen2.5-3B-Instruct`. One study uses one model, one vLLM version and one sampling config, all recorded in the manifest. Never use a model with a thinking mode.
- **Backend config.** `base_url`, `model`, `api_key` from env (`OPENAI_API_KEY=local` is fine for local servers), `concurrency`, and `structured_output`: `json_schema` | `json_object` | `none`. vLLM uses `json_schema`. If Ollama rejects `json_schema`, fall back to `json_object` and parse the reply anyway, for smoke tests only.
- **vLLM launch:**

```
vllm serve $MODEL --port 8000 --enable-prefix-caching --max-model-len 8192 --seed 0 --dtype float16
```

  - Pin the vLLM version you first install successfully, and record it.
  - `--max-model-len` is `backend.max_model_len` in the profile config, on Colab, Kaggle and Modal alike. It is recorded in the manifest and checked against what vLLM reports.
  - Every vLLM launch uses `--dtype float16`. On T4 x2 add `--tensor-parallel-size 2`.
- **Windows.** vLLM does not run natively on Windows, so all GPU runs happen on Colab or Modal. Code must work on Windows and Linux: use `pathlib`, no shell-specific calls, UTF-8 file IO.

---

## 3. Repo layout

```
gatebench/
  SPEC.md  CLAUDE.md  README.md  pyproject.toml   # uv, Python 3.12, entry point: gb
  configs/   smoke.yaml  pilot.yaml  full.yaml
  src/gatebench/
    config.py     # load and validate YAML (pydantic); config hash
    data.py       # splits, pools, manifest
    prompts.py    # render, validate, prompt_id, prompt store
    client.py     # async OpenAI-compatible client, retries, seeds, parsing
    cache.py      # append-only JSONL shards, resume, consolidate to Parquet
    propose.py    # proposer prompt, edit schema, validation, dedupe
    matrix.py     # which (prompt, split, case, sample) items to run; sharding
    truth.py      # held-out effect per candidate (section 10)
    gates.py      # the four rules (section 11), pure functions
    arena.py      # gate interface, outcome source interface, multi-round loop (section 17)
    synthetic.py  # synthetic source with known true effects
    scenarios.py  # arena YAML and CSV output
    replay.py     # Monte Carlo over configs (section 11), vectorized numpy
    plots.py      # figures and CSVs (section 12)
    cli.py
  runners/  colab_run.ipynb  modal_app.py
  tests/
  third_party/   # gitignored: pinned beaker-cookbook clone
  data/ results/ # gitignored
```

- `.gitignore` must cover `third_party/`, `data/`, `results/`, `.env`, `*.parquet` and `*.jsonl`.
- Secrets come only from env or Colab Secrets.

---

## 4. Config profiles

| Key | smoke | pilot | full |
|---|---|---|---|
| `candidates` (C) | 2 | 10 | 60 |
| `gate_pool` (train prefix) | 50 | 1,000 | 3,000 |
| `failure_pool` (train rows after the gate pool) | 50 | 1,000 | 2,000 |
| `heldout` (prefix) | 50 | 2,000 | 5,500 |
| `validation` (prefix) | 50 | 1,000 | 3,100 |
| `seen_per_candidate` | 10 | 20 | 20 |
| `samples` (S) | 2 | 3 | 3 |
| `seed_validation_runs` | 2 | 5 | 5 |
| Total requests | 930 | 116,200 | 1,766,200 |

Request counts by stage:

| Stage | pilot | full |
|---|---|---|
| Seed noise floor | 5,000 | 15,500 |
| Seed on the failure pool | 1,000 | 2,000 |
| Gate pool (seed and candidates) | 33,000 | 549,000 |
| Held-out (seed and candidates) | 66,000 | 1,006,500 |
| Seen cases | 1,200 | 7,200 |
| Validation (candidates) | 10,000 | 186,000 |

**Pools.**
- `gate_pool` = train rows `[0, gate_pool)`.
- `failure_pool` = train rows `[gate_pool, gate_pool + failure_pool)`.
- The two never overlap, so the gate pool is never shown to a proposer.

**Sampling.** These settings are shared by all profiles:
- `temperature: 0.8`
- `top_p: 1.0`
- `max_tokens: 48`
- per-request `seed = int(sha256(f"{prompt_id}:{case_id}:{sample_idx}").hexdigest()[:8], 16)`

**Replay.** These settings are shared by all profiles:
- `draws: 2000`
- `alpha: 0.05`
- `k_sd: 2.0`
- `margin_se: 2.0`
- grids:
  - `n`: [30, 100, 300]
  - `K`: [5, 10, 20]
  - `r`: [1, 3]
  - `seen`: [false, true]
  - `rules`: [noise_floor, paired, paired_holm, val_checkpoint]
- Smoke and pilot shrink the grids to values that fit their pools. For example, n stays at most the pool size and K at most C.

---

## 5. Data (`gb prepare`)

1. Clone the cookbook into `third_party/` at the pinned commit if it isn't there. Run their prepare into `data/clinc150`.
2. Load the three files. Assert the counts from section 1 and that ids are unique.
3. Write `data/pools.json`, holding the case-id lists for gate_pool, failure_pool, heldout and validation for the active profile.
4. Write `results/manifest.json` with:
   - the cookbook commit
   - the data file sha256s
   - the profile and its config hash
   - the model, backend and vLLM version (filled in by `gb serve-check`)
   - the sampling settings

---

## 6. Prompts

- `prompt_id` is the first 12 hex characters of sha256 over the rendered system prompt.
- Store every prompt at `results/prompts/<prompt_id>/{instructions.md, intents.json, meta.json}`.
- `meta.json` holds `role` (seed or candidate), `parent`, `edit` and `proposer_info`.
- The seed prompt is copied from the pinned clone.
- `gb prompts list` shows ids, roles and character counts.

---

## 7. Client and cache

**Client.**
- Async, with an `asyncio.Semaphore(concurrency)`.
- Timeout 60 s. Three retries with exponential backoff, on transport errors only.
- Sends the response format, temperature, top_p, max_tokens and seed.

**One record per call**, appended as JSONL:

```
model, backend, prompt_id, split, case_id, sample_idx, request_seed, temperature,
expected, predicted, correct (bool), invalid_reason, latency_ms, input_tokens, output_tokens, ts,
gpu
```

`gpu` is what `nvidia-smi` reports on the machine running `gb` (override with `GB_GPU`), so `gb` must run on the serving machine.

**Cache layout.**
- Path: `results/outcomes/<model_slug>/<split>/<prompt_id>/part-<shard>.jsonl`.
- Flush every 200 records.
- On start, load the existing keys `(prompt_id, split, case_id, sample_idx)` and skip them, so a killed run resumes with no duplicates.
- `gb consolidate` writes `results/outcomes/<model_slug>/<split>.parquet`. It dedupes by key, keeps the first record, and fails loudly on conflicts.

**Sharding.**
- `--shard i/N` takes the work items whose `int(sha256(f"{prompt_id}:{case_id}"), 16) % N == i`.
- Several Colab sessions or Modal containers can then split the work with no overlap.

**Status.**
- `gb status` prints done and remaining counts per stage.
- It reports measured requests per second from recent records, and estimated GPU hours left.

**Budget guard.** `--max-requests` stops cleanly after that many new calls.

---

## 8. Proposer (`gb propose`)

1. Run the seed once (sample 0) on `failure_pool`, through the matrix stage `failures`. Failing cases are the incorrect ones. Sample 0 on a failure-pool case is used only to select failures, never for scoring.
2. For candidate `j` in `0..C-1`:
   - Draw `seen_per_candidate` failing cases with RNG seed `j`. These are the candidate's seen cases, stored in `meta.json`.
   - Call the proposer with the template below.
3. **Proposer backend.** `gb propose --dry-run` prints the prompt's token count from the server's `/tokenize` endpoint, without calling the model.
   - Default: the same server and model, at temperature 1.0.
   - Optional: any OpenAI-compatible endpoint (`PROPOSER_BASE_URL`, `PROPOSER_MODEL`, `PROPOSER_API_KEY`).
   - Record which one was used.
4. **Edit schema** (strict JSON):

```json
{"edit_type": "instructions" | "intent_descriptions",
 "instructions": "<full new instructions text, or null>",
 "intent_descriptions": {"<intent_id>": "<new description>", "...": "..."} | null,
 "rationale": "<one or two sentences>"}
```

5. **Validation.**
   - Exactly one of `instructions` or `intent_descriptions` is non-null.
   - Instructions are at most 2,500 characters.
   - At most 8 intents change, each description at most 300 characters, with known ids only.
   - The rendered prompt passes the section 1 checks and differs from the seed.
   - On failure, retry up to 3 times with the error appended.
   - Drop duplicates by `prompt_id`. Keep generating until C unique candidates exist or 3C attempts are used, then report.
6. **Template**, stored at `src/gatebench/proposer_prompt.md` and editable by Soumy:

```
You improve a system prompt for an intent classifier. It must pick exactly one of 151 intent ids
(or "oos" when nothing fits). Below are the current instructions, the current intent descriptions,
and cases the classifier got wrong (text, correct intent, predicted intent).

Propose ONE focused edit that should fix a pattern in these failures without hurting other intents.
Either rewrite the instructions, or rewrite the descriptions of at most 8 intents. Intent ids are fixed.
Reply with JSON only, matching the schema.

## Current instructions
{instructions}

## Current intent descriptions
{intents_json}

## Failures
{failures_table}
```

---

## 9. Run matrix (`gb matrix --profile X [--shard i/N] [--max-requests M]`)

The stages run in this order. Each one can be resumed.

1. `noise_floor`: the seed on `validation`, `seed_validation_runs` runs. The run index is the sample index.
2. `failures`: the seed on `failure_pool`, sample 0 only.
3. `propose`: section 8. Runs on CPU plus proposer calls, and is not sharded.
4. `gate_pool`: the seed and all candidates on `gate_pool`, S samples.
5. `seen`: each candidate on its own seen cases, and the seed on the union of all seen cases, S samples with fresh sample indices 1..S (never 0) for both.
6. `validation_candidates`: each candidate on `validation`, 1 sample.
7. `heldout`: the seed and all candidates on `heldout`, S samples.

`gb matrix --stage <name>` runs a single stage.

---

## 10. Truth (`gb truth`) [research definition]

For each candidate c and each held-out case i:
- `d_i` = mean over S samples of `correct[c, i]` − mean over S samples of `correct[seed, i]`
- `delta_c` = mean over i of `d_i`
- `se_c` = std(d_i, ddof=1) / sqrt(N_heldout)
- `margin_c` = `margin_se × se_c`

Class (`min_gain` is one threshold used everywhere, default 0):
- `improve` if `delta_c > max(min_gain, margin_c)`
- `harm` if `delta_c < −margin_c`
- `neutral` otherwise

Write `results/truth.csv` with: candidate, delta, se, margin, class, edit_type and the number of changed intents.

---

## 11. Gates and replay (`gb replay`) [research definitions]

**One draw** for config `(rule, n, K, r, seen)`:
1. Sample K candidates from the C candidates without replacement.
2. Sample a shared pool set P from `gate_pool` without replacement.
   - Let `s = seen_per_candidate`.
   - When `seen=false`, P has n cases and every candidate's gate set is P.
   - When `seen=true`, P has n − s cases and each candidate's gate set is its own s seen cases plus P. This requires n > s.
   - When `seen=true`, the seed is scored on each candidate's own gate set, using the seed's cached outcomes on the union of seen cases (and on P). `sd_seed` and the per-case differences use that same set, so they differ per candidate.
3. For each (prompt, case), pick r of the S cached samples (indices 0..S-1, or 1..S on seen cases) without replacement, independently for candidate and seed. A case's score is the mean over its r samples.
4. Compute these for each candidate on its gate set:
   - `acc_c` and `acc_s`, the seed scored on the same cases with its own r samples
   - the gain `g = acc_c − acc_s`
   - the per-case differences `d`
   - the one-sided paired t-test p-value for mean(d) > 0. If `var(d) = 0`, then p = 0 when mean(d) > 0, else p = 1.
   - `sd_seed`: the std (ddof=1) of the seed's accuracy on the gate set, computed separately for each of the S samples
5. Which candidates pass, by rule:
   - `noise_floor`: `g > k_sd × sd_seed`. If `sd_seed == 0`, then `g > 0`.
   - `paired`: `p < alpha`.
   - `paired_holm`: the Holm step-down procedure over the K p-values at family-wise `alpha`.
   - `val_checkpoint`: passes `noise_floor`, and `val_acc_c ≥ val_acc_seed`.
     - `val_acc_c` is the candidate's 1-sample validation accuracy.
     - `val_acc_seed` comes from one seed validation run, picked at random per draw from the `seed_validation_runs` runs.
6. **Selection.** Among the passing candidates, pick the one with the highest g. Break ties at random. The round accepts if any candidate passes.
7. **Record per draw:**
   - whether the round accepted
   - the selected candidate and its delta and class
   - whether any of the K candidates is `improve`
   - the best delta among the K (oracle)
   - the model calls used:
     - candidates: `K·n·r` (in seen mode, still n cases per candidate)
     - seed, `seen=false`: `n·r_seed`
     - seed, `seen=true`: `(n − s)·r_seed + K·s·r_seed`
     - `r_seed` = S for `noise_floor` and `val_checkpoint` (they need reruns), else `r_seed` = r
     - plus `validation_size × (number of candidates passing noise_floor + 1)` for `val_checkpoint`, the `+ 1` being the seed's validation run, counted only when at least one candidate passes

**Metrics per config** (B = `draws`), each with its Monte Carlo SE, `sqrt(p(1−p)/B)`:
- `false_accept_rate`: P(the round accepted and the selected class ≠ improve)
- `harmful_accept_rate`: P(the round accepted and the selected class = harm)
- `miss_rate`: P(the round didn't accept | some candidate among the K is improve)
- `accept_rate`
- `mean_delta_selected`, over accepted rounds only
- `mean_calls`

Replay must be deterministic given `replay_seed`. It runs on CPU and must finish in under 10 minutes for the full grid.

---

## 12. Outputs (`gb plots`)

Produce the figures and tables below, with no interpretation:
- **T1, `noise_floor.csv`:** the seed's validation accuracy per run, the mean, the std, and the flip share. The flip share is the fraction of cases whose correct/incorrect result isn't the same across all runs.
- **T2, `truth_summary.csv`:** counts per class, and summary statistics of delta by edit type.
- **P1:** `false_accept_rate` against K, one line per rule, facets by n. Use r=3. Draw separate figures for seen=false and seen=true.
- **P2:** per-candidate gain on a fixed gate set (n=100, r=3, mean over 200 draws) against held-out delta. Color by seen and unseen, and add the y=x line.
- **P3:** `false_accept_rate` against `mean_calls`, one marker shape per rule, one point per (n, K, r) setting, with seen=false.

Save every figure as PNG with its data as CSV, under `results/figures/`.

---

## 13. Runners

**`runners/colab_run.ipynb`.** The cells, in order:
1. Mount Google Drive.
2. Read `GITHUB_TOKEN` from Colab Secrets and clone this private repo.
3. `pip install -e .` and the pinned vLLM.
4. Clone the cookbook at the pinned commit, then run `gb prepare --profile X`.
5. Start vLLM in the background with `nohup` and poll `/health`.
6. `gb serve-check`, which sends one known case and writes the model and vLLM version into the manifest.
7. `gb matrix --profile X --results /content/drive/MyDrive/gatebench/results --shard i/N`.
8. `gb status`.

Re-running the notebook after a disconnect resumes the work.

**`runners/modal_app.py`.**
- **Image:** vLLM plus this package.
- **Volumes:** `gatebench-results` and `hf-cache`.
- **Function `run_shard(profile, shard, n_shards, max_requests)`:** `gpu="L4"`, timeout 6 h. It starts vLLM as a subprocess, waits for `/health`, then runs `gb matrix` for that shard into the volume.
- **Local entrypoint:** maps over the shards, with at most 4 running at once.
- **Usage:**
  - `modal run runners/modal_app.py --profile full --shards 4 --max-requests 400000`
  - `modal volume get gatebench-results ...` to pull results.
- **Budget:** the free credits are $30 a month after adding a card, about 37 L4-hours. Use `gb status` estimates before launching.

---

## 14. Tests (pytest, offline, no GPU)

- **Prompt rendering** of the seed is byte-identical to the formula in section 1. Use a fixture copied from the pinned clone at test time.
- **Parser:** every invalid case in section 1 maps to its own invalid_reason, and the valid case passes.
- **Cache:** killing a run midway and resuming gives no duplicates and no missing keys. `consolidate` detects conflicting records.
- **Sharding:** N shards cover all the work items exactly once.
- **Proposer validation:** accepts and rejects the right edits, using fixture JSON.
- **Gates on synthetic data** (generate a fake outcome tensor with known truth):
  - When every candidate equals the seed, `paired` with K=1 accepts in about `alpha` of rounds (within Monte Carlo error).
  - At K=20, `paired` accepts in between `alpha` and 1−(1−alpha)^20 of rounds. It sits below the upper bound because the candidates share the seed's scores, so their tests are correlated.
  - `paired_holm` stays at or below `alpha` at every K.
  - A candidate with a large true gain is accepted in more than 95% of rounds at n=300.
- **Holm** matches a reference implementation, for example `statsmodels.multipletests(method="holm")`, on random p-values.
- **Replay:** the same seed gives identical metrics.
- **End to end:** the whole smoke profile with a fake backend that returns seeded random labels.

---

## 15. Milestones

| # | Done when | Target |
|---|---|---|
| M0 | Scaffold, config, `gb prepare` with correct counts, prompt rendering test passes | Dec 22 |
| M1 | Client, cache, `gb matrix --stage noise_floor` works locally on Ollama (smoke); noise floor run on Colab at full validation size | Dec 23 |
| M2 | Proposer and the whole smoke profile run end to end locally; resume and sharding tests pass | Dec 23 |
| M2.5 | Gate arena (section 17), CPU only, and its theory tests pass | before M3 |
| M3 | Gates, replay and synthetic tests pass; **pilot** run on Colab finishes; `gb status` gives measured req/s | Dec 24 |
| — | **Soumy:** prediction paragraph written before looking at pilot results; checks the pilot truth spread with Claude and approves the full run | Dec 24 |
| M4 | **Full** run finished across Colab and Modal shards; `consolidate` is clean | Dec 25–27 |
| M5 | `gb truth`, `gb replay` and `gb plots` on the full data; figures and CSVs in `results/figures/` | Dec 28 |
| — | **Soumy:** analysis and blog draft | Dec 28 – Jan 1 |

If the pilot's measured throughput says the full run needs more than about 35 L4-hours, cut to `candidates: 40` and `gate_pool: 2000` before launching. That is Soumy's call.

---

## 16. Out of scope for v1

- multi-round drift
- agent benchmarks such as τ²-bench and ALFWorld
- Soumy's own gate
- any Beaker hosted run
- any interpretation text

---

## 17. Gate arena (`gb arena --config X.yaml`) [research definitions, Soumy to confirm]

CPU only. New gate methods are Soumy's to write; the arena ships only the four §11 rules.

**Gate interface** (`arena.py`): `start_round(candidate_ids, baseline_id)`, then repeat `next_request()` until it returns `None` (STOP), with each answer delivered by `observe(request, outcomes)`, then `decision()`.
- A request is `(candidate_id, n_cases)`, with optional `reps` (runs, default 1), `baseline_reps` (baseline runs, default `reps`) and `split` (`gate` or `validation`).
- It reveals the *next* n cases of that candidate's stream, so sequential gates ask in pieces. A stream is the candidate's seen cases (if `seen`) followed by one pool order shared by all candidates.
- **Cost** is the number of distinct (prompt, split, case, run) outcomes revealed in a round. A baseline outcome shared by several candidates counts once. Nothing is carried over between rounds.
- This gives the §11 counts, including the baseline's validation run for `val_checkpoint`.

**Sources.** `synthetic.py` now. Cached CLINC150 outcomes later, behind the same interface.

**Synthetic generator** (all values set in the YAML):
- Baseline chance of a correct answer per case: `p ~ Beta`, mean `base_accuracy`, std `difficulty_spread`.
- Candidate effects `d`: a mixture of normals (`effects`), clipped to `[-mean, 1 - mean]`, relative to the current baseline.
- A candidate has `p + d(1-p)/(1-mean)` if `d > 0`, else `p(1 + d/mean)`. So its true effect (expected accuracy change over the case population, without the bump) is exactly `d`.
- `heterogeneity` h (default 0): before the map above, a candidate redraws `p` for a fraction h of cases, taking a fresh draw from the baseline's own distribution. Some cases are helped and others hurt, and the mean effect is still `d`. At h = 0 every case moves in the direction of `d`. With `difficulty_spread: 0` all cases are alike and h has no effect. An accepted candidate keeps its redrawn cases.
- `run_noise`: the share of runs that are fresh draws. The others repeat the case's fixed draw, which all prompts share. At 0, identical prompts give identical outcomes.
- `overfit_bump`: added to a candidate's `p` on its own seen cases only.
- Seen cases are new cases drawn in proportion to the current baseline's failure chance. Their gate runs are fresh.
- The gate pool and validation cases stay the same across rounds. Seen cases are new each round.

**Rounds.** After an accept, the accepted candidate is the new baseline for the rest of the run.

**Metrics** per scenario and gate, each with a Monte Carlo SE that treats runs as independent. `min_gain` (top level of the YAML, default 0) is the one threshold: a candidate *improves* if `d > min_gain`, and accepting any other is a false accept.
- `false_accept_rate_per_round`: rounds that accept a non-improving candidate, over all rounds
- `false_accept_rate_per_run`: runs with at least one false accept
- `harmful_accept_rate_per_round`: accepted `d < 0`
- `accept_rate_per_round`
- `miss_rate`: no accept, over rounds where some candidate improves
- `mean_cost_per_round`, `mean_cost_per_run`
- `cumulative_true_gain`: sum of the true effects of accepted edits, mean over runs

**Theory tests** (every candidate equals the baseline, `run_noise: 1`, K=1 unless said):
- `paired` accepts at `alpha`; at K=10, between `alpha` and `1-(1-alpha)^10`.
- `paired_holm` stays at or below `alpha` at every K.
- `noise_floor` with r = S accepts at `P(t_{S-1} > k_sd * sqrt(r/2))`, about 0.067 for S=3, `k_sd`=2.
- `val_checkpoint` accepts at the `noise_floor` rate times `(1 + P(validation tie)) / 2`.
