"""Pinned cookbook clone, data splits, case pools and the run manifest (SPEC section 5)."""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from gatebench.config import HELDOUT_ROWS, TRAIN_ROWS, VALIDATION_ROWS, Config, config_hash
from gatebench.prompts import load_prompt_files, save_prompt

COOKBOOK_URL = "https://github.com/rilixai/beaker-cookbook"
COOKBOOK_COMMIT = "c108aeb7d02912fe88e19713c62be578d000a3db"

# Split name -> (file under the data directory, expected rows).
SPLITS = {
    "train": ("optimization/train.jsonl", TRAIN_ROWS),
    "validation": ("optimization/test.jsonl", VALIDATION_ROWS),
    "heldout": ("heldout/test.jsonl", HELDOUT_ROWS),
}

Row = dict[str, Any]


def _git(*args: str) -> str:
    done = subprocess.run(["git", *args], check=True, capture_output=True, encoding="utf-8")
    return done.stdout.strip()


def ensure_cookbook(third_party: Path) -> Path:
    """Clone the cookbook at the pinned commit if absent. Return the recipe directory."""
    repo = third_party / "beaker-cookbook"
    if not repo.exists():
        third_party.mkdir(parents=True, exist_ok=True)
        # LF endings, so the prompt files have the same bytes on Windows and Linux.
        _git("clone", "--quiet", "-c", "core.autocrlf=false", COOKBOOK_URL, str(repo))
        _git("-C", str(repo), "checkout", "--quiet", COOKBOOK_COMMIT)
    head = _git("-C", str(repo), "rev-parse", "HEAD")
    if head != COOKBOOK_COMMIT:
        raise RuntimeError(f"{repo} is at {head}, expected {COOKBOOK_COMMIT}")
    if _git("-C", str(repo), "status", "--porcelain", "--", "clinc150_router"):
        raise RuntimeError(f"{repo}/clinc150_router has local changes")
    return repo / "clinc150_router"


def run_cookbook_prepare(recipe_dir: Path, data_dir: Path) -> None:
    """Run the cookbook's own preparation, which downloads and checksums the upstream file."""
    # Their writer uses the locale encoding; force UTF-8 so Windows matches Linux.
    env = {**os.environ, "PYTHONUTF8": "1"}
    env.pop("VIRTUAL_ENV", None)
    subprocess.run(
        ["uv", "run", "--frozen", "--no-dev", "clinc150-router", "prepare"]
        + ["--output", str(data_dir.resolve())],
        cwd=recipe_dir,
        env=env,
        check=True,
    )


def load_split(path: Path, expected_rows: int) -> list[Row]:
    # Iterate the file, not str.splitlines(): a text may contain U+2028.
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if len(rows) != expected_rows:
        raise ValueError(f"{path}: {len(rows)} rows, expected {expected_rows}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: case ids are not unique")
    return rows


def file_sha256(path: Path) -> str:
    """sha256 with CRLF read as LF, so Windows and Linux record the same value."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build_pools(splits: dict[str, list[Row]], config: Config) -> dict[str, list[str]]:
    train = [row["id"] for row in splits["train"]]
    gate_end = config.gate_pool
    return {
        "gate_pool": train[:gate_end],
        "failure_pool": train[gate_end : gate_end + config.failure_pool],
        "heldout": [row["id"] for row in splits["heldout"][: config.heldout]],
        "validation": [row["id"] for row in splits["validation"][: config.validation]],
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def load_data(data_dir: Path) -> tuple[dict[str, list[Row]], dict[str, str]]:
    """The three splits and the sha256 of each file."""
    paths = {name: data_dir / "clinc150" / file for name, (file, _) in SPLITS.items()}
    splits = {name: load_split(paths[name], rows) for name, (_, rows) in SPLITS.items()}
    return splits, {name: file_sha256(path) for name, path in paths.items()}


def study_fields(config: Config, data_sha256: dict[str, str]) -> dict[str, Any]:
    return {
        "cookbook_commit": COOKBOOK_COMMIT,
        "data_sha256": data_sha256,
        "profile": config.profile,
        "config_hash": config_hash(config),
        "sampling": config.sampling.model_dump(mode="json"),
    }


SERVER_FIELDS = ("model", "backend", "vllm_version", "structured_output", "dtype", "max_model_len")


def read_manifest(results_dir: Path) -> dict[str, Any]:
    path = results_dir / "manifest.json"
    if not path.exists():
        raise RuntimeError(f"{path} is missing: run `gb prepare` first")
    return json.loads(path.read_text(encoding="utf-8"))


def _refuse_changes(results_dir: Path, manifest: dict, expected: dict) -> None:
    changed = [
        f"{key} (manifest {manifest.get(key)!r}, now {value!r})"
        for key, value in expected.items()
        if manifest.get(key) != value
    ]
    if changed:
        raise RuntimeError(
            f"{results_dir / 'manifest.json'} was written with a different "
            f"{'; '.join(changed)}. Use another --results."
        )


def write_manifest(results_dir: Path, config: Config, data_sha256: dict[str, str]) -> None:
    """Create the manifest, or check an existing one. Never mixes two studies."""
    fixed = study_fields(config, data_sha256)
    path = results_dir / "manifest.json"
    if path.exists():
        _refuse_changes(results_dir, read_manifest(results_dir), fixed)
        return
    # The server fields are filled in by `gb serve-check`.
    write_json(path, {**fixed, **dict.fromkeys(SERVER_FIELDS)})


def record_server(
    results_dir: Path, config: Config, data_sha256: dict[str, str], server: dict[str, Any]
) -> None:
    """Fill in the server fields once. A different server afterwards is refused."""
    manifest = read_manifest(results_dir)
    _refuse_changes(results_dir, manifest, study_fields(config, data_sha256))
    if manifest.get("model") is None:
        write_json(results_dir / "manifest.json", {**manifest, **server})
    else:
        _refuse_changes(results_dir, manifest, server)


def check_manifest(
    results_dir: Path, config: Config, data_sha256: dict[str, str], server: dict[str, Any]
) -> None:
    """The guard before appending results: study settings and the live server must match."""
    manifest = read_manifest(results_dir)
    if manifest.get("model") is None:
        raise RuntimeError("the manifest has no server recorded: run `gb serve-check` first")
    _refuse_changes(results_dir, manifest, {**study_fields(config, data_sha256), **server})


def prepare(config: Config, third_party: Path, data_dir: Path, results_dir: Path) -> dict[str, int]:
    recipe_dir = ensure_cookbook(third_party)
    clinc_dir = data_dir / "clinc150"
    run_cookbook_prepare(recipe_dir, clinc_dir)
    splits, data_sha256 = load_data(data_dir)
    write_manifest(results_dir, config, data_sha256)
    save_prompt(results_dir, *load_prompt_files(recipe_dir / "prompts"), role="seed")
    pools = build_pools(splits, config)
    write_json(data_dir / "pools.json", pools)
    return {name: len(ids) for name, ids in pools.items()}
