from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def recipe_dir() -> Path:
    path = ROOT / "third_party" / "beaker-cookbook" / "clinc150_router"
    if not path.is_dir():
        pytest.fail("pinned clone missing: run `uv run gb prepare --profile smoke` first")
    return path
