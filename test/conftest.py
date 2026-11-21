"""
Test configuration. The repository root is added to the import path, and the tests which
read the dataset are skipped when dataset/ is not built.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def dataset_dir() -> Path:
    path = ROOT / "dataset"
    if not (path / "manifest.csv").exists():
        pytest.skip("dataset/ is not built (see README.md)")
    return path
