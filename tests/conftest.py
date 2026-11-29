"""Shared pytest configuration, path setup, and Matplotlib figure-leak hygiene."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = REPO_ROOT / "py50-streamlit"
DATASET_DIR = REPO_ROOT / "dataset"
IC50_DATASET_DIR = DATASET_DIR / "IC50 Example"
STATS_DATASET_DIR = DATASET_DIR / "Statistics Example"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


@pytest.fixture(autouse=True)
def assert_zero_open_figures():
    """Ensure every test starts and ends with zero open Matplotlib figures."""
    plt.close("all")
    yield
    open_fignums = list(plt.get_fignums())
    if open_fignums:
        plt.close("all")
        pytest.fail(
            f"Matplotlib figure leak detected: open figure numbers {open_fignums}"
        )


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def app_dir() -> Path:
    return APP_DIR


@pytest.fixture(scope="session")
def ic50_csv_paths() -> list[Path]:
    paths = sorted(IC50_DATASET_DIR.glob("*.csv"))
    assert len(paths) == 5, f"Expected 5 IC50 sample CSVs, found {len(paths)}"
    return paths


@pytest.fixture(scope="session")
def stats_csv_paths() -> list[Path]:
    paths = sorted(STATS_DATASET_DIR.glob("*.csv"))
    assert len(paths) == 4, f"Expected 4 Statistics sample CSVs, found {len(paths)}"
    return paths
