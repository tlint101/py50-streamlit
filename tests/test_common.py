"""Unit tests for shared helpers in page.functions.common."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import py50
import pytest

from page.functions.common import (
    IC50_DATASET_DIR,
    STATS_DATASET_DIR,
    clean_pasted_dataframe,
    fig_to_png_bytes,
    filter_user_warnings,
    get_py50_version,
    list_sample_datasets,
    load_csv_bytes,
    load_sample_dataset,
)

IC50_FILES = sorted(p.name for p in IC50_DATASET_DIR.glob("*.csv"))
STATS_FILES = sorted(p.name for p in STATS_DATASET_DIR.glob("*.csv"))


@pytest.mark.parametrize("filename", IC50_FILES)
def test_load_ic50_csv_bom_and_crlf(filename: str) -> None:
    """All 5 IC50 CSVs (UTF-8 BOM + CRLF) load cleanly via bytes and file path."""
    path = IC50_DATASET_DIR / filename
    raw_bytes = path.read_bytes()

    assert raw_bytes.startswith(b"\xef\xbb\xbf"), f"{filename} expected UTF-8 BOM"
    assert b"\r\n" in raw_bytes, f"{filename} expected CRLF line endings"

    df_bytes = load_csv_bytes(raw_bytes)
    df_path = load_sample_dataset(str(path))

    pd.testing.assert_frame_equal(df_bytes, df_path)
    assert not df_bytes.empty
    assert list(df_bytes.columns) == [
        "Compound Name",
        "Compound Conc",
        "% Inhibition 1",
        "% Inhibition 2",
        "% Inhibition Avg",
    ]
    assert all(not col.startswith("\ufeff") for col in df_bytes.columns)
    assert all("\r" not in col for col in df_bytes.columns)
    assert not df_bytes["Compound Name"].astype(str).str.contains("\r").any()


@pytest.mark.parametrize("filename", STATS_FILES)
def test_load_statistics_csv(filename: str) -> None:
    """All 4 Statistics sample CSVs load consistently via bytes and path."""
    path = STATS_DATASET_DIR / filename
    df_bytes = load_csv_bytes(path.read_bytes())
    df_path = load_sample_dataset(str(path))

    pd.testing.assert_frame_equal(df_bytes, df_path)
    assert not df_bytes.empty
    assert len(df_bytes.columns) >= 3
    assert all(not col.startswith("\ufeff") for col in df_bytes.columns)


def test_list_sample_datasets_ic50() -> None:
    datasets = list_sample_datasets("ic50")
    assert len(datasets) == 5
    filenames = [p.name for p in datasets.values()]
    assert filenames == [
        "single_example.csv",
        "single_example_negative.csv",
        "multiple_example.csv",
        "multiple_example_negative.csv",
        "absolute_example.csv",
    ]
    assert all(isinstance(p, Path) and p.is_file() for p in datasets.values())


def test_list_sample_datasets_statistics() -> None:
    datasets = list_sample_datasets("statistics")
    assert len(datasets) == 4
    filenames = [p.name for p in datasets.values()]
    assert filenames == [
        "anova.csv",
        "iris.csv",
        "penguins.csv",
        "tips.csv",
    ]
    assert all(isinstance(p, Path) and p.is_file() for p in datasets.values())


def test_clean_pasted_dataframe_all_empty_and_none() -> None:
    assert clean_pasted_dataframe(None).empty  # type: ignore[arg-type]
    assert clean_pasted_dataframe(pd.DataFrame()).empty

    all_blank = pd.DataFrame(
        [
            {"A": "", "B": None, "C": pd.NA},
            {"A": None, "B": "", "C": ""},
        ]
    )
    cleaned = clean_pasted_dataframe(all_blank)
    assert cleaned.empty


def test_clean_pasted_dataframe_whitespace_only_rows() -> None:
    ws_df = pd.DataFrame(
        [
            {"Drug": "   ", "Conc": "\t", "Resp": "\n "},
            {"Drug": "", "Conc": " ", "Resp": None},
        ]
    )
    cleaned = clean_pasted_dataframe(ws_df)
    assert cleaned.empty


def test_clean_pasted_dataframe_mixed_blank_and_valid() -> None:
    mixed = pd.DataFrame(
        [
            {"Drug": "", "Conc": "", "Resp": ""},
            {"Drug": "DrugA", "Conc": "10", "Resp": "50"},
            {"Drug": "  ", "Conc": None, "Resp": "\t"},
            {"Drug": "DrugB", "Conc": None, "Resp": "75"},
            {"Drug": None, "Conc": pd.NA, "Resp": ""},
        ]
    )
    cleaned = clean_pasted_dataframe(mixed)
    assert len(cleaned) == 2
    assert list(cleaned.index) == [0, 1]
    assert list(cleaned["Drug"]) == ["DrugA", "DrugB"]


def test_filter_user_warnings_keeps_deduped_user_warnings_and_drops_deprecations() -> None:
    pandas4_warning = getattr(pd.errors, "Pandas4Warning", DeprecationWarning)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.warn("First user note", UserWarning)
        warnings.warn("Deprecated API call", DeprecationWarning)
        warnings.warn("Pandas 4 deprecation spam", pandas4_warning)
        warnings.warn("  First user note  ", UserWarning)
        warnings.warn("   ", UserWarning)
        warnings.warn("Second user note", UserWarning)
        warnings.warn("Runtime detail", RuntimeWarning)

    filtered = filter_user_warnings(caught)
    assert filtered == ["First user note", "Second user note"]


def test_get_py50_version_and_fig_to_png_bytes() -> None:
    assert get_py50_version() == py50.__version__

    fig, ax = plt.subplots()
    try:
        ax.plot([0, 1], [0, 1])
        png_bytes = fig_to_png_bytes(fig, dpi=72)
        assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(png_bytes) > 100
        assert fig.number in plt.get_fignums()
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0
