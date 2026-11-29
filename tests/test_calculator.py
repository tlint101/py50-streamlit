"""Unit and AppTest coverage for IC50 Calculator logic and page."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from page.functions.calculator_func import (
    compute_absolute_ic50,
    compute_pic50,
    compute_pic50_from_value,
    default_ic50_columns,
    prepare_ic50_dataframe,
)
from page.functions.common import APP_DIR, IC50_DATASET_DIR, load_sample_dataset

IC50_FILES = sorted(p.name for p in IC50_DATASET_DIR.glob("*.csv"))
CALCULATOR_PAGE = str(APP_DIR / "page" / "Calculator.py")


@pytest.mark.parametrize("filename", IC50_FILES)
@pytest.mark.parametrize("unit", ["nM", "µM", "pM"])
def test_calculator_ic50_and_pic50_across_datasets_and_units(
    filename: str, unit: str
) -> None:
    """Calculator computes relative/absolute IC50 and pIC50 across all 5 CSVs and 3 units."""
    df = load_sample_dataset(str(IC50_DATASET_DIR / filename))
    cleaned, dropped = prepare_ic50_dataframe(
        df,
        name_col="Compound Name",
        conc_col="Compound Conc",
        resp_col="% Inhibition Avg",
    )
    assert dropped == 0
    expected_compounds = cleaned["Compound Name"].nunique()

    ic50_df = compute_absolute_ic50(
        cleaned,
        name_col="Compound Name",
        conc_col="Compound Conc",
        resp_col="% Inhibition Avg",
        input_units=unit,
    )
    assert len(ic50_df) == expected_compounds
    rel_col = f"relative ic50 ({unit})"
    abs_col = f"absolute ic50 ({unit})"
    for col in ("compound_name", "maximum", "minimum", rel_col, abs_col, "hill_slope"):
        assert col in ic50_df.columns
    assert pd.to_numeric(ic50_df[rel_col], errors="coerce").notna().all()

    pic50_df = compute_pic50(
        cleaned,
        name_col="Compound Name",
        conc_col="Compound Conc",
        resp_col="% Inhibition Avg",
        input_units=unit,
    )
    assert len(pic50_df) == expected_compounds
    for col in (rel_col, abs_col, "relative pIC50", "absolute pIC50"):
        assert col in pic50_df.columns
    assert pd.to_numeric(pic50_df["relative pIC50"], errors="coerce").notna().all()


def test_prepare_ic50_dataframe_coercion_and_blank_rows() -> None:
    raw = pd.DataFrame(
        {
            "Drug": ["DrugA", "  ", None, "DrugA", "DrugB", "DrugB", "DrugC"],
            "Conc": ["10", "50", "100", "not_a_num", "1000.5", np.inf, "20"],
            "Resp": ["15.5", "20", "30", "40", "85.2", "90", "N/A"],
            "Extra": [1, 2, 3, 4, 5, 6, 7],
        }
    )
    cleaned, dropped = prepare_ic50_dataframe(
        raw, name_col="Drug", conc_col="Conc", resp_col="Resp"
    )
    assert dropped == 5
    assert len(cleaned) == 2
    assert list(cleaned.columns) == ["Drug", "Conc", "Resp"]
    assert list(cleaned["Drug"]) == ["DrugA", "DrugB"]
    assert np.allclose(cleaned["Conc"].to_numpy(), [10.0, 1000.5])
    assert np.allclose(cleaned["Resp"].to_numpy(), [15.5, 85.2])


def test_default_ic50_columns_and_validation() -> None:
    cols = ["Notes", "Compound Name", "Compound Conc", "% Inhibition 1", "% Inhibition Avg"]
    assert default_ic50_columns(cols) == (1, 2, 4)

    saved = {"name": "Compound Name", "conc": "Compound Conc", "resp": "% Inhibition 1"}
    assert default_ic50_columns(cols, saved=saved) == (1, 2, 3)

    # Generic column headers fall back to distinct indices (0, 1, 2)
    assert default_ic50_columns(["A", "B", "C"]) == (0, 1, 2)

    with pytest.raises(ValueError, match="At least 3 columns"):
        default_ic50_columns(["OnlyOne", "OnlyTwo"])


def test_compute_pic50_from_value() -> None:
    assert math.isclose(compute_pic50_from_value(1.0), 9.0, rel_tol=1e-9)
    assert math.isclose(compute_pic50_from_value(10.0), 8.0, rel_tol=1e-9)
    assert math.isclose(compute_pic50_from_value(1000.0), 6.0, rel_tol=1e-9)

    for bad in (0.0, -0.001, -50.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="greater than 0"):
            compute_pic50_from_value(bad)


def test_apptest_calculator_sample_dataset_and_pic50() -> None:
    at = AppTest.from_file(CALCULATOR_PAGE, default_timeout=15).run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert "ic50_active_df" in at.session_state
    assert at.session_state["ic50_active_source"] == "single_example.csv"
    assert at.session_state["ic50_cols"] == {
        "name": "Compound Name",
        "conc": "Compound Conc",
        "resp": "% Inhibition Avg",
    }
    # Sample preview + Filtered Table + Calculated Results
    assert len(at.dataframe) >= 3

    # Enable pIC50 conversion table
    at.checkbox(key="calc_convert_pic50").set_value(True).run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    pic50_tables = [
        df_el.value for df_el in at.dataframe if "relative pIC50" in df_el.value.columns
    ]
    assert len(pic50_tables) == 1
    assert not pic50_tables[0].empty

    # Switch sample dataset and units
    at.selectbox(key="calc_sample_select").set_value(
        "Multiple Compounds (multiple_example.csv)"
    ).run()
    at.sidebar.radio(key="calc_input_units").set_value("µM").run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert at.session_state["ic50_active_source"] == "multiple_example.csv"
    um_tables = [
        df_el.value
        for df_el in at.dataframe
        if "relative ic50 (µM)" in df_el.value.columns
    ]
    assert len(um_tables) >= 1
    assert len(um_tables[0]) == 4


def test_apptest_calculator_ic50_to_pic50_edge_cases() -> None:
    at = AppTest.from_file(CALCULATOR_PAGE, default_timeout=15).run()
    assert len(at.exception) == 0

    # Switch to IC50 -> pIC50 mode (default input_ic50 == 0.0)
    at.radio(key="calc_input_option").set_value("IC50 to pIC50 Calculator").run()
    assert len(at.exception) == 0
    assert any("greater than 0" in w.value for w in at.warning)
    assert len(at.dataframe) == 0

    # Negative value must not raise UnboundLocalError and must show warning
    at.number_input(key="calc_single_ic50_nm").set_value(-25.0).run()
    assert len(at.exception) == 0
    assert any("greater than 0" in w.value for w in at.warning)
    assert len(at.dataframe) == 0

    # Positive value renders valid pIC50 table
    at.number_input(key="calc_single_ic50_nm").set_value(10.0).run()
    assert len(at.exception) == 0
    assert len(at.warning) == 0
    assert len(at.dataframe) == 1
    result_df = at.dataframe[0].value
    assert list(result_df.columns) == ["Notes", "IC50 (nM)", "pIC50"]
    assert math.isclose(float(result_df.loc[0, "IC50 (nM)"]), 10.0, rel_tol=1e-9)
    assert math.isclose(float(result_df.loc[0, "pIC50"]), 8.0, rel_tol=1e-9)


def test_apptest_calculator_paste_data_empty_state() -> None:
    at = AppTest.from_file(CALCULATOR_PAGE, default_timeout=15).run()
    at.radio(key="calc_input_option").set_value("Paste Data").run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert any("currently empty" in info.value.lower() for info in at.info)
