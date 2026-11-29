"""Core logic and Streamlit UI helpers for the IC50 Calculator page."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from py50 import Calculator

from page.functions.common import download_csv_button

_NAME_CANDIDATES = (
    "compound name",
    "drug name",
    "compound",
    "drug",
    "name",
)
_CONC_CANDIDATES = (
    "compound conc",
    "drug concentration",
    "concentration",
    "conc",
    "dose",
)
_RESP_CANDIDATES = (
    "% inhibition avg",
    "average response",
    "response",
    "% inhibition",
    "inhibition",
)


def _match_column_index(
    columns: list[str],
    candidates: tuple[str, ...],
    used: set[int],
) -> int | None:
    """Return the first unused column index matching any candidate name (case-insensitive)."""
    normalized = [str(col).strip().lower() for col in columns]
    for candidate in candidates:
        for idx, col_norm in enumerate(normalized):
            if idx not in used and col_norm == candidate:
                return idx
    for candidate in candidates:
        for idx, col_norm in enumerate(normalized):
            if idx not in used and candidate in col_norm:
                return idx
    return None


def default_ic50_columns(
    columns: list[str],
    saved: dict[str, str] | None = None,
) -> tuple[int, int, int]:
    """Choose distinct default indices for (name, concentration, response) columns."""
    if len(columns) < 3:
        raise ValueError("At least 3 columns are required to select IC50 columns.")

    if isinstance(saved, dict):
        saved_names = (saved.get("name"), saved.get("conc"), saved.get("resp"))
        if all(col in columns for col in saved_names) and len(set(saved_names)) == 3:
            return (
                columns.index(saved_names[0]),  # type: ignore[arg-type]
                columns.index(saved_names[1]),  # type: ignore[arg-type]
                columns.index(saved_names[2]),  # type: ignore[arg-type]
            )

    used: set[int] = set()
    picked: list[int | None] = []
    for candidates in (_NAME_CANDIDATES, _CONC_CANDIDATES, _RESP_CANDIDATES):
        idx = _match_column_index(columns, candidates, used)
        if idx is not None:
            used.add(idx)
        picked.append(idx)

    for pos, idx in enumerate(picked):
        if idx is None:
            for fallback in range(len(columns)):
                if fallback not in used:
                    picked[pos] = fallback
                    used.add(fallback)
                    break

    return picked[0], picked[1], picked[2]  # type: ignore[return-value]


def prepare_ic50_dataframe(
    df: pd.DataFrame,
    name_col: str,
    conc_col: str,
    resp_col: str,
) -> tuple[pd.DataFrame, int]:
    """Filter to the 3 calculation columns and coerce numeric concentration/response values.

    Returns ``(cleaned_df, dropped_row_count)``.
    """
    filtered = df[[name_col, conc_col, resp_col]].copy()
    initial_rows = len(filtered)

    names = filtered[name_col].astype("string").str.strip()
    valid_name = names.notna() & (names != "")
    filtered[name_col] = names

    filtered[conc_col] = pd.to_numeric(filtered[conc_col], errors="coerce")
    filtered[resp_col] = pd.to_numeric(filtered[resp_col], errors="coerce")

    valid_numeric = (
        filtered[conc_col].notna()
        & filtered[resp_col].notna()
        & np.isfinite(filtered[conc_col])
        & np.isfinite(filtered[resp_col])
    )
    cleaned = filtered.loc[valid_name & valid_numeric].reset_index(drop=True)
    dropped = initial_rows - len(cleaned)
    return cleaned, dropped


def compute_pic50_from_value(ic50_nm: float) -> float:
    """Convert a single IC50 value in nanomolar (nM) to pIC50."""
    if ic50_nm is None or not np.isfinite(ic50_nm) or ic50_nm <= 0:
        raise ValueError("IC50 value must be a finite number greater than 0.")
    return float(-np.log10(float(ic50_nm) * 1e-9))


@st.cache_data(show_spinner=False)
def compute_absolute_ic50(
    df: pd.DataFrame,
    name_col: str,
    conc_col: str,
    resp_col: str,
    input_units: str = "nM",
) -> pd.DataFrame:
    """Compute relative and absolute IC50 values using ``py50.Calculator``."""
    calculator = Calculator(
        data=df,
        name_col=name_col,
        concentration_col=conc_col,
        response_col=resp_col,
    )
    return calculator.calculate_absolute_ic50(input_units=input_units)


@st.cache_data(show_spinner=False)
def compute_pic50(
    df: pd.DataFrame,
    name_col: str,
    conc_col: str,
    resp_col: str,
    input_units: str = "nM",
) -> pd.DataFrame:
    """Compute relative/absolute IC50 and pIC50 values using ``py50.Calculator``."""
    calculator = Calculator(
        data=df,
        name_col=name_col,
        concentration_col=conc_col,
        response_col=resp_col,
    )
    return calculator.calculate_pic50(input_units=input_units)


class Calc_Logic:
    """Encapsulates UI controls and calculation execution for the IC50 Calculator page."""

    @staticmethod
    def download_button(
        df: pd.DataFrame,
        file_name: str = "py50_ic50.csv",
        key: str | None = None,
    ) -> None:
        """Render a non-rerunning CSV download button."""
        download_csv_button(df, file_name=file_name, key=key)

    def calculator_program(self, df: pd.DataFrame | None = None, paste: bool = False) -> None:
        """Render column selectors, unit options, filtered data, and IC50/pIC50 tables."""
        if df is None or df.empty:
            st.info("No data available for calculation.")
            return

        col_header = df.columns.tolist()
        if len(col_header) < 3:
            st.warning(
                "At least three columns (Drug Name, Concentration, and Response) are required."
            )
            return

        st.sidebar.markdown(":green[**Calculator Options:**]")
        units = st.sidebar.radio(
            "Input Concentration Units",
            options=["nM", "µM", "pM"],
            captions=["Nanomolar", "Micromolar", "Picomolar"],
            key="calc_input_units",
        )

        # Clear stale widget selections when switching to a dataset with different headers
        for widget_key in ("calc_name_col", "calc_conc_col", "calc_resp_col"):
            if widget_key in st.session_state and st.session_state[widget_key] not in col_header:
                st.session_state.pop(widget_key, None)

        name_idx, conc_idx, resp_idx = default_ic50_columns(
            col_header,
            saved=st.session_state.get("ic50_cols"),
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            drug_name = st.selectbox(
                "Drug Name:",
                col_header,
                index=name_idx,
                key="calc_name_col",
            )
        with col2:
            compound_conc = st.selectbox(
                "Drug Concentration:",
                col_header,
                index=conc_idx,
                key="calc_conc_col",
            )
        with col3:
            ave_response = st.selectbox(
                "Average Response column:",
                col_header,
                index=resp_idx,
                key="calc_resp_col",
            )

        if len({drug_name, compound_conc, ave_response}) != 3:
            st.warning(
                "Please select three distinct columns for Drug Name, Concentration, and Response."
            )
            return

        # Persist selected columns so Plot Curves inherits them seamlessly
        st.session_state["ic50_cols"] = {
            "name": drug_name,
            "conc": compound_conc,
            "resp": ave_response,
        }

        df_calc, dropped_rows = prepare_ic50_dataframe(
            df,
            name_col=drug_name,
            conc_col=compound_conc,
            resp_col=ave_response,
        )

        if dropped_rows > 0:
            st.warning(
                f"Skipped {dropped_rows} row(s) with missing or non-numeric concentration/response values."
            )
        if df_calc.empty:
            st.error(
                "No valid numeric rows remain for calculation. "
                "Please verify that Concentration and Response columns contain numeric values."
            )
            return

        st.markdown("## Filtered Table")
        st.dataframe(df_calc, width="stretch")

        try:
            with st.spinner("Calculating IC50 values..."):
                absolute = compute_absolute_ic50(
                    df_calc,
                    name_col=drug_name,
                    conc_col=compound_conc,
                    resp_col=ave_response,
                    input_units=units,
                )
        except Exception as exc:
            st.error(f"IC50 calculation failed: {exc}")
            return

        st.markdown("## Calculated Results")
        st.dataframe(absolute, width="stretch")
        download_csv_button(
            absolute,
            file_name="py50_ic50.csv",
            key="calc_download_ic50",
        )
        st.caption(f"Calculated results are in **{units}**.")

        convert = st.checkbox("Calculate values to pIC50?", key="calc_convert_pic50")
        if convert:
            try:
                with st.spinner("Calculating pIC50 values..."):
                    conversion = compute_pic50(
                        df_calc,
                        name_col=drug_name,
                        conc_col=compound_conc,
                        resp_col=ave_response,
                        input_units=units,
                    )
            except Exception as exc:
                st.error(f"pIC50 calculation failed: {exc}")
                return

            st.markdown("## Calculated Results with pIC50")
            st.dataframe(conversion, width="stretch")
            download_csv_button(
                conversion,
                file_name="py50_pic50.csv",
                key="calc_download_pic50",
            )
