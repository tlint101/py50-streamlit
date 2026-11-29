"""IC50 and pIC50 Calculator page for py50-streamlit."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from page.functions.calculator_func import Calc_Logic, compute_pic50_from_value
from page.functions.common import (
    download_csv_button,
    inject_page_css,
    render_tabular_input,
)

TUTORIAL_URL = "https://github.com/tlint101/py50/blob/main/tutorials/002_absolute_ic50.ipynb"
DATASETS_URL = "https://github.com/tlint101/py50/tree/main/dataset"

inject_page_css()

st.markdown("# Calculate Relative and Absolute IC50")
st.write(
    "This page calculates Relative and Absolute IC50 values for queried compounds using "
    "Four-Parameter Logistic (4PL) regression."
)
st.markdown(
    f"""
The calculator requires at least three columns:
- **Drug Name**
- **Drug Concentration**
- **Average Response**

For more information about Relative vs. Absolute IC50, see the tutorial [here]({TUTORIAL_URL}).
Additional sample datasets can be found [here]({DATASETS_URL}).
"""
)

INPUT_OPTIONS = (
    "Load Sample Dataset",
    "Upload CSV File",
    "Paste Data",
    "IC50 to pIC50 Calculator",
)

active_df = st.session_state.get("ic50_active_df")
active_src = st.session_state.get("ic50_active_source")
has_active_df = active_df is not None and not getattr(active_df, "empty", True)

if "calc_input_option" not in st.session_state:
    default_index = 1 if has_active_df else 0
else:
    saved_option = st.session_state["calc_input_option"]
    default_index = INPUT_OPTIONS.index(saved_option) if saved_option in INPUT_OPTIONS else 0

st.markdown("## Select an option to get started:")
option = st.radio(
    "Choose a data source or conversion mode",
    INPUT_OPTIONS,
    index=default_index,
    horizontal=True,
    key="calc_input_option",
)

if has_active_df and active_src and option == "Upload CSV File":
    st.caption(
        f"Using dataset `{active_src}` from the current session. "
        "Upload another `.csv`, click **Clear dataset**, or switch input modes above."
    )

if option == "IC50 to pIC50 Calculator":
    st.markdown("### Insert your IC50 Value (in nM):")
    input_ic50 = st.number_input(
        "Insert IC50 Value (in nM)",
        value=0.0,
        step=1e-6,
        format="%.6f",
        key="calc_single_ic50_nm",
    )

    if input_ic50 <= 0:
        st.warning("Input IC50 value must be greater than 0 nM to calculate pIC50.")
    else:
        pic50 = compute_pic50_from_value(input_ic50)
        pic50_df = pd.DataFrame(
            [{"Notes": "", "IC50 (nM)": input_ic50, "pIC50": pic50}]
        )
        edited_df = st.data_editor(
            pic50_df,
            num_rows="dynamic",
            width="stretch",
            key="calc_single_pic50_editor",
        )
        download_csv_button(
            edited_df,
            file_name="py50_pic50.csv",
            key="calc_download_single_pic50",
        )
else:
    df, paste = render_tabular_input(
        option=option,
        category="ic50",
        paste_columns=["Drug Name", "Concentration", "Response"],
        state_prefix="ic50",
        page_key="calc",
    )
    if df is not None and not df.empty:
        Calc_Logic().calculator_program(df=df, paste=paste)
