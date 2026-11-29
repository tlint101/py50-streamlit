"""Dose-Response Curve Plotting page."""

from __future__ import annotations

import streamlit as st

from page.functions.common import inject_page_css, render_tabular_input
from page.functions.curve_func import Plot_Logic

DATASETS_URL = "https://github.com/tlint101/py50/tree/main/dataset"
INPUT_OPTIONS = ("Load Sample Dataset", "Upload CSV File", "Paste Data")

inject_page_css()

st.markdown("# Generate Dose-Response Curves")
st.write(
    "Fit and plot 4-parameter logistic (4PL) dose-response curves for single or multiple compounds. "
    "Tables require at least three columns: **Compound / Drug Name**, **Concentration** (assumed in **nM**), "
    "and **Response**."
)
st.caption(
    f"Load a bundled sample dataset below, upload a `.csv` file, or paste tabular data directly. "
    f"Additional sample files are also available on [GitHub]({DATASETS_URL})."
)

active_df = st.session_state.get("ic50_active_df")
active_src = st.session_state.get("ic50_active_source")
has_active_df = active_df is not None and not getattr(active_df, "empty", True)

if "curves_input_option" not in st.session_state:
    default_index = 1 if has_active_df else 0
else:
    saved_option = st.session_state["curves_input_option"]
    default_index = INPUT_OPTIONS.index(saved_option) if saved_option in INPUT_OPTIONS else 0

option = st.radio(
    "Select data input method",
    options=INPUT_OPTIONS,
    index=default_index,
    horizontal=True,
    key="curves_input_option",
)

if has_active_df and active_src and option == "Upload CSV File":
    st.caption(
        f"Using dataset `{active_src}` from the current session. "
        "Upload another `.csv`, click **Clear dataset**, or switch input modes above."
    )

df, paste = render_tabular_input(
    option=option,
    category="ic50",
    paste_columns=["Drug Name", "Concentration", "Response"],
    state_prefix="ic50",
    page_key="curves",
)

if df is not None and not df.empty:
    st.subheader("Select Columns for Plotting")
    Plot_Logic().plot_program(df=df, paste=paste)
