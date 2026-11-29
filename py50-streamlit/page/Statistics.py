"""Statistics Calculator page for normality, omnibus, post-hoc tests, and plots."""

from __future__ import annotations

import streamlit as st

from page.functions.common import inject_page_css, render_tabular_input
from page.functions.stat_func import Stats_Logic

TUTORIAL_URL = "https://github.com/tlint101/py50/blob/main/tutorials/006_statistics_quickstart.ipynb"
DATASETS_URL = "https://github.com/tlint101/py50-streamlit/tree/main/dataset"

inject_page_css()

st.title("Statistics Calculator")
st.markdown(
    f"""
The Statistics Calculator analyzes grouped datasets using up to three columns:

- **Group** — primary categorical factor
- **Dependent Variable** — numeric measurement to compare
- **Subgroup** *(optional)* — secondary grouping/subject factor depending on the selected test

Run **normality**, **omnibus**, and **post-hoc** tests, then visualize significance directly on
**Box Plot**, **Bar Plot**, **Violin Plot**, **Swarm Plot**, **Strip Plot**, **Boxen Plot**,
**Point Plot**, or a **P-Value Matrix** heatmap.

For details on how statistical testing and plotting work in `py50`, see the
[statistics quickstart tutorial]({TUTORIAL_URL}) and
[sample datasets]({DATASETS_URL}).
"""
)

option = st.radio(
    "Choose data input method",
    ("Load Sample Dataset", "Upload CSV File", "Paste Data"),
    horizontal=True,
    key="stats_input_option",
)

data, paste = render_tabular_input(
    option=option,
    category="statistics",
    paste_columns=["Group", "Dependent Variable", "Subgroup"],
    state_prefix="stats",
    page_key="stats",
)

if data is not None and not data.empty:
    st.subheader("Select Columns for Calculation")
    Stats_Logic().stats_program(data=data, paste=paste)
