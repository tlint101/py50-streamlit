"""Home page for the py50-streamlit application."""

from __future__ import annotations

import streamlit as st

from page.functions.common import IMG_DIR, get_py50_version, inject_page_css

inject_page_css()

banner_path = IMG_DIR / "py50_full.png"
if banner_path.exists():
    st.image(str(banner_path), width="content")

st.markdown("# Welcome to py50!")
st.caption(f"Powered by py50 v{get_py50_version()}")

github_url = "https://github.com/tlint101/py50"
docs_url = "https://py50.readthedocs.io/en/latest/?badge=latest"
zenodo_url = "https://zenodo.org/records/10183941"

st.markdown(
    """
py50 is a program to calculate IC50 values, generate dose-response curves, and perform
statistical analysis with publication-ready figures. Dose-response fitting utilizes the
Four-Parameter Logistic (4PL) regression model.
"""
)

st.markdown(
    """
### Available Tools
- **IC50 Calculator** — Calculate relative and absolute IC50 values from sample datasets, uploaded CSVs, or pasted tables, convert to pIC50, and export CSV results.
- **Plot Curves** — Generate customizable single-compound, multi-compound, and grid dose-response curves with high-DPI PNG export.
- **Statistics Calculator** — Run normality, omnibus, and post-hoc statistical tests and create annotated figures including Box, Bar, Violin, Swarm, Strip, Boxen, and the new **Point Plot (`Plots.pointplot()`)**.
- **Molecule Drawer** — Draw 2D chemical structures interactively and convert between drawings and SMILES strings.
- **Changelog** — View application release history and `py50` version updates.
"""
)

st.markdown(f"Further information for py50 can be found on the GitHub repository [here]({github_url}).")
st.markdown(f"Documentation can be found [here]({docs_url}).")
st.markdown(f"If you are interested in citing py50, you are welcome to use the Zenodo link [here]({zenodo_url}).")
