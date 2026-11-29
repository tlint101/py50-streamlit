"""Molecule Drawer page using streamlit-ketcher."""

from __future__ import annotations

import streamlit as st
from streamlit_ketcher import st_ketcher

from page.functions.common import inject_page_css

inject_page_css()

st.markdown("# Draw Molecular Structures")
st.write(
    "This page allows users to draw chemical structures of their molecules. "
    "Translate a SMILES string into a 2D chemical structure or draw a structure to obtain its SMILES string."
)
st.space("small")

molecule = st.text_input(
    label="SMILES string",
    placeholder="Input SMILES String",
    label_visibility="collapsed",
)
smile_code = st_ketcher(molecule, height=600)
if smile_code:
    st.markdown(f"**SMILES string:** `{smile_code}`")
else:
    st.markdown("SMILES string: ")
