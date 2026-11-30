"""Changelog page for py50-streamlit."""

from __future__ import annotations

import streamlit as st

from page.functions.common import get_py50_version, inject_page_css

inject_page_css()

py50_version = get_py50_version()

st.markdown("# :red[**Changelog**]")

st.markdown("## :rainbow[**2026.11.30**]")
st.markdown(
    """
##### :green[**New Features**] ✨
- Added **Show Error Bars** replicate error-bar support for **Single Plot** and **Multi-Curve Plot** in Plot Curves, with automatic replicate column selection and sidebar **Error Bar Type** (`sd`, `se`, `pi`, `ci`) and **Marker Size** controls *(automatically disabled on Grid Plot, where `py50 1.3.0` does not support replicate error bars)*.

##### :green[**UI & Display Improvements**] 🎨
- Improved on-screen plot sizing in **Plot Curves** by centering Single, Multi-Curve, and Grid figures inside constrained columns with cleaner default figure dimensions (`6.5 × 5.0` in for Single/Multi-Curve, `9.0 × 5.5` in for Grid, `0.5`-inch slider steps) while preserving full-resolution PNG exports.
- Centered and constrained the **Normality Plot** in **Statistics Calculator** to better fit desktop screens.
"""
)

st.divider()

st.markdown("## **2026.11.29**")
st.markdown(
    f"""
##### :green[**Major Changes**] 🎉
- Upgraded to **[py50 v{py50_version}](https://github.com/tlint101/py50/releases)** and modern Streamlit (`st.navigation()`, `st.Page()`, `st.logo()`, `st.space()`).
- Added the new **Point Plot (`Plots.pointplot()`)** figure to the Statistics Calculator with full error-bar, capsize, linestyle, marker, dodge, and statistical annotation controls.
- Migrated dependency and environment management to **`uv`** (`pyproject.toml` + `uv.lock`) on Python 3.12.

##### :green[**Performance & Reliability**] ⚡
- Added `@st.cache_data` caching for CSV loading, IC50/pIC50 fits, and statistical computations.
- Added built-in sample dataset selectors across IC50 Calculator, Plot Curves, and Statistics Calculator with cross-page session persistence.
- Switched CSV and PNG downloads to non-rerunning `on_click="ignore"` buttons and guaranteed Matplotlib figure cleanup (`plt.close(fig)`) to prevent memory leaks.
- Fixed bugs across IC50 Calculator, Plot Curves, Statistics Calculator, and Molecule Drawer (including `UnboundLocalError` on non-positive IC50 inputs, CSV/paste routing, column auto-selection, and `py50 1.3.0` API alignment).
"""
)

st.divider()

st.markdown("## **2026.07.30**")
st.markdown(
    """
##### :green[**Major Changes**] 🎉
- Updated py50 to **v1.1.0**
- Updated streamlit to **v1.60.0**

##### :green[**Code Refactoring**] 🔧
- Refactored page code for better maintainability
- Extracted page-specific functions into dedicated helper modules
- Removed thin wrapper files and consolidated shared styling
"""
)

st.divider()

st.markdown("## **2024.12.14**")
st.markdown(
    """
##### :green[**Major Changes**] 🎉
py50-streamlit has been updated to [py50 v1.0.9](https://github.com/tlint101/py50/releases)!

Bugs have been fixed for box and violin plots!
"""
)

st.divider()

st.markdown("## **2024.05.17**")
st.markdown(
    """
##### :green[**Major Changes**] 🎉
py50-streamlit has been updated to [py50 v1.0.6](https://github.com/tlint101/py50/releases)!

Users can perform basic statistical tests and generate annotated plots!
"""
)
