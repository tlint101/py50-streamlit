"""AppTest smoke tests for main navigation, Home, Molecule Drawer, and Changelog pages."""

from __future__ import annotations

import matplotlib.pyplot as plt
import py50
import pytest
from streamlit.testing.v1 import AppTest

from page.functions.common import APP_DIR

MAIN_APP = str(APP_DIR / "py50-streamlit.py")
HOME_PAGE = str(APP_DIR / "page" / "Home.py")
MOLECULE_DRAWER_PAGE = str(APP_DIR / "page" / "molecule_drawer.py")
CHANGELOG_PAGE = str(APP_DIR / "page" / "Changelog.py")


def test_apptest_main_entrypoint_and_native_navigation() -> None:
    """py50-streamlit.py boots cleanly via st.navigation() and routes to all 6 pages."""
    at = AppTest.from_file(MAIN_APP, default_timeout=20).run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert any(f"py50 v{py50.__version__}" in c.value for c in at.sidebar.caption)

    # Default page is Home (no duplicate Welcome header)
    home_headers = [m.value for m in at.markdown if "Welcome to py50!" in m.value]
    assert len(home_headers) == 1

    # Navigate across all remaining pages via native st.navigation()
    for page_rel_path in (
        "page/Calculator.py",
        "page/Plot_Curves.py",
        "page/Statistics.py",
        "page/molecule_drawer.py",
        "page/Changelog.py",
    ):
        at.switch_page(page_rel_path).run()
        assert len(at.exception) == 0, f"Exception on {page_rel_path}: {at.exception}"
        assert len(at.error) == 0, f"Error on {page_rel_path}: {at.error}"
        assert len(plt.get_fignums()) == 0


def test_apptest_home_page() -> None:
    at = AppTest.from_file(HOME_PAGE, default_timeout=15).run()
    assert len(at.exception) == 0
    assert len(at.error) == 0

    all_markdown = "\n".join(m.value for m in at.markdown)
    assert "Welcome to py50!" in all_markdown
    assert "Plots.pointplot()" in all_markdown
    assert "https://github.com/tlint101/py50" in all_markdown
    assert "https://py50.readthedocs.io" in all_markdown
    assert "https://zenodo.org/records/10183941" in all_markdown
    assert any(py50.__version__ in c.value for c in at.caption)


def test_apptest_molecule_drawer_page() -> None:
    at = AppTest.from_file(MOLECULE_DRAWER_PAGE, default_timeout=15).run()
    assert len(at.exception) == 0
    assert len(at.error) == 0

    all_markdown = "\n".join(m.value for m in at.markdown)
    assert "Draw Molecular Structures" in all_markdown
    assert len(at.text_input) == 1

    at.text_input[0].set_value("CCO").run()
    assert len(at.exception) == 0
    assert len(at.error) == 0


def test_apptest_changelog_page() -> None:
    at = AppTest.from_file(CHANGELOG_PAGE, default_timeout=15).run()
    assert len(at.exception) == 0
    assert len(at.error) == 0

    all_markdown = "\n".join(m.value for m in at.markdown)
    assert f"py50 v{py50.__version__}" in all_markdown
    assert "2026.11.30" in all_markdown
    assert "2026.11.29" in all_markdown
    assert "2026.07.30" in all_markdown
    assert "2024.12.14" in all_markdown
    assert "2024.05.17" in all_markdown
    assert "v1.0.6" in all_markdown
    assert "Plots.pointplot()" in all_markdown
