"""Shared helpers for styling, data input, caching, session state, and downloads."""

from __future__ import annotations

import io
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import py50
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = APP_DIR.parent
IMG_DIR = APP_DIR / "img"
DATASET_DIR = REPO_ROOT / "dataset"
IC50_DATASET_DIR = DATASET_DIR / "IC50 Example"
STATS_DATASET_DIR = DATASET_DIR / "Statistics Example"

SAMPLE_LABELS: dict[str, dict[str, str]] = {
    "ic50": {
        "single_example.csv": "Single Compound (single_example.csv)",
        "single_example_negative.csv": "Single Compound — Reverse Curve (single_example_negative.csv)",
        "multiple_example.csv": "Multiple Compounds (multiple_example.csv)",
        "multiple_example_negative.csv": "Multiple Compounds — Reverse Curve (multiple_example_negative.csv)",
        "absolute_example.csv": "Absolute IC50 Example (absolute_example.csv)",
    },
    "statistics": {
        "anova.csv": "ANOVA Example (anova.csv)",
        "iris.csv": "Iris Dataset (iris.csv)",
        "penguins.csv": "Penguins Dataset (penguins.csv)",
        "tips.csv": "Tips Dataset — with Subgroups (tips.csv)",
    },
}


def get_py50_version() -> str:
    """Return the installed py50 version string."""
    return getattr(py50, "__version__", "1.3.0")


def inject_page_css() -> None:
    """Inject consistent, valid hyperlink styling across pages."""
    st.markdown(
        """<style>
a:link, a:visited {
    color: #3081D0;
    background-color: transparent;
}
a:hover, a:active {
    color: forestgreen;
    background-color: transparent;
}
</style>""",
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    """Parse uploaded CSV bytes with UTF-8 BOM and CRLF support."""
    return pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def load_sample_dataset(path_str: str) -> pd.DataFrame:
    """Load a bundled sample dataset CSV with UTF-8 BOM support."""
    return pd.read_csv(path_str, encoding="utf-8-sig")


def list_sample_datasets(category: str) -> dict[str, Path]:
    """Return an ordered mapping of display label -> CSV Path for a dataset category."""
    base_dir = IC50_DATASET_DIR if category == "ic50" else STATS_DATASET_DIR
    if not base_dir.exists():
        return {}

    preferred = SAMPLE_LABELS.get(category, {})
    available = {p.name: p for p in sorted(base_dir.glob("*.csv"))}
    ordered: dict[str, Path] = {}

    for filename, label in preferred.items():
        if filename in available:
            ordered[label] = available.pop(filename)
    for filename, path in available.items():
        ordered[filename] = path
    return ordered


def clean_pasted_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop completely blank rows from an editable pasted DataFrame."""
    if df is None or df.empty:
        return pd.DataFrame()
    cleaned = df.copy()
    is_blank = cleaned.apply(
        lambda col: col.isna() | (col.astype(str).str.strip() == "")
    )
    non_empty_rows = ~is_blank.all(axis=1)
    return cleaned.loc[non_empty_rows].reset_index(drop=True)


def render_tabular_input(
    *,
    option: str,
    category: str,
    paste_columns: list[str],
    state_prefix: str,
    page_key: str,
) -> tuple[pd.DataFrame | None, bool]:
    """Render Upload CSV / Load Sample Dataset / Paste Data inputs with session persistence.

    Returns ``(dataframe_or_none, is_paste_mode)``.
    """
    df_key = f"{state_prefix}_active_df"
    src_key = f"{state_prefix}_active_source"
    file_sig_key = f"{state_prefix}_uploaded_sig"
    uploader_gen_key = f"{page_key}_uploader_gen"

    if option == "Upload CSV File":
        uploader_gen = st.session_state.get(uploader_gen_key, 0)
        uploaded_file = st.file_uploader(
            "Upload .csv file",
            type=["csv"],
            key=f"{page_key}_csv_uploader_{uploader_gen}",
        )

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            sig = (uploaded_file.name, len(raw_bytes), hash(raw_bytes))
            if st.session_state.get(file_sig_key) != sig:
                try:
                    parsed = load_csv_bytes(raw_bytes)
                except Exception as exc:
                    st.error(f"Could not read CSV file `{uploaded_file.name}`: {exc}")
                    return None, False
                if parsed.empty:
                    st.warning("The uploaded CSV file is empty.")
                    return None, False
                st.session_state[df_key] = parsed
                st.session_state[src_key] = uploaded_file.name
                st.session_state[file_sig_key] = sig

        active_df: pd.DataFrame | None = st.session_state.get(df_key)
        active_src: str | None = st.session_state.get(src_key)

        if active_df is not None and not active_df.empty:
            header_col, clear_col = st.columns([4, 1])
            with header_col:
                st.subheader("Input Table")
                if active_src:
                    st.caption(f"Active dataset: `{active_src}` ({len(active_df)} rows × {len(active_df.columns)} columns)")
            with clear_col:
                if st.button("Clear dataset", key=f"{page_key}_clear_dataset"):
                    st.session_state.pop(df_key, None)
                    st.session_state.pop(src_key, None)
                    st.session_state.pop(file_sig_key, None)
                    st.session_state[uploader_gen_key] = uploader_gen + 1
                    st.rerun()

            edited_df = st.data_editor(
                active_df,
                num_rows="dynamic",
                width="stretch",
                key=f"{page_key}_upload_editor",
            )
            cleaned = clean_pasted_dataframe(edited_df)
            if cleaned.empty:
                st.warning("Input table has no rows remaining.")
                return None, False
            return cleaned, False

        st.info("Please upload a `.csv` file to get started, or switch to **Load Sample Dataset**.")
        return None, False

    if option == "Load Sample Dataset":
        samples = list_sample_datasets(category)
        if not samples:
            st.error("Bundled sample datasets directory was not found.")
            return None, False

        selected_label = st.selectbox(
            "Choose a sample dataset",
            options=list(samples.keys()),
            key=f"{page_key}_sample_select",
        )
        selected_path = samples[selected_label]
        try:
            sample_df = load_sample_dataset(str(selected_path))
        except Exception as exc:
            st.error(f"Could not load sample dataset `{selected_path.name}`: {exc}")
            return None, False

        # Persist into shared session state so Calculator -> Plot Curves carries over seamlessly
        st.session_state[df_key] = sample_df
        st.session_state[src_key] = selected_path.name

        st.subheader("Input Table")
        st.caption(f"Sample dataset: `{selected_path.name}` ({len(sample_df)} rows × {len(sample_df.columns)} columns)")
        st.dataframe(sample_df, width="stretch")
        return sample_df.copy(), False

    if option == "Paste Data":
        st.markdown("### Paste Data in Table")
        st.caption("Paste tabular values directly into the grid below. Add rows using the `+` button at the bottom.")
        template = pd.DataFrame([{col: "" for col in paste_columns}])
        edited_df = st.data_editor(
            template,
            num_rows="dynamic",
            width="stretch",
            key=f"{page_key}_paste_editor",
        )
        cleaned = clean_pasted_dataframe(edited_df)
        if cleaned.empty:
            st.info("Table is currently empty. Paste or enter data above to begin.")
            return None, True
        st.session_state[df_key] = cleaned
        st.session_state[src_key] = "Pasted Data"
        return cleaned, True

    return None, False


def download_csv_button(
    df: pd.DataFrame,
    *,
    file_name: str,
    label: str = "Download table as CSV",
    key: str | None = None,
) -> None:
    """Render a non-rerunning CSV download button for a DataFrame."""
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=file_name,
        mime="text/csv",
        on_click="ignore",
        key=key,
    )


def fig_to_png_bytes(fig: plt.Figure, *, dpi: int = 300) -> bytes:
    """Serialize a Matplotlib Figure to PNG bytes without closing it."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    return buf.getvalue()


def download_png_button(
    png_bytes: bytes,
    *,
    file_name: str = "plot.png",
    label: str = "Download Figure",
    key: str | None = None,
) -> None:
    """Render a non-rerunning PNG download button."""
    st.download_button(
        label=label,
        data=png_bytes,
        file_name=file_name,
        mime="image/png",
        on_click="ignore",
        key=key,
    )


def filter_user_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    """Return deduplicated UserWarning messages, ignoring DeprecationWarning/Pandas4Warning."""
    messages: list[str] = []
    seen: set[str] = set()
    for w in caught:
        if issubclass(w.category, UserWarning) and not issubclass(w.category, DeprecationWarning):
            msg = str(w.message).strip()
            if msg and msg not in seen:
                seen.add(msg)
                messages.append(msg)
    return messages
