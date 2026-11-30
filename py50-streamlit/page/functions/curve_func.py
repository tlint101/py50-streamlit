"""Logic and UI helpers for dose-response curve plotting with py50."""

from __future__ import annotations

import math
import warnings
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from py50 import CBMARKERS, CBPALETTE, PlotCurve

from page.functions.common import (
    download_png_button,
    fig_to_png_bytes,
    filter_user_warnings,
)

PLOT_TYPES: tuple[str, ...] = ("Single Plot", "Multi-Curve Plot", "Grid Plot")
PLOT_CAPTIONS: tuple[str, ...] = (
    "Classic single-compound dose-response curve",
    "Overlay all compounds on one plot",
    "Individual curves arranged in a tidy grid",
)
CONC_UNITS: tuple[str, ...] = ("µM", "nM", "pM")
DEFAULT_XSCALE_TICKS: dict[str, tuple[float, float] | None] = {
    "µM": (-2.5, 2.5),
    "nM": None,
    "pM": (3.0, 8.0),
}
XSCALE_PLACEHOLDERS: dict[str, str] = {
    "µM": "-2.5, 2.5",
    "nM": "0, 5",
    "pM": "3, 8",
}
LEGEND_LOCATIONS: tuple[str, ...] = (
    "best",
    "upper right",
    "upper left",
    "lower left",
    "lower right",
    "right",
    "center left",
    "center right",
    "lower center",
    "upper center",
    "center",
)
MARKER_OPTIONS: tuple[str, ...] = ("o", "^", "s", "D", "v", "<", ">", "p", "x", "+", "*")
ERRORBAR_LABELS: dict[str, str] = {
    "sd": "Standard Deviation ('sd')",
    "se": "Standard Error ('se')",
    "pi": "Percentile Interval ('pi')",
    "ci": "Confidence Interval ('ci')",
}
FONT_FAMILIES: tuple[str, ...] = ("DejaVu Sans", "sans-serif", "serif", "monospace")
DPI_OPTIONS: tuple[int, ...] = (150, 300, 600)


def get_default_xscale_ticks(conc_unit: str) -> tuple[float, float] | None:
    """Return unit-aware default log10 x-axis tick exponents for py50 PlotCurve."""
    return DEFAULT_XSCALE_TICKS.get(conc_unit, (-2.5, 2.5))


def parse_xscale_ticks(
    raw_input: str | None,
    conc_unit: str,
) -> tuple[tuple[float, float] | None, str | None]:
    """Parse and validate comma-separated x-axis log10 exponent bounds.

    Returns ``(ticks_tuple_or_none, warning_message_or_none)``.
    """
    default_ticks = get_default_xscale_ticks(conc_unit)
    if raw_input is None or not raw_input.strip():
        return default_ticks, None

    parts = [token.strip() for token in raw_input.split(",")]
    if len(parts) != 2 or any(not p for p in parts):
        return (
            default_ticks,
            "Invalid X-axis boundaries. Enter two comma-separated numbers "
            f"(for example `{XSCALE_PLACEHOLDERS.get(conc_unit, '-2.5, 2.5')}`). "
            "Using the unit-aware default range instead.",
        )

    try:
        xmin = float(parts[0])
        xmax = float(parts[1])
    except ValueError:
        return (
            default_ticks,
            "X-axis boundaries must be numeric values separated by a comma "
            f"(for example `{XSCALE_PLACEHOLDERS.get(conc_unit, '-2.5, 2.5')}`). "
            "Using the unit-aware default range instead.",
        )

    if not (math.isfinite(xmin) and math.isfinite(xmax)) or xmin >= xmax:
        return (
            default_ticks,
            "X-axis boundaries must be finite numbers with min < max "
            f"(got `{xmin}, {xmax}`). Using the unit-aware default range instead.",
        )

    return (xmin, xmax), None


def parse_csv_tokens(
    raw_input: str | None,
    default: tuple[str, ...],
) -> list[str] | tuple[str, ...]:
    """Split a comma-separated style string into non-empty tokens or return default."""
    if raw_input is None or not raw_input.strip():
        return default
    tokens = [token.strip() for token in raw_input.split(",") if token.strip()]
    return tokens if tokens else default


def infer_default_ic50_columns(
    columns: list[str],
    saved_cols: dict[str, str] | None = None,
) -> tuple[int, int, int]:
    """Infer distinct default ``(name_idx, conc_idx, resp_idx)`` for an IC50 table."""
    if len(columns) < 3:
        raise ValueError("At least 3 columns are required.")

    lowered = [str(col).strip().lower() for col in columns]
    used: set[int] = set()

    def _pick(saved_key: str, patterns: tuple[str, ...]) -> int | None:
        if isinstance(saved_cols, dict):
            saved_val = saved_cols.get(saved_key)
            if saved_val in columns:
                idx = columns.index(saved_val)
                if idx not in used:
                    used.add(idx)
                    return idx
        for pattern in patterns:
            for idx, col_l in enumerate(lowered):
                if idx not in used and pattern == col_l:
                    used.add(idx)
                    return idx
        for pattern in patterns:
            for idx, col_l in enumerate(lowered):
                if idx not in used and pattern in col_l:
                    used.add(idx)
                    return idx
        return None

    name_idx = _pick(
        "name",
        ("compound name", "drug name", "compound", "drug", "name"),
    )
    conc_idx = _pick(
        "conc",
        ("compound conc", "drug concentration", "concentration", "conc", "dose"),
    )
    resp_idx = _pick(
        "resp",
        (
            "% inhibition avg",
            "inhibition avg",
            "average response",
            "avg response",
            "avg",
            "response",
            "inhibition",
        ),
    )

    def _fallback(idx: int | None) -> int:
        if idx is not None:
            return idx
        for candidate in range(len(columns)):
            if candidate not in used:
                used.add(candidate)
                return candidate
        return 0

    return _fallback(name_idx), _fallback(conc_idx), _fallback(resp_idx)


def infer_default_replicate_columns(
    columns: list[str],
    name_col: str,
    conc_col: str,
) -> list[str]:
    """Infer default replicate response columns (2+) excluding name/concentration columns."""
    candidates = [col for col in columns if col not in {name_col, conc_col}]
    if len(candidates) <= 2:
        return candidates

    summary_tokens = ("avg", "average", "mean", "std", "sd", "sem", "err")
    non_summary = [
        col
        for col in candidates
        if not any(tok in str(col).strip().lower() for tok in summary_tokens)
    ]
    if len(non_summary) >= 2:
        return non_summary
    return candidates[:2]


def prepare_curve_dataframe(
    df: pd.DataFrame,
    name_col: str,
    conc_col: str,
    resp_col: str | list[str],
) -> tuple[pd.DataFrame, int]:
    """Validate and coerce selected curve columns to clean types.

    Supports either a single response column name or a list of replicate columns.
    Returns ``(clean_df, dropped_row_count)``.
    """
    resp_cols = [resp_col] if isinstance(resp_col, str) else list(resp_col)
    if not resp_cols:
        return pd.DataFrame(columns=[name_col, conc_col]), len(df)

    subset = df[[name_col, conc_col, *resp_cols]].copy()
    initial_rows = len(subset)

    raw_names = subset[name_col]
    valid_name = raw_names.notna() & (raw_names.astype(str).str.strip() != "")
    subset[name_col] = raw_names.astype(str).str.strip()

    subset[conc_col] = pd.to_numeric(subset[conc_col], errors="coerce")
    valid_mask = valid_name & subset[conc_col].notna() & np.isfinite(subset[conc_col])

    for col in resp_cols:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")
        valid_mask &= subset[col].notna() & np.isfinite(subset[col])

    cleaned = subset.loc[valid_mask].reset_index(drop=True)
    dropped = initial_rows - len(cleaned)
    return cleaned, dropped


def build_curve_figure(
    df: pd.DataFrame,
    *,
    fig_type: str,
    name_col: str,
    conc_col: str,
    resp_col: str | list[str],
    query: str | None = None,
    title: str | None = None,
    titlesize: int = 16,
    font_family: str = "DejaVu Sans",
    xlabel: str = "",
    ylabel: str = "",
    axis_fontsize: int = 14,
    conc_unit: str = "µM",
    xscale: str = "log",
    xscale_ticks: tuple[float, float] | None = (-2.5, 2.5),
    ymax: float | None = None,
    ymin: float | None = None,
    line_color: str | list[str] | tuple[str, ...] = "black",
    line_width: float = 1.5,
    errorbar: str | None = "sd",
    marker: str | list[str] | tuple[str, ...] = "o",
    markersize: int = 8,
    legend: bool = False,
    legend_loc: str = "best",
    box: bool = False,
    box_target: str | None = None,
    box_color: str = "gray",
    box_intercept: float | None = 50.0,
    conc_target: float | None = None,
    hline: float | None = None,
    hline_color: str = "gray",
    vline: float | None = None,
    vline_color: str = "gray",
    column_num: int = 2,
    figsize: tuple[float, float] = (8.0, 6.0),
) -> tuple[plt.Figure, list[str]]:
    """Build a py50 PlotCurve Figure inside a scoped Matplotlib rc_context.

    Guarantees no stray Matplotlib figures remain open if py50 raises mid-render.
    Returns ``(figure, filtered_user_warnings)``.
    """
    if fig_type == "Grid Plot" and isinstance(resp_col, list):
        raise ValueError(
            "Grid Plot requires a single response column "
            "(py50 1.3.0 grid_curve_plot does not support replicate error bars)."
        )

    before_fignums = set(plt.get_fignums())
    plot_data = PlotCurve(
        data=df,
        name_col=name_col,
        concentration_col=conc_col,
        response_col=resp_col,
    )

    try:
        with plt.rc_context({"font.family": font_family}):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                if fig_type == "Single Plot":
                    fig = plot_data.curve_plot(
                        concentration_col=conc_col,
                        response_col=resp_col,
                        name_col=name_col,
                        query=query,
                        title=title,
                        titlesize=titlesize,
                        xlabel=xlabel,
                        ylabel=ylabel,
                        axis_fontsize=axis_fontsize,
                        conc_unit=conc_unit,
                        xscale=xscale,
                        xscale_ticks=xscale_ticks,
                        ymax=ymax,
                        ymin=ymin,
                        line_color=line_color,
                        line_width=float(line_width),
                        errorbar=errorbar,
                        marker=marker,
                        markersize=int(markersize),
                        legend=legend,
                        legend_loc=legend_loc,
                        box=box,
                        box_color=box_color,
                        box_intercept=box_intercept,
                        conc_target=conc_target,
                        hline=hline,
                        hline_color=hline_color,
                        vline=vline,
                        vline_color=vline_color,
                        figsize=figsize,
                        verbose=False,
                    )
                elif fig_type == "Multi-Curve Plot":
                    fig = plot_data.multi_curve_plot(
                        concentration_col=conc_col,
                        response_col=resp_col,
                        name_col=name_col,
                        title=title,
                        titlesize=titlesize,
                        xlabel=xlabel,
                        ylabel=ylabel,
                        axis_fontsize=axis_fontsize,
                        conc_unit=conc_unit,
                        xscale=xscale,
                        xscale_ticks=xscale_ticks,
                        ymax=ymax,
                        ymin=ymin,
                        line_color=line_color,
                        line_width=float(line_width),
                        errorbar=errorbar,
                        marker=marker,
                        markersize=int(markersize),
                        legend=legend,
                        legend_loc=legend_loc,
                        box_target=box_target,
                        box_color=box_color,
                        box_intercept=box_intercept,
                        hline=hline,
                        hline_color=hline_color,
                        vline=vline,
                        vline_color=vline_color,
                        figsize=figsize,
                        verbose=False,
                    )
                elif fig_type == "Grid Plot":
                    fig = plot_data.grid_curve_plot(
                        concentration_col=conc_col,
                        response_col=resp_col,
                        name_col=name_col,
                        column_num=int(column_num),
                        title=title,
                        titlesize=titlesize,
                        xlabel=xlabel,
                        ylabel=ylabel,
                        conc_unit=conc_unit,
                        xscale=xscale,
                        xscale_ticks=xscale_ticks,
                        ymax=ymax,
                        ymin=ymin,
                        line_color=line_color,
                        line_width=float(line_width),
                        box=box,
                        box_color=box_color,
                        box_intercept=box_intercept,
                        hline=hline,
                        hline_color=hline_color,
                        vline=vline,
                        vline_color=vline_color,
                        figsize=figsize,
                        verbose=False,
                    )
                else:
                    raise ValueError(f"Unsupported figure type: {fig_type!r}")
    except Exception:
        for num in set(plt.get_fignums()) - before_fignums:
            plt.close(num)
        raise

    return fig, filter_user_warnings(caught)


class Plot_Logic:
    """Orchestrates column validation, sidebar styling controls, and curve rendering."""

    def __init__(self, data: pd.DataFrame | None = None):
        self.df = data

    @staticmethod
    def label_plot_options(
        *,
        title: str | None = None,
        titlesize: int | float | None = None,
        font_family: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        axis_fontsize: int | float | None = None,
        ymax: int | float | None = None,
        ymin: int | float | None = None,
        default_titlesize: int = 16,
        default_axis_fontsize: int = 14,
    ) -> tuple[dict[str, Any], str | None]:
        """Normalize label & Y-limit options without coercing None to 0."""
        clean_title = title.strip() if isinstance(title, str) and title.strip() else None
        clean_font = (
            font_family.strip()
            if isinstance(font_family, str) and font_family.strip()
            else "DejaVu Sans"
        )
        clean_titlesize = int(titlesize) if titlesize is not None else default_titlesize
        clean_axis_fontsize = (
            int(axis_fontsize) if axis_fontsize is not None else default_axis_fontsize
        )
        clean_ymax = float(ymax) if ymax is not None else None
        clean_ymin = float(ymin) if ymin is not None else None

        warning_msg: str | None = None
        if clean_ymin is not None and clean_ymax is not None and clean_ymin >= clean_ymax:
            warning_msg = (
                "Y-Axis Min must be less than Y-Axis Max. "
                "Using automatic Y-axis limits instead."
            )
            clean_ymin = None
            clean_ymax = None

        options: dict[str, Any] = {
            "title": clean_title,
            "titlesize": clean_titlesize,
            "font_family": clean_font,
            "xlabel": xlabel if xlabel is not None else "",
            "ylabel": ylabel if ylabel is not None else "",
            "axis_fontsize": clean_axis_fontsize,
            "ymax": clean_ymax,
            "ymin": clean_ymin,
        }
        return options, warning_msg

    @staticmethod
    def xscale_options(
        xoptions: bool = True,
        *,
        key_prefix: str = "curves",
    ) -> tuple[str, str, tuple[float, float] | None, str | None]:
        """Render X-axis unit/scale/boundary widgets and return validated values.

        Returns ``(conc_unit, xscale, xscale_ticks, warning_message_or_none)``.
        """
        if not xoptions:
            return "µM", "log", get_default_xscale_ticks("µM"), None

        st.caption(
            "Input concentrations in your table are assumed to be in **nM** and "
            "converted automatically to the selected display unit "
            "(`nM`: ×1, `µM`: ÷1,000, `pM`: ×1,000)."
        )
        conc_unit = st.radio(
            "Display Concentration Unit",
            options=CONC_UNITS,
            index=0,
            horizontal=True,
            key=f"{key_prefix}_conc_unit",
        )
        linear_scale = st.checkbox(
            "Use Linear X-Axis Scale",
            value=False,
            key=f"{key_prefix}_linear_scale",
        )
        xscale = "linear" if linear_scale else "log"

        xscale_ticks_input = st.text_input(
            "X-Axis Boundaries (log10 exponents, optional)",
            value="",
            placeholder=XSCALE_PLACEHOLDERS.get(conc_unit, "-2.5, 2.5"),
            help=(
                "Two comma-separated log10 exponents (min, max) controlling the fitted "
                "curve range. Leave blank for unit-aware defaults: "
                "µM (-2.5, 2.5), nM (0, 5), pM (3, 8)."
            ),
            key=f"{key_prefix}_xscale_ticks",
        )
        xscale_ticks, tick_warning = parse_xscale_ticks(xscale_ticks_input, conc_unit)
        return conc_unit, xscale, xscale_ticks, tick_warning

    @staticmethod
    def legend_logic(
        legend: bool = True,
        *,
        key_prefix: str = "curves",
        default_show: bool = False,
    ) -> tuple[bool, str]:
        """Render legend visibility + validated Matplotlib location selectbox."""
        if not legend:
            return False, "best"

        show_legend = st.checkbox(
            "Show Legend",
            value=default_show,
            key=f"{key_prefix}_show_legend",
        )
        legend_loc = st.selectbox(
            "Legend Location",
            options=LEGEND_LOCATIONS,
            index=0,
            key=f"{key_prefix}_legend_loc",
        )
        return show_legend, legend_loc

    @staticmethod
    def _hline_vline_inputs(key_prefix: str) -> tuple[float | None, str, float | None, str]:
        """Render optional horizontal/vertical reference line controls."""
        hline = st.number_input(
            "Horizontal Line — Response % (optional)",
            value=None,
            step=5.0,
            placeholder="Leave blank to omit",
            key=f"{key_prefix}_hline",
        )
        hline_color_raw = st.text_input(
            "Horizontal Line Color",
            value="gray",
            placeholder="Color name or hex code",
            key=f"{key_prefix}_hline_color",
        )
        vline = st.number_input(
            "Vertical Line — Concentration in Display Units (optional)",
            value=None,
            step=1.0,
            placeholder="Leave blank to omit",
            key=f"{key_prefix}_vline",
        )
        vline_color_raw = st.text_input(
            "Vertical Line Color",
            value="gray",
            placeholder="Color name or hex code",
            key=f"{key_prefix}_vline_color",
        )

        hline_color = hline_color_raw.strip() if hline_color_raw and hline_color_raw.strip() else "gray"
        vline_color = vline_color_raw.strip() if vline_color_raw and vline_color_raw.strip() else "gray"
        return (
            float(hline) if hline is not None else None,
            hline_color,
            float(vline) if vline is not None else None,
            vline_color,
        )

    def _collect_sidebar_options(
        self,
        *,
        fig_type: str,
        unique_compounds: list[str],
        show_errorbars: bool = False,
    ) -> tuple[dict[str, Any], list[str]]:
        """Render organized sidebar expanders inside a st.form to avoid rerun lag."""
        slug_map = {
            "Single Plot": "single",
            "Multi-Curve Plot": "multi",
            "Grid Plot": "grid",
        }
        slug = slug_map[fig_type]
        default_titlesize = {"Single Plot": 16, "Multi-Curve Plot": 12, "Grid Plot": 20}[fig_type]
        default_axis_fontsize = {"Single Plot": 14, "Multi-Curve Plot": 10, "Grid Plot": 14}[fig_type]
        default_width = 9.0 if fig_type == "Grid Plot" else 6.5
        default_height = 5.5 if fig_type == "Grid Plot" else 5.0

        form_warnings: list[str] = []

        st.sidebar.header(f"{fig_type} Options")
        with st.sidebar.form(key=f"curves_form_{slug}"):
            with st.expander("Labels & Typography", expanded=False):
                title_input = st.text_input(
                    "Plot Title",
                    value="",
                    placeholder="Optional figure title",
                    key=f"curves_{slug}_title",
                )
                font_family = st.selectbox(
                    "Figure Font",
                    options=FONT_FAMILIES,
                    index=0,
                    key=f"curves_{slug}_font",
                )
                titlesize = st.number_input(
                    "Title Font Size",
                    min_value=6,
                    max_value=48,
                    value=default_titlesize,
                    step=1,
                    key=f"curves_{slug}_titlesize",
                )
                xlabel = st.text_input(
                    "X-Axis Label",
                    value="",
                    placeholder="e.g. Concentration (µM)",
                    key=f"curves_{slug}_xlabel",
                )
                ylabel = st.text_input(
                    "Y-Axis Label",
                    value="",
                    placeholder="e.g. % Inhibition",
                    key=f"curves_{slug}_ylabel",
                )
                if fig_type != "Grid Plot":
                    axis_fontsize: int | None = int(
                        st.number_input(
                            "Axis Label Font Size",
                            min_value=6,
                            max_value=36,
                            value=default_axis_fontsize,
                            step=1,
                            key=f"curves_{slug}_axis_fontsize",
                        )
                    )
                else:
                    axis_fontsize = None
                ymin = st.number_input(
                    "Y-Axis Min (optional)",
                    value=None,
                    step=10.0,
                    placeholder="Auto",
                    key=f"curves_{slug}_ymin",
                )
                ymax = st.number_input(
                    "Y-Axis Max (optional)",
                    value=None,
                    step=10.0,
                    placeholder="Auto",
                    key=f"curves_{slug}_ymax",
                )

            with st.expander("X-Axis & Units", expanded=True):
                conc_unit, xscale, xscale_ticks, tick_warning = self.xscale_options(
                    xoptions=True,
                    key_prefix=f"curves_{slug}",
                )
                if tick_warning:
                    form_warnings.append(tick_warning)

            with st.expander("Line & Layout Style", expanded=show_errorbars):
                errorbar: str | None = "sd"
                markersize = 8
                if fig_type == "Single Plot":
                    line_color_raw = st.text_input(
                        "Line Color",
                        value="black",
                        placeholder="Color name or hex code",
                        key=f"curves_{slug}_line_color",
                    )
                    line_color: str | list[str] | tuple[str, ...] = (
                        line_color_raw.strip()
                        if line_color_raw and line_color_raw.strip()
                        else "black"
                    )
                    line_width = float(
                        st.number_input(
                            "Line Width",
                            min_value=0.1,
                            max_value=10.0,
                            value=1.5,
                            step=0.25,
                            format="%.2f",
                            key=f"curves_{slug}_line_width",
                        )
                    )
                    marker: str | list[str] | tuple[str, ...] = st.selectbox(
                        "Marker Style",
                        options=MARKER_OPTIONS,
                        index=0,
                        key=f"curves_{slug}_marker",
                    )
                    if show_errorbars:
                        errorbar = st.selectbox(
                            "Error Bar Type",
                            options=list(ERRORBAR_LABELS.keys()),
                            format_func=lambda k: ERRORBAR_LABELS[k],
                            index=0,
                            key=f"curves_{slug}_errorbar",
                        )
                        markersize = int(
                            st.slider(
                                "Marker Size",
                                min_value=2,
                                max_value=20,
                                value=8,
                                step=1,
                                key=f"curves_{slug}_markersize",
                            )
                        )
                    column_num = 2
                elif fig_type == "Multi-Curve Plot":
                    line_color_raw = st.text_input(
                        "Line Colors (comma-separated, optional)",
                        value="",
                        placeholder="Leave blank for colorblind-safe palette",
                        key=f"curves_{slug}_line_color",
                    )
                    line_color = parse_csv_tokens(line_color_raw, CBPALETTE)
                    line_width = float(
                        st.number_input(
                            "Line Width",
                            min_value=0.1,
                            max_value=10.0,
                            value=1.5,
                            step=0.25,
                            format="%.2f",
                            key=f"curves_{slug}_line_width",
                        )
                    )
                    marker_raw = st.text_input(
                        "Marker Styles (comma-separated, optional)",
                        value="",
                        placeholder="Leave blank for default markers (o, ^, s, D...)",
                        key=f"curves_{slug}_marker",
                    )
                    marker = parse_csv_tokens(marker_raw, CBMARKERS)
                    if show_errorbars:
                        errorbar = st.selectbox(
                            "Error Bar Type",
                            options=list(ERRORBAR_LABELS.keys()),
                            format_func=lambda k: ERRORBAR_LABELS[k],
                            index=0,
                            key=f"curves_{slug}_errorbar",
                        )
                        markersize = int(
                            st.slider(
                                "Marker Size",
                                min_value=2,
                                max_value=20,
                                value=8,
                                step=1,
                                key=f"curves_{slug}_markersize",
                            )
                        )
                    column_num = 2
                else:
                    line_color_raw = st.text_input(
                        "Line Colors (comma-separated, optional)",
                        value="",
                        placeholder="Leave blank for colorblind-safe palette",
                        key=f"curves_{slug}_line_color",
                    )
                    line_color = parse_csv_tokens(line_color_raw, CBPALETTE)
                    line_width = float(
                        st.number_input(
                            "Line Width",
                            min_value=0.1,
                            max_value=10.0,
                            value=1.5,
                            step=0.25,
                            format="%.2f",
                            key=f"curves_{slug}_line_width",
                        )
                    )
                    marker = "o"
                    column_num = int(
                        st.slider(
                            "Grid Columns",
                            min_value=1,
                            max_value=4,
                            value=2,
                            step=1,
                            key=f"curves_{slug}_column_num",
                        )
                    )

            if fig_type != "Grid Plot":
                with st.expander("Legend", expanded=False):
                    show_legend, legend_loc = self.legend_logic(
                        legend=True,
                        key_prefix=f"curves_{slug}",
                        default_show=(fig_type == "Multi-Curve Plot"),
                    )
            else:
                show_legend, legend_loc = False, "best"

            with st.expander("Highlights & Reference Lines", expanded=False):
                box = False
                box_target: str | None = None
                conc_target: float | None = None

                if fig_type == "Single Plot":
                    box = st.checkbox(
                        "Enable IC Box Highlight",
                        value=False,
                        key=f"curves_{slug}_box",
                    )
                    box_color_raw = st.text_input(
                        "Box Color",
                        value="gray",
                        placeholder="Color name or hex code",
                        key=f"curves_{slug}_box_color",
                    )
                    box_intercept = st.number_input(
                        "Box Response Percentage (%)",
                        value=50.0,
                        step=5.0,
                        key=f"curves_{slug}_box_intercept",
                    )
                    conc_target_input = st.number_input(
                        "Specific Concentration Override (optional, in display units)",
                        value=None,
                        step=1.0,
                        placeholder="Leave blank to use Response %",
                        help="Overrides Response % for box highlight; must match X-axis display units.",
                        key=f"curves_{slug}_conc_target",
                    )
                    conc_target = float(conc_target_input) if conc_target_input is not None else None
                elif fig_type == "Multi-Curve Plot":
                    box_enabled = st.checkbox(
                        "Highlight Compound IC Box",
                        value=False,
                        key=f"curves_{slug}_box_enabled",
                    )
                    target_key = f"curves_{slug}_box_target"
                    if target_key in st.session_state and st.session_state[target_key] not in unique_compounds:
                        del st.session_state[target_key]
                    selected_box_target = st.selectbox(
                        "Compound to Highlight",
                        options=unique_compounds,
                        index=0,
                        key=target_key,
                    )
                    box_target = selected_box_target if box_enabled else None
                    box_color_raw = st.text_input(
                        "Box Color",
                        value="gray",
                        placeholder="Color name or hex code",
                        key=f"curves_{slug}_box_color",
                    )
                    box_intercept = st.number_input(
                        "Box Response Percentage (%)",
                        value=50.0,
                        step=5.0,
                        key=f"curves_{slug}_box_intercept",
                    )
                else:
                    box = st.checkbox(
                        "Enable IC Box Highlight on All Subplots",
                        value=False,
                        key=f"curves_{slug}_box",
                    )
                    box_color_raw = st.text_input(
                        "Box Color",
                        value="gray",
                        placeholder="Color name or hex code",
                        key=f"curves_{slug}_box_color",
                    )
                    box_intercept = st.number_input(
                        "Box Response Percentage (%)",
                        value=50.0,
                        step=5.0,
                        key=f"curves_{slug}_box_intercept",
                    )

                box_color = box_color_raw.strip() if box_color_raw and box_color_raw.strip() else "gray"
                hline, hline_color, vline, vline_color = self._hline_vline_inputs(f"curves_{slug}")

            with st.expander("Figure Size & Export", expanded=False):
                fig_width = st.slider(
                    "Figure Width (inches)",
                    min_value=2.0,
                    max_value=20.0,
                    value=float(default_width),
                    step=0.5,
                    key=f"curves_{slug}_width",
                )
                fig_height = st.slider(
                    "Figure Height (inches)",
                    min_value=2.0,
                    max_value=20.0,
                    value=float(default_height),
                    step=0.5,
                    key=f"curves_{slug}_height",
                )
                dpi = int(
                    st.selectbox(
                        "PNG Export DPI",
                        options=DPI_OPTIONS,
                        index=1,
                        key=f"curves_{slug}_dpi",
                    )
                )

            st.form_submit_button(
                "Apply Plot Settings",
                type="primary",
                width="stretch",
            )

        label_opts, label_warning = self.label_plot_options(
            title=title_input,
            titlesize=titlesize,
            font_family=font_family,
            xlabel=xlabel,
            ylabel=ylabel,
            axis_fontsize=axis_fontsize,
            ymax=ymax,
            ymin=ymin,
            default_titlesize=default_titlesize,
            default_axis_fontsize=default_axis_fontsize,
        )
        if label_warning:
            form_warnings.append(label_warning)

        options: dict[str, Any] = {
            **label_opts,
            "conc_unit": conc_unit,
            "xscale": xscale,
            "xscale_ticks": xscale_ticks,
            "line_color": line_color,
            "line_width": line_width,
            "errorbar": errorbar,
            "marker": marker,
            "markersize": markersize,
            "legend": show_legend,
            "legend_loc": legend_loc,
            "box": box,
            "box_target": box_target,
            "box_color": box_color,
            "box_intercept": float(box_intercept) if box_intercept is not None else 50.0,
            "conc_target": conc_target,
            "hline": hline,
            "hline_color": hline_color,
            "vline": vline,
            "vline_color": vline_color,
            "column_num": column_num,
            "figsize": (float(fig_width), float(fig_height)),
            "dpi": dpi,
        }
        return options, form_warnings

    def plot_program(self, df: pd.DataFrame | None = None, paste: bool = False) -> None:
        """Render column selection, figure-type controls, curve plot, and PNG download."""
        source_df = df if df is not None else self.df
        if source_df is None or source_df.empty:
            st.warning("No data available to plot.")
            return

        if len(source_df.columns) < 3:
            st.warning(
                "At least 3 columns (Compound Name, Concentration, and Response) "
                "are required to generate dose-response curves."
            )
            return

        col_header = [str(c) for c in source_df.columns.tolist()]
        saved_cols = st.session_state.get("ic50_cols")
        name_idx, conc_idx, resp_idx = infer_default_ic50_columns(col_header, saved_cols)

        for widget_key in ("curves_name_col", "curves_conc_col", "curves_resp_col"):
            if widget_key in st.session_state and st.session_state[widget_key] not in col_header:
                del st.session_state[widget_key]

        can_use_errorbars = len(col_header) >= 4
        current_fig_type = st.session_state.get("curves_fig_type", PLOT_TYPES[0])
        errorbars_requested = bool(st.session_state.get("curves_show_errorbars", False))
        use_errorbars = errorbars_requested and can_use_errorbars and current_fig_type != "Grid Plot"

        col1, col2, col3 = st.columns(3)
        with col1:
            name_col = st.selectbox(
                "Compound / Drug Name",
                options=col_header,
                index=name_idx,
                key="curves_name_col",
            )
        with col2:
            conc_col = st.selectbox(
                "Concentration (input assumed nM)",
                options=col_header,
                index=conc_idx,
                key="curves_conc_col",
            )
        with col3:
            if use_errorbars:
                replicate_options = [c for c in col_header if c not in {name_col, conc_col}]
                rep_sig = (tuple(col_header), name_col, conc_col)
                existing_reps = st.session_state.get("curves_resp_cols")
                if (
                    existing_reps is None
                    or st.session_state.get("curves_resp_cols_sig") != rep_sig
                    or any(c not in replicate_options for c in existing_reps)
                ):
                    st.session_state["curves_resp_cols"] = infer_default_replicate_columns(
                        col_header, name_col, conc_col
                    )
                    st.session_state["curves_resp_cols_sig"] = rep_sig
                resp_col: str | list[str] = st.multiselect(
                    "Replicate Response Columns (2+)",
                    options=replicate_options,
                    key="curves_resp_cols",
                )
            else:
                resp_col = st.selectbox(
                    "Response Column",
                    options=col_header,
                    index=resp_idx,
                    key="curves_resp_col",
                )

        fig_col, err_col = st.columns([3, 1.3], vertical_alignment="center")
        with fig_col:
            st.subheader("Select Figure Type")
            fig_type = st.radio(
                "Select Figure Type",
                options=PLOT_TYPES,
                captions=PLOT_CAPTIONS,
                horizontal=True,
                label_visibility="collapsed",
                key="curves_fig_type",
            )
        with err_col:
            st.subheader("Error Bars")
            show_errorbars = st.checkbox(
                "Show Error Bars",
                disabled=not (can_use_errorbars and fig_type != "Grid Plot"),
                help=(
                    "Plot replicate error bars using 2 or more response columns "
                    "(supported on Single Plot and Multi-Curve Plot in py50 1.3.0)."
                ),
                key="curves_show_errorbars",
            )
            if fig_type == "Grid Plot":
                st.caption("Not supported on Grid Plot in py50 1.3.0.")
            elif not can_use_errorbars:
                st.caption("Requires at least 2 replicate response columns (4+ columns total).")
            elif show_errorbars:
                st.caption("Configure Error Bar Type & Marker Size in the sidebar.")

        active_errorbars = show_errorbars and can_use_errorbars and fig_type != "Grid Plot"

        if name_col == conc_col:
            st.warning(
                "Please select distinct columns for Compound Name and Concentration."
            )
            return

        if active_errorbars:
            if not isinstance(resp_col, list) or len(resp_col) < 2:
                st.warning(
                    "Please select at least 2 replicate response columns above to plot "
                    "error bars, or uncheck **Show Error Bars**."
                )
                return
            saved_resp = (
                saved_cols.get("resp")
                if isinstance(saved_cols, dict) and saved_cols.get("resp") in col_header
                else resp_col[0]
            )
        else:
            if not isinstance(resp_col, str):
                resp_col = col_header[resp_idx]
            if len({name_col, conc_col, resp_col}) != 3:
                st.warning(
                    "Please select three distinct columns for Compound Name, "
                    "Concentration, and Response."
                )
                return
            saved_resp = resp_col

        st.session_state["ic50_cols"] = {
            "name": name_col,
            "conc": conc_col,
            "resp": saved_resp,
        }

        prepared_df, dropped_rows = prepare_curve_dataframe(
            source_df,
            name_col=name_col,
            conc_col=conc_col,
            resp_col=resp_col,
        )
        if dropped_rows > 0:
            st.warning(
                f"Dropped {dropped_rows} row(s) with missing or non-numeric "
                "concentration/response values."
            )
        if prepared_df.empty:
            st.error(
                "No valid numeric rows remain after cleaning. "
                "Verify that the Concentration and Response columns contain numeric values."
            )
            return

        with st.expander("Selected Columns Preview", expanded=False):
            st.dataframe(prepared_df, width="stretch")

        unique_compounds = prepared_df[name_col].drop_duplicates().tolist()
        if not unique_compounds:
            st.error("No valid compound names found in the selected name column.")
            return

        query_drug: str | None = None
        if fig_type == "Single Plot":
            if len(unique_compounds) == 1:
                query_drug = unique_compounds[0]
                st.caption(f"Plotting single compound: **{query_drug}**")
            else:
                st.info(
                    f"Detected {len(unique_compounds)} compounds. Choose a target compound "
                    "below, or switch to **Multi-Curve Plot** or **Grid Plot**."
                )
                query_key = "curves_single_query"
                if query_key in st.session_state and st.session_state[query_key] not in unique_compounds:
                    del st.session_state[query_key]
                query_drug = st.selectbox(
                    "Target Compound",
                    options=unique_compounds,
                    index=0,
                    key=query_key,
                )
        elif fig_type == "Multi-Curve Plot":
            if len(unique_compounds) == 1:
                st.info(
                    f"Only 1 compound (**{unique_compounds[0]}**) detected. "
                    "You can still view it here or switch to **Single Plot**."
                )
            else:
                st.caption(
                    f"Plotting {len(unique_compounds)} compounds: "
                    f"{', '.join(unique_compounds)}"
                )
        else:
            if len(unique_compounds) == 1:
                st.info(
                    f"Only 1 compound (**{unique_compounds[0]}**) detected. "
                    "Grid Plot works best with multiple compounds."
                )
            else:
                st.caption(
                    f"Plotting {len(unique_compounds)} compounds in a grid: "
                    f"{', '.join(unique_compounds)}"
                )

        options, form_warnings = self._collect_sidebar_options(
            fig_type=fig_type,
            unique_compounds=unique_compounds,
            show_errorbars=active_errorbars,
        )
        for msg in form_warnings:
            st.warning(msg)

        file_name_map = {
            "Single Plot": "single_curve.png",
            "Multi-Curve Plot": "multi_curve.png",
            "Grid Plot": "grid_curve.png",
        }
        file_name = file_name_map[fig_type]
        dpi = int(options.pop("dpi"))

        caption_parts = [
            f"X-axis display unit: **{options['conc_unit']}** "
            "(py50 assumes input concentrations are in **nM** and converts them automatically)."
        ]
        if active_errorbars and isinstance(resp_col, list):
            eb_label = ERRORBAR_LABELS.get(str(options.get("errorbar")), str(options.get("errorbar")))
            caption_parts.append(
                f"Replicate error bars ({eb_label}) across: **{', '.join(resp_col)}**."
            )
        st.caption(" ".join(caption_parts))

        before_fignums = set(plt.get_fignums())
        fig: plt.Figure | None = None
        png_bytes: bytes | None = None
        user_warnings: list[str] = []

        col_ratios = [0.35, 3.0, 0.35] if fig_type == "Grid Plot" else [0.9, 2.0, 0.9]
        _, plot_col, _ = st.columns(col_ratios)

        try:
            with st.spinner("Fitting 4PL curve and generating figure..."):
                fig, user_warnings = build_curve_figure(
                    prepared_df,
                    fig_type=fig_type,
                    name_col=name_col,
                    conc_col=conc_col,
                    resp_col=resp_col,
                    query=query_drug,
                    **options,
                )
            with plot_col:
                st.pyplot(fig, width="stretch")
            png_bytes = fig_to_png_bytes(fig, dpi=dpi)
        except Exception as exc:
            st.error(
                f"Could not generate {fig_type.lower()}: {exc}. "
                "Check your selected columns, numeric data, and styling options."
            )
            return
        finally:
            if fig is not None:
                plt.close(fig)
            for num in set(plt.get_fignums()) - before_fignums:
                plt.close(num)

        for warn_msg in user_warnings:
            st.info(warn_msg)

        if png_bytes is not None:
            with plot_col:
                download_png_button(
                    png_bytes,
                    file_name=file_name,
                    label="Download Figure (PNG)",
                    key=f"curves_download_{fig_type.lower().replace(' ', '_').replace('-', '_')}",
                )
