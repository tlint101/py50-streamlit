"""Statistical analysis and plotting logic for the Statistics Calculator page."""

from __future__ import annotations

import warnings
from collections import namedtuple
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from py50 import Plots, Stats

from page.functions.common import (
    download_csv_button,
    download_png_button,
    fig_to_png_bytes,
    filter_user_warnings,
)

# Backwards-compatible mapping from UI post-hoc test name to py50 test identifier
MODEL = namedtuple("STAT_TEST", ["test_selection", "py50_test"])

TEST_LIST = [
    MODEL("Tukey", "tukey"),
    MODEL("Games-Howell", "gameshowell"),
    MODEL("Pairwise T-Tests", "pairwise-parametric"),
    MODEL("Wilcoxon", "wilcoxon"),
    MODEL("Pairwise Mann-Whitney U", "mannu"),
    MODEL("Pairwise T-Tests (Non-Parametric)", "pairwise-nonparametric"),
]

POST_HOC_TESTS: list[str] = [m.test_selection for m in TEST_LIST]
POST_HOC_CAPTIONS: list[str] = [
    "Parametric",
    "Parametric",
    "Parametric",
    "Non-Parametric",
    "Non-Parametric",
    "Non-Parametric",
]
POST_HOC_TO_PY50: dict[str, str] = {m.test_selection: m.py50_test for m in TEST_LIST}
PY50_TO_POST_HOC: dict[str, str] = {m.py50_test: m.test_selection for m in TEST_LIST}
VALID_PLOT_TESTS: frozenset[str] = frozenset(POST_HOC_TO_PY50.values())
SUBGROUP_ANNOTATED_TESTS: frozenset[str] = frozenset({"mannu", "wilcoxon"})

OMNIBUS_TESTS: list[str] = [
    "ANOVA",
    "Welch-ANOVA",
    "Kruskal-Wallis (Non-Parametric)",
    "Cochran (Non-Parametric)",
    "Friedman (Non-Parametric)",
]

PLOT_TYPES: list[str] = [
    "Box Plot",
    "Bar Plot",
    "Violin Plot",
    "Swarm Plot",
    "Strip Plot",
    "Boxen Plot",
    "Point Plot",
]

ERRORBAR_OPTIONS: dict[str, str | None] = {
    "Standard Deviation ('sd')": "sd",
    "Standard Error ('se')": "se",
    "Percentile Interval ('pi')": "pi",
    "Confidence Interval ('ci')": "ci",
    "None (No Error Bars)": None,
}

LINESTYLE_OPTIONS: dict[str, str | None] = {
    "Solid ('-')": "-",
    "Dashed ('--')": "--",
    "Dash-dot ('-.')": "-.",
    "Dotted (':')": ":",
    "None / Points Only (None)": None,
}

VALID_LINESTYLES: frozenset[str] = frozenset({"-", "--", "-.", ":", "none"})

MARKER_LABELS: dict[str, str] = {
    "o": "Circle ('o')",
    "s": "Square ('s')",
    "^": "Triangle ('^')",
    "D": "Diamond ('D')",
    "x": "Cross ('x')",
}

PALETTE_OPTIONS: list[str] = [
    "Default",
    "Greens",
    "Blues",
    "autumn",
    "gist_earth",
    "coolwarm",
    "flare",
    "icefire",
    "mako",
    "Paired",
    "Pastel1",
    "Pastel2",
    "rainbow",
    "Spectral",
    "twilight",
    "vlag",
]

FONT_FAMILIES: list[str] = [
    "DejaVu Sans",
    "DejaVu Serif",
    "DejaVu Sans Mono",
    "sans-serif",
    "serif",
    "monospace",
]

LEGEND_LOCATIONS: list[str] = [
    "None",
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
]

DEFAULT_MATRIX_CMAP: list[str] = ["1", "#fbd7d4", "#005a32", "#238b45", "#a1d99b"]
PINGOUIN_FLOWCHART_URL = "https://pingouin-stats.org/build/html/guidelines.html"
SEABORN_PALETTE_URL = "https://www.practicalpythonfordatascience.com/ap_seaborn_palette"


# ---------------------------------------------------------------------------
# Pure-Python helpers (testable without Streamlit runtime)
# ---------------------------------------------------------------------------


def get_test(test_name: str | None) -> str | None:
    """Map a UI post-hoc test label to the corresponding py50 test name."""
    if test_name is None:
        return None
    return POST_HOC_TO_PY50.get(test_name)


def guess_default_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Select sensible, distinct default (group_col, dv_col) names for a DataFrame."""
    cols = list(df.columns)
    if len(cols) < 2:
        raise ValueError("DataFrame must contain at least 2 columns.")

    if "Group" in cols and "Dependent Variable" in cols:
        return "Group", "Dependent Variable"

    non_numeric = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]

    group_col = non_numeric[0] if non_numeric else cols[0]

    preferred_numeric = [
        c for c in numeric if c != group_col and str(c).strip().lower() not in {"subject", "id", "index"}
    ]
    fallback_numeric = [c for c in numeric if c != group_col]
    other_cols = [c for c in cols if c != group_col]

    if preferred_numeric:
        dv_col = preferred_numeric[0]
    elif fallback_numeric:
        dv_col = fallback_numeric[0]
    else:
        dv_col = other_cols[0]

    return group_col, dv_col


def prepare_selected_data(
    data: pd.DataFrame,
    group_col: str,
    dv_col: str,
    subgroup_col: str | None = None,
) -> tuple[pd.DataFrame, int]:
    """Extract, copy, coerce, and drop NaN rows for the active selected columns.

    Returns ``(cleaned_df, dropped_row_count)``.
    """
    if group_col == dv_col:
        raise ValueError("Group and Dependent Variable must be distinct columns.")
    if subgroup_col is not None and subgroup_col in (group_col, dv_col):
        raise ValueError("Subgroup must be distinct from Group and Dependent Variable.")

    active_cols = [group_col, dv_col]
    if subgroup_col is not None:
        active_cols.append(subgroup_col)

    missing_cols = [c for c in active_cols if c not in data.columns]
    if missing_cols:
        raise ValueError(f"Selected column(s) not found in dataset: {missing_cols}")

    selected = data[active_cols].copy()

    # Treat empty / whitespace-only strings in categorical columns as missing
    for cat_col in [group_col] + ([subgroup_col] if subgroup_col is not None else []):
        if not pd.api.types.is_numeric_dtype(selected[cat_col]):
            stripped = selected[cat_col].astype("string").str.strip()
            selected[cat_col] = stripped.replace("", pd.NA)

    # Coerce dependent variable to numeric
    selected[dv_col] = pd.to_numeric(selected[dv_col], errors="coerce")

    n_before = len(selected)
    selected = selected.dropna(subset=active_cols).reset_index(drop=True)
    dropped = n_before - len(selected)

    # Ensure group/subgroup labels are consistent strings (required by py50 get_mannu)
    selected[group_col] = selected[group_col].astype(str)
    if subgroup_col is not None:
        selected[subgroup_col] = selected[subgroup_col].astype(str)

    return selected, dropped


def extract_post_hoc_pairs(post_hoc_table: pd.DataFrame | None) -> list[tuple[Any, Any]]:
    """Return comparison pairs from a post-hoc result table (supports single & subgroup tuples)."""
    if post_hoc_table is None or post_hoc_table.empty:
        return []
    if "A" not in post_hoc_table.columns or "B" not in post_hoc_table.columns:
        return []
    return list(zip(post_hoc_table["A"], post_hoc_table["B"]))


def format_pair_label(pair: tuple[Any, Any]) -> str:
    """Format a comparison pair cleanly for multiselect display."""

    def _fmt(item: Any) -> str:
        if isinstance(item, tuple):
            return " / ".join(str(part) for part in item)
        return str(item)

    return f"{_fmt(pair[0])} vs {_fmt(pair[1])}"


def parse_group_order(raw: str, available_groups: list[str]) -> tuple[list[str] | None, str | None]:
    """Validate comma-separated group order against the dataset's unique groups."""
    cleaned = raw.strip()
    if not cleaned:
        return None, None

    requested = [token.strip() for token in cleaned.split(",") if token.strip()]
    expected_set = set(available_groups)

    if len(requested) != len(set(requested)):
        return None, "Group Order contains duplicate group names. Ignoring custom order."

    missing = [g for g in available_groups if g not in requested]
    unknown = [g for g in requested if g not in expected_set]

    if missing or unknown:
        parts: list[str] = []
        if unknown:
            parts.append(f"unknown group(s): {', '.join(unknown)}")
        if missing:
            parts.append(f"missing group(s): {', '.join(missing)}")
        return (
            None,
            f"Invalid Group Order ({'; '.join(parts)}). Expected exactly: {', '.join(available_groups)}.",
        )

    return requested, None


def parse_subgroup_linestyles(raw: str, n_subgroups: int) -> tuple[list[str] | None, str | None]:
    """Validate optional comma-separated per-subgroup linestyles (e.g., ``-, --``)."""
    cleaned = raw.strip()
    if not cleaned:
        return None, None

    tokens = [token.strip() for token in cleaned.split(",")]
    if len(tokens) != n_subgroups:
        return (
            None,
            f"Per-subgroup linestyles must specify exactly {n_subgroups} style(s) "
            f"(got {len(tokens)}). Falling back to the single linestyle selector.",
        )

    normalized: list[str] = []
    invalid: list[str] = []
    for tok in tokens:
        lower = tok.lower()
        if lower in ("none", ""):
            normalized.append("none")
        elif tok in VALID_LINESTYLES:
            normalized.append(tok)
        else:
            invalid.append(tok)

    if invalid:
        return (
            None,
            f"Unsupported linestyle(s): {', '.join(invalid)}. "
            "Valid values are `-`, `--`, `-.`, `:`, or `none`. Falling back to single linestyle.",
        )

    return normalized, None


def resolve_palette(
    selected_palette: str,
    use_custom: bool,
    custom_raw: str,
) -> tuple[str | list[str] | None, str | None]:
    """Resolve and validate seaborn palette or custom color list input."""
    if not use_custom:
        return (None if selected_palette == "Default" else selected_palette), None

    cleaned = custom_raw.strip()
    if not cleaned or cleaned.lower() == "default":
        return "tab10", None

    if "," in cleaned:
        colors = [c.strip() for c in cleaned.split(",") if c.strip()]
        if not colors:
            return "tab10", "Custom color list is empty. Using default palette."
        invalid = [c for c in colors if not mcolors.is_color_like(c)]
        if invalid:
            return "tab10", f"Unrecognized color(s): {', '.join(invalid)}. Falling back to 'tab10'."
        return colors, None

    # Single token: could be a single Matplotlib color or a Seaborn palette name
    if mcolors.is_color_like(cleaned):
        return cleaned, None
    try:
        sns.color_palette(cleaned)
        return cleaned, None
    except ValueError:
        return "tab10", f"Unrecognized palette or color '{cleaned}'. Falling back to 'tab10'."


def resolve_matrix_cmap(raw: str) -> tuple[list[str], str | None]:
    """Validate custom 5-color comma-separated list for p-value matrix heatmaps."""
    cleaned = raw.strip()
    if not cleaned:
        return list(DEFAULT_MATRIX_CMAP), None

    if "," not in cleaned:
        return list(DEFAULT_MATRIX_CMAP), "Provide 5 colors separated by commas (using default colors)."

    colors = [c.strip() for c in cleaned.split(",") if c.strip()]
    if len(colors) != 5:
        return (
            list(DEFAULT_MATRIX_CMAP),
            f"Matrix colormap requires exactly 5 colors (got {len(colors)}). Using default colors.",
        )

    invalid = [c for c in colors if not mcolors.is_color_like(c)]
    if invalid:
        return (
            list(DEFAULT_MATRIX_CMAP),
            f"Invalid matrix color(s): {', '.join(invalid)}. Using default colors.",
        )

    return colors, None


def _extract_single_color(palette: str | list[str] | dict[Any, Any] | None) -> Any:
    """Match py50.Plots.pointplot single-color extraction when subgroup_col is None."""
    if palette is None:
        return None
    if isinstance(palette, str):
        return palette if mcolors.is_color_like(palette) else sns.color_palette(palette)[0]
    if isinstance(palette, dict):
        return next(iter(palette.values()), None)
    return next(iter(palette), None)


def _normalize_point_linestyles(linestyles: str | list[str] | bool | None) -> str | list[str]:
    """Normalize linestyles for seaborn.pointplot when drawing without py50 annotations."""
    if linestyles is None or linestyles is False:
        return "none"
    if linestyles is True:
        return "-"
    if isinstance(linestyles, (list, tuple)):
        return [
            "none" if ls is None or ls is False else ("-" if ls is True else ls)
            for ls in linestyles
        ]
    return linestyles


def _apply_deduped_legend(
    ax: plt.Axes,
    *,
    title: str | None = None,
    loc: str = "best",
    bbox_to_anchor: tuple[float, float] | list[float] | None = None,
) -> None:
    """Configure an Axes legend using OO API with deduplicated labels."""
    handles, labels = ax.get_legend_handles_labels()
    unique_handles: list[Any] = []
    unique_labels: list[str] = []
    for handle, label in zip(handles, labels):
        if label and label not in unique_labels:
            unique_labels.append(label)
            unique_handles.append(handle)
    if unique_handles:
        ax.legend(
            unique_handles,
            unique_labels,
            title=title,
            loc=loc,
            bbox_to_anchor=bbox_to_anchor,
        )


def build_stat_figure(
    data: pd.DataFrame,
    *,
    fig_type: str,
    group_col: str,
    dv_col: str,
    test_type: str | None = None,
    subgroup_col: str | None = None,
    orientation: str = "v",
    palette: str | list[str] | None = None,
    group_order: list[str] | None = None,
    pairs: list[tuple[Any, Any]] | None = None,
    pvalue_label: list[str] | None = None,
    hide_ns: bool = False,
    no_annotation: bool = False,
    whisker: float = 1.5,
    errorbar: str | None = "sd",
    capsize: float = 0.1,
    loc: str = "inside",
    point_size: float = 5.0,
    linestyles: str | list[str] | None = "-",
    dodge: float | bool | None = None,
    markers: str | None = None,
    title: str | None = None,
    title_fontsize: int = 16,
    x_label: str | None = None,
    y_label: str | None = None,
    axis_fontsize: int = 14,
    font_family: str = "DejaVu Sans",
    figsize: tuple[float, float] = (8.0, 5.0),
    legend_loc: str | None = None,
    legend_bbox: tuple[float, float] | list[float] | None = None,
) -> tuple[plt.Figure, list[str]]:
    """Build a categorical statistics figure (all 7 plot types) without double-plotting.

    Caller is responsible for closing the returned ``Figure`` in a ``finally:`` block.
    If an exception occurs during construction, the figure is closed before re-raising.
    """
    if fig_type not in PLOT_TYPES:
        raise ValueError(f"Unsupported plot type {fig_type!r}. Choose from {PLOT_TYPES}.")

    orient = orientation.lower()
    if orient not in ("v", "h"):
        raise ValueError("Orientation must be 'v' or 'h'.")

    if not no_annotation:
        if test_type == "kruskal" or test_type not in VALID_PLOT_TESTS:
            raise ValueError(
                f"Statistical plotting is not supported for test {test_type!r}. "
                f"Supported post-hoc tests: {sorted(VALID_PLOT_TESTS)}."
            )
        if subgroup_col is not None and test_type not in SUBGROUP_ANNOTATED_TESTS:
            label = PY50_TO_POST_HOC.get(test_type, test_type)
            raise ValueError(
                f"Statistical annotations with a Subgroup column are only supported for "
                f"Pairwise Mann-Whitney U and Wilcoxon tests (not {label})."
            )

    # Match py50.Plots color handling when a single color string is passed for non-point plots
    resolved_palette = palette
    if (
        isinstance(palette, str)
        and mcolors.is_color_like(palette)
        and fig_type != "Point Plot"
    ):
        n_colors = (
            data[subgroup_col].nunique() if subgroup_col is not None else data[group_col].nunique()
        )
        resolved_palette = [palette] * max(1, int(n_colors))

    eff_capsize = capsize if errorbar is not None else 0

    with plt.rc_context({"font.family": font_family}):
        fig, ax = plt.subplots(figsize=figsize)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")

                x_input, y_input = (group_col, dv_col) if orient == "v" else (dv_col, group_col)

                if no_annotation:
                    if fig_type == "Point Plot":
                        if subgroup_col is not None:
                            point_hue: str | None = subgroup_col
                            point_palette = palette
                            point_color = None
                            if dodge is None:
                                n_hue = int(data[subgroup_col].dropna().nunique())
                                point_dodge: float | bool = (
                                    0.8 * (n_hue - 1) / n_hue if n_hue > 1 else False
                                )
                            else:
                                point_dodge = dodge
                        else:
                            point_hue = None
                            point_palette = None
                            point_color = _extract_single_color(palette)
                            point_dodge = False if dodge is None else dodge

                        point_extra: dict[str, Any] = {"markers": markers} if markers else {}
                        sns.pointplot(
                            data=data,
                            x=x_input,
                            y=y_input,
                            order=group_order,
                            hue=point_hue,
                            palette=point_palette,
                            color=point_color,
                            orient=orient,
                            errorbar=errorbar,
                            capsize=eff_capsize,
                            linestyles=_normalize_point_linestyles(linestyles),
                            dodge=point_dodge,
                            ax=ax,
                            **point_extra,
                        )
                    else:
                        if subgroup_col is not None:
                            hue_kwargs: dict[str, Any] = {
                                "hue": subgroup_col,
                                "palette": resolved_palette,
                            }
                        else:
                            hue_kwargs = {
                                "hue": group_col,
                                "dodge": False,
                                "legend": False,
                                "palette": resolved_palette,
                            }
                            if group_order is not None:
                                hue_kwargs["hue_order"] = group_order

                        if fig_type == "Box Plot":
                            sns.boxplot(
                                data=data,
                                x=x_input,
                                y=y_input,
                                orient=orient,
                                order=group_order,
                                whis=whisker,
                                ax=ax,
                                **hue_kwargs,
                            )
                        elif fig_type == "Bar Plot":
                            sns.barplot(
                                data=data,
                                x=x_input,
                                y=y_input,
                                orient=orient,
                                order=group_order,
                                errorbar=errorbar,
                                capsize=eff_capsize,
                                ax=ax,
                                **hue_kwargs,
                            )
                        elif fig_type == "Violin Plot":
                            sns.violinplot(
                                data=data,
                                x=x_input,
                                y=y_input,
                                orient=orient,
                                order=group_order,
                                ax=ax,
                                **hue_kwargs,
                            )
                        elif fig_type == "Swarm Plot":
                            sns.swarmplot(
                                data=data,
                                x=x_input,
                                y=y_input,
                                orient=orient,
                                order=group_order,
                                size=point_size,
                                ax=ax,
                                **hue_kwargs,
                            )
                        elif fig_type == "Strip Plot":
                            sns.stripplot(
                                data=data,
                                x=x_input,
                                y=y_input,
                                orient=orient,
                                order=group_order,
                                size=point_size,
                                ax=ax,
                                **hue_kwargs,
                            )
                        elif fig_type == "Boxen Plot":
                            sns.boxenplot(
                                data=data,
                                x=x_input,
                                y=y_input,
                                orient=orient,
                                order=group_order,
                                ax=ax,
                                **hue_kwargs,
                            )
                else:
                    plots = Plots(data)
                    common_kwargs: dict[str, Any] = {
                        "test": test_type,
                        "group_col": group_col,
                        "value_col": dv_col,
                        "subgroup_col": subgroup_col,
                        "palette": palette if fig_type == "Point Plot" else resolved_palette,
                        "orient": orient,
                        "group_order": group_order,
                        "pairs": pairs,
                        "pvalue_label": pvalue_label,
                        "hide_ns": hide_ns,
                        "title": title,
                        "titlesize": title_fontsize,
                    }

                    # CRITICAL py50==1.3.0 rule: pass ax=ax ONLY to pointplot;
                    # the other 6 Plots methods crash Annotator if ax=ax is passed,
                    # so omit ax= and let Seaborn draw onto the active ax from plt.subplots().
                    if fig_type == "Point Plot":
                        point_extra = {"markers": markers} if markers else {}
                        annotator = plots.pointplot(
                            ax=ax,
                            loc=loc,
                            errorbar=errorbar,
                            capsize=eff_capsize,
                            linestyles=linestyles,
                            dodge=dodge,
                            **common_kwargs,
                            **point_extra,
                        )
                    elif fig_type == "Box Plot":
                        annotator = plots.boxplot(whis=whisker, **common_kwargs)
                    elif fig_type == "Bar Plot":
                        annotator = plots.barplot(
                            errorbar=errorbar,
                            capsize=eff_capsize,
                            **common_kwargs,
                        )
                    elif fig_type == "Violin Plot":
                        annotator = plots.violinplot(loc=loc, **common_kwargs)
                    elif fig_type == "Swarm Plot":
                        annotator = plots.swarmplot(size=point_size, **common_kwargs)
                    elif fig_type == "Strip Plot":
                        annotator = plots.stripplot(size=point_size, **common_kwargs)
                    elif fig_type == "Boxen Plot":
                        annotator = plots.boxenplot(**common_kwargs)

                    ax = annotator.ax
                    fig = ax.figure

                # Apply OO title, axis labels, legend, and tight layout
                if title is not None:
                    ax.set_title(title, fontsize=title_fontsize)
                if x_label is not None:
                    ax.set_xlabel(x_label, fontsize=axis_fontsize)
                if y_label is not None:
                    ax.set_ylabel(y_label, fontsize=axis_fontsize)

                if legend_loc and legend_loc != "None":
                    _apply_deduped_legend(
                        ax,
                        title=subgroup_col,
                        loc=legend_loc,
                        bbox_to_anchor=legend_bbox,
                    )

                fig.tight_layout()

            user_warnings = filter_user_warnings(caught)
            return fig, user_warnings
        except Exception:
            plt.close(fig)
            raise


def render_stat_figure(
    data: pd.DataFrame,
    *,
    dpi: int = 300,
    **kwargs: Any,
) -> tuple[bytes, list[str]]:
    """Build a statistics plot, export PNG bytes, and guarantee figure cleanup."""
    fig, user_warnings = build_stat_figure(data, **kwargs)
    try:
        png_bytes = fig_to_png_bytes(fig, dpi=dpi)
        return png_bytes, user_warnings
    finally:
        plt.close(fig)


def build_p_matrix_figure(
    matrix_pvalues: pd.DataFrame,
    *,
    cmap: list[str] | None = None,
    title: str | None = None,
    titlesize: int = 14,
    linewidths: float = 0.01,
    linecolor: str = "#808080",
    square: bool = False,
    cbar_ax_bbox: list[float] | None = None,
    font_family: str = "DejaVu Sans",
    figsize: tuple[float, float] = (7.0, 6.0),
) -> tuple[plt.Figure, list[str]]:
    """Build a p-value significance matrix heatmap on an explicit Matplotlib Figure."""
    with plt.rc_context({"font.family": font_family}):
        fig, ax = plt.subplots(figsize=figsize)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                Plots(matrix_pvalues).p_matrix(
                    ax=ax,
                    cmap=cmap or list(DEFAULT_MATRIX_CMAP),
                    title=title,
                    titlesize=titlesize,
                    linewidths=linewidths,
                    linecolor=linecolor,
                    square=square,
                    cbar_ax_bbox=cbar_ax_bbox,
                )
                if title is not None:
                    ax.set_title(title, fontsize=titlesize)
            user_warnings = filter_user_warnings(caught)
            return fig, user_warnings
        except Exception:
            plt.close(fig)
            raise


def build_normality_figure(
    data: pd.DataFrame,
    *,
    dv_col: str,
    hist_title: str = "Histogram",
    qq_title: str = "QQ Plot",
    figsize: tuple[float, float] = (9.0, 4.0),
) -> tuple[plt.Figure, list[str]]:
    """Build side-by-side histogram and QQ normality diagnostic plots."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            plots = Plots(data)
            plots.distribution(val_col=dv_col, type="histplot", ax=ax1)
            plots.distribution(val_col=dv_col, type="qqplot", ax=ax2)
            ax1.set_title(hist_title)
            ax2.set_title(qq_title)
            fig.tight_layout()
        user_warnings = filter_user_warnings(caught)
        return fig, user_warnings
    except Exception:
        plt.close(fig)
        raise


# ---------------------------------------------------------------------------
# Cached statistical computations
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def compute_normality(data: pd.DataFrame, dv_col: str, group_col: str) -> pd.DataFrame:
    """Run Shapiro-Wilk normality tests per group with index preserved as a column."""
    result = Stats(data).get_normality(value_col=dv_col, group_col=group_col)
    return result.reset_index()


@st.cache_data(show_spinner=False)
def compute_omnibus(
    data: pd.DataFrame,
    dv_col: str,
    group_col: str,
    subgroup_col: str | None,
    test_name: str,
) -> pd.DataFrame:
    """Compute an omnibus statistical test."""
    stats = Stats(data)

    if test_name == "ANOVA":
        if subgroup_col is None:
            return stats.get_anova(value_col=dv_col, group_col=group_col)
        return stats.get_anova(value_col=dv_col, group_col=[group_col, subgroup_col])

    if test_name == "Welch-ANOVA":
        return stats.get_welch_anova(value_col=dv_col, group_col=group_col)

    if test_name == "Kruskal-Wallis (Non-Parametric)":
        return stats.get_kruskal(value_col=dv_col, group_col=group_col)

    if test_name == "Cochran (Non-Parametric)":
        if subgroup_col is None:
            raise ValueError("Cochran test requires a Subgroup column.")
        return stats.get_cochran(value_col=dv_col, group_col=group_col, subgroup_col=subgroup_col)

    if test_name == "Friedman (Non-Parametric)":
        if subgroup_col is None:
            raise ValueError("Friedman test requires a Subgroup column.")
        return stats.get_friedman(value_col=dv_col, group_col=group_col, subgroup_col=subgroup_col)

    raise ValueError(f"Unknown omnibus test: {test_name!r}")


@st.cache_data(show_spinner=False)
def compute_post_hoc(
    data: pd.DataFrame,
    dv_col: str,
    group_col: str,
    subgroup_col: str | None,
    test_name: str,
) -> pd.DataFrame:
    """Compute a pairwise post-hoc statistical test."""
    stats = Stats(data)

    if test_name == "Tukey":
        if subgroup_col is not None:
            raise ValueError("Tukey does not support a Subgroup column.")
        return stats.get_tukey(value_col=dv_col, group_col=group_col)

    if test_name == "Games-Howell":
        if subgroup_col is not None:
            raise ValueError("Games-Howell does not support a Subgroup column.")
        return stats.get_gameshowell(value_col=dv_col, group_col=group_col)

    if test_name == "Pairwise T-Tests":
        if subgroup_col is None:
            return stats.get_pairwise_tests(value_col=dv_col, group_col=group_col, parametric=True)
        return stats.get_pairwise_tests(
            value_col=dv_col, group_col=group_col, subject_col=subgroup_col, parametric=True
        )

    if test_name == "Wilcoxon":
        if subgroup_col is None:
            return stats.get_wilcoxon(value_col=dv_col, group_col=group_col)
        return stats.get_wilcoxon(value_col=dv_col, group_col=group_col, subgroup_col=subgroup_col)

    if test_name == "Pairwise Mann-Whitney U":
        if subgroup_col is None:
            return stats.get_mannu(value_col=dv_col, group_col=group_col)
        return stats.get_mannu(value_col=dv_col, group_col=group_col, subgroup_col=subgroup_col)

    if test_name == "Pairwise T-Tests (Non-Parametric)":
        if subgroup_col is None:
            return stats.get_pairwise_tests(value_col=dv_col, group_col=group_col, parametric=False)
        return stats.get_pairwise_tests(
            value_col=dv_col, group_col=group_col, subject_col=subgroup_col, parametric=False
        )

    raise ValueError(f"Unknown post-hoc test: {test_name!r}")


@st.cache_data(show_spinner=False)
def compute_p_matrix(post_hoc_table: pd.DataFrame, test_type: str) -> pd.DataFrame:
    """Convert a computed post-hoc table into a symmetric p-value matrix."""
    return Stats.get_p_matrix(data=post_hoc_table, test=test_type)


# ---------------------------------------------------------------------------
# Column preview & Streamlit fragments
# ---------------------------------------------------------------------------


def column_selection(
    data: pd.DataFrame,
    dv_col: str | None,
    group_col: str | None,
    subgroup_col: str | None,
    paste: bool = False,  # kept for backwards compatibility; numeric coercion runs unconditionally
) -> pd.DataFrame | None:
    """Prepare and preview the selected columns for statistical analysis."""
    del paste
    if group_col is None or dv_col is None:
        st.info("Select both a **Group** column and a **Dependent Variable** column to continue.")
        return None

    try:
        selected_data, dropped = prepare_selected_data(
            data=data,
            group_col=group_col,
            dv_col=dv_col,
            subgroup_col=subgroup_col,
        )
    except ValueError as exc:
        st.warning(str(exc))
        return None

    st.markdown("**Current Data Selection**")
    if dropped > 0:
        st.caption(
            f"Dropped {dropped} row(s) with missing or non-numeric values in the selected columns."
        )

    if selected_data.empty:
        st.warning(
            f"No valid rows remain after coercing `{dv_col}` to numeric values and removing missing entries."
        )
        return None

    st.dataframe(selected_data, width="stretch")

    if selected_data[group_col].nunique() < 2:
        st.warning(
            f"Group column `{group_col}` has fewer than 2 distinct values; statistical comparisons require at least 2 groups."
        )
        return None

    return selected_data


@st.fragment
def _render_normality_plot_fragment(selected_data: pd.DataFrame, dv_col: str) -> None:
    """Isolated fragment for normality diagnostic plots (histogram + QQ plot)."""
    show_plot = st.toggle("Generate Normality Plot", key="stats_normality_plot_toggle")
    if not show_plot:
        return

    tcol1, tcol2 = st.columns(2)
    with tcol1:
        hist_input = st.text_input(
            "Histogram Title",
            value="",
            placeholder="Histogram",
            key="stats_normality_hist_title",
        )
    with tcol2:
        qq_input = st.text_input(
            "QQ Plot Title",
            value="",
            placeholder="QQ Plot",
            key="stats_normality_qq_title",
        )

    hist_title = hist_input.strip() or "Histogram"
    qq_title = qq_input.strip() or "QQ Plot"

    try:
        fig, user_warnings = build_normality_figure(
            selected_data,
            dv_col=dv_col,
            hist_title=hist_title,
            qq_title=qq_title,
        )
    except Exception as exc:
        st.error(f"Could not generate normality plots: {exc}")
        return

    try:
        for msg in user_warnings:
            st.info(msg)
        _, norm_col, _ = st.columns([0.6, 2.4, 0.6])
        with norm_col:
            st.pyplot(fig, width="stretch")
            png_bytes = fig_to_png_bytes(fig, dpi=300)
            download_png_button(
                png_bytes,
                file_name="py50_normality.png",
                label="Download Normality Plot",
                key="stats_normality_png_download",
            )
    finally:
        plt.close(fig)


@st.fragment
def _render_stat_plot_fragment(
    selected_data: pd.DataFrame,
    *,
    dv_col: str,
    group_col: str,
    subgroup_col: str | None,
    posthoc_test: str,
    test_type: str,
    fig_type: str,
    post_hoc_table: pd.DataFrame,
) -> None:
    """Isolated fragment for categorical plot customization and rendering."""
    controls_col, plot_col = st.columns([1.15, 2.15], gap="large")

    available_groups = selected_data[group_col].unique().tolist()
    all_pairs = extract_post_hoc_pairs(post_hoc_table)
    has_plot_specific_opts = fig_type in (
        "Point Plot",
        "Bar Plot",
        "Box Plot",
        "Violin Plot",
        "Swarm Plot",
        "Strip Plot",
    )

    with controls_col:
        st.markdown("#### Plot Options")

        # 1. Layout & Figure Size
        with st.expander("Layout & Figure Size", expanded=False):
            orient_label = st.radio(
                "Orientation",
                options=["Vertical", "Horizontal"],
                index=0,
                horizontal=True,
                key="stats_plot_orientation",
            )
            orientation = "v" if orient_label == "Vertical" else "h"

            fig_width = st.slider(
                "Figure Width (in)",
                min_value=2.0,
                max_value=20.0,
                value=8.0,
                step=0.5,
                key="stats_plot_width",
            )
            fig_height = st.slider(
                "Figure Height (in)",
                min_value=2.0,
                max_value=20.0,
                value=5.0,
                step=0.5,
                key="stats_plot_height",
            )
            dpi = st.selectbox(
                "Download DPI",
                options=[150, 300, 600],
                index=1,
                key="stats_plot_dpi",
            )

        # 2. Annotations & Pair Selection (kept early so Point Plot loc interacts cleanly)
        with st.expander("Annotations & Pairs", expanded=False):
            no_annotation = st.checkbox(
                "Hide Annotations",
                value=False,
                key="stats_hide_annotations",
            )

            hide_ns = False
            pairs_select: list[tuple[Any, Any]] | None = None
            pvalue_label: list[str] | None = None

            if not no_annotation:
                hide_ns = st.checkbox(
                    "Hide Non-Significant Pairs (n.s.)",
                    value=False,
                    key="stats_hide_ns",
                )

            group_order_input = st.text_input(
                "Group Order (comma-separated)",
                value="",
                placeholder=", ".join(available_groups),
                key="stats_group_order",
            )
            group_order, order_warn = parse_group_order(group_order_input, available_groups)
            if order_warn:
                st.warning(order_warn)

            if not no_annotation:
                if "stats_pairs_select" in st.session_state:
                    valid_pair_set = set(all_pairs)
                    st.session_state["stats_pairs_select"] = [
                        p for p in st.session_state["stats_pairs_select"] if p in valid_pair_set
                    ]
                chosen_pairs = st.multiselect(
                    "Group Pairs to Annotate",
                    options=all_pairs,
                    format_func=format_pair_label,
                    placeholder="All pairs (default)",
                    key="stats_pairs_select",
                )
                pairs_select = chosen_pairs if chosen_pairs else None

                pvalue_raw = st.text_input(
                    "Custom P-Value Labels (comma-separated)",
                    value="",
                    placeholder="e.g., p ≤ 0.01, p ≤ 0.05",
                    key="stats_custom_pvalue",
                )
                cleaned_pval = pvalue_raw.strip()
                if cleaned_pval and cleaned_pval != "P-value":
                    parsed_labels = [v.strip() for v in cleaned_pval.split(",") if v.strip()]
                    expected_count = len(pairs_select) if pairs_select is not None else len(all_pairs)
                    if not hide_ns and len(parsed_labels) != expected_count:
                        st.warning(
                            f"Custom P-Value Labels count ({len(parsed_labels)}) must match the "
                            f"number of annotated pairs ({expected_count}). Ignoring custom labels."
                        )
                    else:
                        pvalue_label = parsed_labels

        # 3. Plot-Specific Options
        whisker = 1.5
        errorbar: str | None = "sd"
        capsize = 0.1
        loc = "inside"
        point_size = 5.0
        linestyles: str | list[str] | None = "-"
        dodge: float | bool | None = None
        markers: str | None = None

        if has_plot_specific_opts:
            with st.expander(f"{fig_type} Options", expanded=(fig_type == "Point Plot")):
                if fig_type == "Point Plot":
                    eb_label = st.selectbox(
                        "Error Bar",
                        options=list(ERRORBAR_OPTIONS.keys()),
                        index=0,
                        key="stats_point_errorbar",
                    )
                    errorbar = ERRORBAR_OPTIONS[eb_label]

                    capsize = st.slider(
                        "Cap Size",
                        min_value=0.0,
                        max_value=1.0,
                        value=0.1,
                        step=0.05,
                        disabled=(errorbar is None),
                        key="stats_point_capsize",
                    )

                    ls_label = st.selectbox(
                        "Line Style",
                        options=list(LINESTYLE_OPTIONS.keys()),
                        index=0,
                        key="stats_point_linestyle",
                    )
                    linestyles = LINESTYLE_OPTIONS[ls_label]

                    if subgroup_col is not None:
                        n_subgroups = int(selected_data[subgroup_col].nunique())
                        subgroup_ls_raw = st.text_input(
                            "Per-Subgroup Linestyles (optional)",
                            value="",
                            placeholder=", ".join(["-", "--", "-.", ":"][:n_subgroups]),
                            help=(
                                f"Comma-separated list of {n_subgroups} style(s) "
                                "(`-`, `--`, `-.`, `:`, or `none`) matching subgroup levels."
                            ),
                            key="stats_point_subgroup_linestyles",
                        )
                        parsed_ls, ls_warn = parse_subgroup_linestyles(subgroup_ls_raw, n_subgroups)
                        if ls_warn:
                            st.warning(ls_warn)
                        elif parsed_ls is not None:
                            linestyles = parsed_ls

                    if errorbar is None and not no_annotation:
                        loc = "outside"
                        st.selectbox(
                            "Annotation Location",
                            options=["inside", "outside"],
                            index=1,
                            disabled=True,
                            key="stats_point_loc_forced",
                        )
                        st.info(
                            "Annotation location is set to **outside** when error bars are disabled "
                            "so significance brackets align cleanly."
                        )
                    else:
                        loc = st.selectbox(
                            "Annotation Location",
                            options=["inside", "outside"],
                            index=0,
                            key="stats_point_loc",
                        )
                        if loc == "outside":
                            st.caption("Tip: You can hide the plot title if outside brackets overlap it.")

                    if subgroup_col is not None:
                        dodge_mode = st.selectbox(
                            "Subgroup Dodge",
                            options=["Auto (None)", "Off (False)", "Custom"],
                            index=0,
                            help="Auto computes dodge spacing to align points with significance brackets.",
                            key="stats_point_dodge_mode",
                        )
                        if dodge_mode == "Auto (None)":
                            dodge = None
                        elif dodge_mode == "Off (False)":
                            dodge = False
                        else:
                            dodge = st.slider(
                                "Custom Dodge Amount",
                                min_value=0.0,
                                max_value=0.8,
                                value=0.4,
                                step=0.05,
                                key="stats_point_dodge_value",
                            )

                    markers = st.selectbox(
                        "Marker Shape",
                        options=list(MARKER_LABELS.keys()),
                        format_func=lambda m: MARKER_LABELS[m],
                        index=0,
                        key="stats_point_markers",
                    )

                elif fig_type == "Box Plot":
                    whisker = st.slider(
                        "Whisker Length",
                        min_value=0.0,
                        max_value=5.0,
                        value=1.5,
                        step=0.5,
                        key="stats_box_whisker",
                    )

                elif fig_type == "Bar Plot":
                    bar_eb_label = st.selectbox(
                        "Error Bar",
                        options=list(ERRORBAR_OPTIONS.keys()),
                        index=0,
                        key="stats_bar_errorbar",
                    )
                    errorbar = ERRORBAR_OPTIONS[bar_eb_label]
                    capsize = st.slider(
                        "Cap Size",
                        min_value=0.0,
                        max_value=1.0,
                        value=0.1,
                        step=0.05,
                        disabled=(errorbar is None),
                        key="stats_bar_capsize",
                    )

                elif fig_type == "Violin Plot":
                    loc = st.selectbox(
                        "Annotation Location",
                        options=["inside", "outside"],
                        index=0,
                        key="stats_violin_loc",
                    )
                    if loc == "outside":
                        st.caption("Tip: You can hide the plot title if outside brackets overlap it.")

                elif fig_type in ("Swarm Plot", "Strip Plot"):
                    point_size = st.slider(
                        "Point Size",
                        min_value=1.0,
                        max_value=10.0,
                        value=5.0,
                        step=0.5,
                        key="stats_point_size",
                    )

        # 4. Labels & Typography
        default_title = f"Post-Hoc {posthoc_test} Results"
        default_xlabel = group_col if orientation == "v" else dv_col
        default_ylabel = dv_col if orientation == "v" else group_col

        with st.expander("Labels & Typography", expanded=False):
            font_family = st.selectbox(
                "Font Family",
                options=FONT_FAMILIES,
                index=0,
                key="stats_font_family",
            )
            show_title = st.checkbox("Show Plot Title", value=True, key="stats_show_title")
            title_input = st.text_input(
                "Plot Title",
                value="",
                placeholder=default_title,
                disabled=(not show_title),
                key="stats_plot_title",
            )
            xlabel_input = st.text_input(
                "X-Axis Label",
                value="",
                placeholder=default_xlabel,
                key="stats_plot_xlabel",
            )
            ylabel_input = st.text_input(
                "Y-Axis Label",
                value="",
                placeholder=default_ylabel,
                key="stats_plot_ylabel",
            )
            title_fontsize = st.select_slider(
                "Title Font Size",
                options=list(range(10, 31)),
                value=16,
                key="stats_title_fontsize",
            )
            axis_fontsize = st.select_slider(
                "Axis Font Size",
                options=list(range(10, 31)),
                value=14,
                key="stats_axis_fontsize",
            )

        title = (title_input.strip() or default_title) if show_title else ""
        x_label = xlabel_input.strip() or default_xlabel
        y_label = ylabel_input.strip() or default_ylabel

        # 5. Color Options
        with st.expander("Colors", expanded=False):
            if fig_type == "Point Plot" and subgroup_col is None:
                st.caption(
                    "Point Plot draws a single continuous line across groups using the first color "
                    "extracted from the selected palette (or a single custom color)."
                )

            selected_palette = st.selectbox(
                "Color Palette",
                options=PALETTE_OPTIONS,
                index=0,
                key="stats_color_palette",
            )
            use_custom_color = st.checkbox(
                "Use Custom Color / Palette",
                value=False,
                key="stats_custom_color_checkbox",
            )
            custom_color_raw = ""
            if use_custom_color:
                custom_color_raw = st.text_input(
                    "Palette name, single color, or comma-separated colors",
                    value="",
                    placeholder="e.g., green, blue, red  or  viridis",
                    key="stats_custom_color_input",
                )
                st.caption(f"Browse Seaborn palettes [here]({SEABORN_PALETTE_URL}).")

            palette, color_warn = resolve_palette(
                selected_palette=selected_palette,
                use_custom=use_custom_color,
                custom_raw=custom_color_raw,
            )
            if color_warn:
                st.warning(color_warn)

        # 6. Legend Options (only applicable when a Subgroup column defines hue levels)
        legend_loc: str | None = None
        legend_bbox: tuple[float, float] | None = None
        if subgroup_col is not None:
            with st.expander("Legend", expanded=False):
                chosen_loc = st.selectbox(
                    "Legend Position",
                    options=LEGEND_LOCATIONS,
                    index=0,
                    key="stats_subgroup_legend_loc",
                )
                if chosen_loc != "None":
                    legend_loc = chosen_loc
                    leg_x = st.slider(
                        "Legend Anchor X",
                        min_value=0.0,
                        max_value=2.0,
                        value=1.02,
                        step=0.05,
                        key="stats_subgroup_legend_x",
                    )
                    leg_y = st.slider(
                        "Legend Anchor Y",
                        min_value=0.0,
                        max_value=1.5,
                        value=0.5,
                        step=0.05,
                        key="stats_subgroup_legend_y",
                    )
                    legend_bbox = (float(leg_x), float(leg_y))

    # Render figure in the main plot column
    with plot_col:
        if (
            not no_annotation
            and subgroup_col is not None
            and test_type not in SUBGROUP_ANNOTATED_TESTS
        ):
            st.warning(
                f"Statistical annotations with a **Subgroup** column are supported only for "
                f"**Pairwise Mann-Whitney U** and **Wilcoxon** tests (not **{posthoc_test}**). "
                f"Enable **Hide Annotations** to inspect the unannotated figure, or use the "
                f"**Plot Matrix** heatmap below."
            )
            return

        with st.spinner(f"Rendering {fig_type}..."):
            try:
                fig, user_warnings = build_stat_figure(
                    selected_data,
                    fig_type=fig_type,
                    group_col=group_col,
                    dv_col=dv_col,
                    test_type=test_type,
                    subgroup_col=subgroup_col,
                    orientation=orientation,
                    palette=palette,
                    group_order=group_order,
                    pairs=pairs_select,
                    pvalue_label=pvalue_label,
                    hide_ns=hide_ns,
                    no_annotation=no_annotation,
                    whisker=whisker,
                    errorbar=errorbar,
                    capsize=capsize,
                    loc=loc,
                    point_size=point_size,
                    linestyles=linestyles,
                    dodge=dodge,
                    markers=markers,
                    title=title,
                    title_fontsize=title_fontsize,
                    x_label=x_label,
                    y_label=y_label,
                    axis_fontsize=axis_fontsize,
                    font_family=font_family,
                    figsize=(fig_width, fig_height),
                    legend_loc=legend_loc,
                    legend_bbox=legend_bbox,
                )
            except Exception as exc:
                st.error(f"Could not generate {fig_type}: {exc}")
                return

        try:
            for msg in user_warnings:
                st.info(msg)
            st.pyplot(fig, width="stretch")
            png_bytes = fig_to_png_bytes(fig, dpi=dpi)
            plot_slug = fig_type.lower().replace(" ", "_")
            download_png_button(
                png_bytes,
                file_name=f"py50_{plot_slug}.png",
                label="Download Figure (PNG)",
                key="stats_download_stat_plot",
            )
        finally:
            plt.close(fig)


@st.fragment
def _render_matrix_plot_fragment(
    post_hoc_table: pd.DataFrame,
    *,
    posthoc_test: str,
    test_type: str,
) -> None:
    """Isolated fragment for P-Value Matrix heatmap customization and rendering."""
    show_matrix = st.toggle("Plot P-Value Matrix", value=False, key="stats_matrix_toggle")
    if not show_matrix:
        return

    try:
        matrix_pvalues = compute_p_matrix(post_hoc_table, test_type)
    except Exception as exc:
        st.error(f"Could not compute p-value matrix for {posthoc_test}: {exc}")
        return

    if matrix_pvalues.empty:
        st.warning("P-value matrix is empty for the current post-hoc results.")
        return

    controls_col, plot_col = st.columns([1.15, 2.15], gap="large")
    default_title = f"Matrix of P-Values for {posthoc_test}"

    with controls_col:
        st.markdown("#### Matrix Plot Options")
        with st.expander("Appearance & Size", expanded=True):
            mat_title_raw = st.text_input(
                "Matrix Title",
                value="",
                placeholder=default_title,
                key="stats_matrix_title",
            )
            mat_titlesize = st.select_slider(
                "Title Font Size",
                options=list(range(10, 31)),
                value=14,
                key="stats_matrix_titlesize",
            )
            mat_width = st.slider(
                "Figure Width (in)",
                min_value=2.0,
                max_value=20.0,
                value=7.0,
                step=0.5,
                key="stats_matrix_width",
            )
            mat_height = st.slider(
                "Figure Height (in)",
                min_value=2.0,
                max_value=20.0,
                value=6.0,
                step=0.5,
                key="stats_matrix_height",
            )
            cmap_raw = st.text_input(
                "Custom 5-Color Map (comma-separated)",
                value="",
                placeholder=", ".join(DEFAULT_MATRIX_CMAP),
                help="5 colors for: diagonal (1), NS, p < 0.001, p < 0.01, p < 0.05.",
                key="stats_matrix_cmap",
            )
            cmap, cmap_warn = resolve_matrix_cmap(cmap_raw)
            if cmap_warn:
                st.warning(cmap_warn)

            square = st.checkbox("Square Cells", value=False, key="stats_matrix_square")
            linewidths = st.slider(
                "Grid Line Width",
                min_value=0.0,
                max_value=2.0,
                value=0.01,
                step=0.01,
                key="stats_matrix_linewidths",
            )
            linecolor = st.color_picker(
                "Grid Line Color",
                value="#808080",
                key="stats_matrix_linecolor",
            )

        with st.expander("Color Bar Position", expanded=False):
            cb_left = st.slider(
                "Left",
                min_value=0.0,
                max_value=2.0,
                value=0.95,
                step=0.05,
                key="stats_matrix_cb_left",
            )
            cb_bottom = st.slider(
                "Bottom",
                min_value=0.0,
                max_value=1.0,
                value=0.35,
                step=0.05,
                key="stats_matrix_cb_bottom",
            )
            cb_width = st.slider(
                "Width",
                min_value=0.01,
                max_value=0.5,
                value=0.05,
                step=0.01,
                key="stats_matrix_cb_width",
            )
            cb_height = st.slider(
                "Height",
                min_value=0.05,
                max_value=1.0,
                value=0.30,
                step=0.05,
                key="stats_matrix_cb_height",
            )

    mat_title = mat_title_raw.strip() or default_title

    with plot_col:
        with st.spinner("Rendering p-value matrix..."):
            try:
                fig, user_warnings = build_p_matrix_figure(
                    matrix_pvalues,
                    cmap=cmap,
                    title=mat_title,
                    titlesize=mat_titlesize,
                    linewidths=linewidths,
                    linecolor=linecolor,
                    square=square,
                    cbar_ax_bbox=[cb_left, cb_bottom, cb_width, cb_height],
                    figsize=(mat_width, mat_height),
                )
            except Exception as exc:
                st.error(f"Could not render p-value matrix: {exc}")
                return

        try:
            for msg in user_warnings:
                st.info(msg)
            st.pyplot(fig, width="stretch")
            png_bytes = fig_to_png_bytes(fig, dpi=300)
            download_png_button(
                png_bytes,
                file_name="py50_matrix_plot.png",
                label="Download Matrix Plot (PNG)",
                key="stats_download_matrix_plot",
            )
        finally:
            plt.close(fig)


# ---------------------------------------------------------------------------
# Main Statistics Calculator orchestrator
# ---------------------------------------------------------------------------


class Stats_Logic:
    """Orchestrates column selection, normality, omnibus, post-hoc tests, and plotting."""

    def stats_program(self, data: pd.DataFrame | None = None, paste: bool = False) -> None:
        """Render the complete Statistics Calculator workflow for a tabular DataFrame."""
        if data is None or data.empty:
            st.info("Provide a dataset above to begin statistical analysis.")
            return

        if len(data.columns) < 2:
            st.warning(
                "Dataset must contain at least 2 columns (a **Group** column and a numeric "
                "**Dependent Variable** column)."
            )
            return

        cols = list(data.columns)
        default_group, default_dv = guess_default_columns(data)

        col1, col2, col3 = st.columns(3)
        with col1:
            group_col = st.selectbox(
                "Group",
                options=cols,
                index=cols.index(default_group),
                key="stats_group_col",
            )

        dv_options = [c for c in cols if c != group_col]
        dv_index = dv_options.index(default_dv) if default_dv in dv_options else 0
        with col2:
            dv_col = st.selectbox(
                "Dependent Variable",
                options=dv_options,
                index=dv_index,
                key="stats_dv_col",
            )

        subgroup_options: list[str | None] = [
            None,
            *[c for c in cols if c not in (group_col, dv_col)],
        ]
        with col3:
            subgroup_col = st.selectbox(
                "Subgroup (Optional)",
                options=subgroup_options,
                index=0,
                format_func=lambda x: "None" if x is None else str(x),
                key="stats_subgroup_col",
            )

        selected_data = column_selection(
            data=data,
            dv_col=dv_col,
            group_col=group_col,
            subgroup_col=subgroup_col,
            paste=paste,
        )
        if selected_data is None:
            return

        # 1. Normality section
        self.run_normality(dv_col=dv_col, group_col=group_col, selected_data=selected_data)

        # 2. Omnibus tests section (state strictly isolated from post-hoc tests)
        omnibus_enabled = st.toggle("Omnibus Tests", key="stats_omnibus_toggle")
        if omnibus_enabled:
            ocol1, ocol2 = st.columns(2)
            with ocol1:
                omnibus_test = st.radio(
                    "Available Omnibus Tests",
                    options=OMNIBUS_TESTS,
                    index=None,
                    key="stats_omnibus_radio",
                )
                if omnibus_test is None:
                    st.info("Select an omnibus test above to view results.")
                st.caption(
                    f"Not sure which test to choose? See the [Pingouin Flowchart]({PINGOUIN_FLOWCHART_URL})."
                )
            with ocol2:
                if omnibus_test is not None:
                    st.markdown("**Significance Legend**")
                    st.dataframe(Stats.explain_significance(), width="stretch", hide_index=True)

            if omnibus_test is not None:
                st.markdown("**Omnibus Test Results**")
                self.omnibus_results(
                    dv_col=dv_col,
                    group_col=group_col,
                    subgroup_col=subgroup_col,
                    selected_data=selected_data,
                    test=omnibus_test,
                )

        # 3. Post-Hoc tests section (state strictly isolated from omnibus tests)
        posthoc_enabled = st.toggle("Post-Hoc Tests", key="stats_posthoc_toggle")
        posthoc_test: str | None = None
        post_hoc_table: pd.DataFrame | None = None

        if posthoc_enabled:
            pcol1, pcol2 = st.columns(2)
            with pcol1:
                posthoc_test = st.radio(
                    "Available Post-Hoc Tests",
                    options=POST_HOC_TESTS,
                    captions=POST_HOC_CAPTIONS,
                    index=None,
                    key="stats_posthoc_radio",
                )
                if posthoc_test is None:
                    st.info("Select a post-hoc test above to view pairwise comparisons.")
                st.caption(
                    f"Not sure which test to choose? See the [Pingouin Flowchart]({PINGOUIN_FLOWCHART_URL})."
                )
            with pcol2:
                if posthoc_test is not None:
                    st.markdown("**Significance Legend**")
                    st.dataframe(Stats.explain_significance(), width="stretch", hide_index=True)

            if posthoc_test is not None:
                st.markdown("**Post-Hoc Test Results**")
                post_hoc_table = self.post_hoc_results(
                    dv_col=dv_col,
                    group_col=group_col,
                    subgroup_col=subgroup_col,
                    selected_data=selected_data,
                    test=posthoc_test,
                )

        # 4. Plot generation section
        plot_enabled = st.toggle("Generate Plot", key="stats_plot_toggle")
        if plot_enabled:
            if not posthoc_enabled or posthoc_test is None:
                st.warning("Enable **Post-Hoc Tests** and select a post-hoc test before generating a plot.")
                return
            if post_hoc_table is None or post_hoc_table.empty:
                st.warning("A valid post-hoc result table is required before generating a plot.")
                return

            saved_plot = st.session_state.get("stats_last_plot_type", PLOT_TYPES[0])
            default_plot_idx = PLOT_TYPES.index(saved_plot) if saved_plot in PLOT_TYPES else 0
            fig_type = st.radio(
                "Available Plots",
                options=PLOT_TYPES,
                index=default_plot_idx,
                horizontal=True,
                key="stats_plot_type_radio",
            )
            st.session_state["stats_last_plot_type"] = fig_type
            test_type = get_test(posthoc_test)
            if test_type is None:
                st.error(f"Unsupported post-hoc test for plotting: {posthoc_test}")
                return

            self.plot(
                dv_col=dv_col,
                group_col=group_col,
                subgroup_col=subgroup_col,
                selected_data=selected_data,
                test=posthoc_test,
                fig_type=fig_type,
                post_hoc_table=post_hoc_table,
            )

    def plot(
        self,
        dv_col: str,
        group_col: str,
        subgroup_col: str | None,
        selected_data: pd.DataFrame,
        test: str,
        fig_type: str,
        post_hoc_table: pd.DataFrame,
    ) -> None:
        """Render the isolated categorical plot and p-value matrix plot fragments."""
        test_type = get_test(test)
        if test_type is None or test_type not in VALID_PLOT_TESTS:
            st.error("Please select a valid post-hoc test before generating a plot.")
            return

        _render_stat_plot_fragment(
            selected_data,
            dv_col=dv_col,
            group_col=group_col,
            subgroup_col=subgroup_col,
            posthoc_test=test,
            test_type=test_type,
            fig_type=fig_type,
            post_hoc_table=post_hoc_table,
        )

        st.divider()
        _render_matrix_plot_fragment(
            post_hoc_table,
            posthoc_test=test,
            test_type=test_type,
        )

    def post_hoc_results(
        self,
        dv_col: str,
        group_col: str,
        subgroup_col: str | None,
        selected_data: pd.DataFrame,
        test: str,
    ) -> pd.DataFrame | None:
        """Compute, display, and offer CSV download for a post-hoc statistical test."""
        if test in ("Tukey", "Games-Howell") and subgroup_col is not None:
            st.error(
                f"{test} cannot run with a **Subgroup** column. "
                "Set Subgroup to **None**, or choose **Pairwise Mann-Whitney U** or **Wilcoxon**."
            )
            return None

        with st.spinner(f"Running {test}..."):
            try:
                stat_df = compute_post_hoc(
                    data=selected_data,
                    dv_col=dv_col,
                    group_col=group_col,
                    subgroup_col=subgroup_col,
                    test_name=test,
                )
            except ValueError as exc:
                if test == "Wilcoxon":
                    st.error(
                        f"Wilcoxon test requires equal sample sizes across compared groups: {exc}"
                    )
                else:
                    st.error(f"Could not run {test}: {exc}")
                return None
            except Exception as exc:
                st.error(f"Could not run {test}: {exc}")
                return None

        if stat_df is None or stat_df.empty:
            st.warning(f"{test} returned no results for the current selection.")
            return None

        st.dataframe(stat_df, width="stretch")
        st.caption(
            "Note: Very small p-values may appear as 0 in the table preview. "
            "Download the CSV file to inspect full precision."
        )
        safe_slug = test.lower().replace(" ", "_").replace("(", "").replace(")", "")
        download_csv_button(
            stat_df,
            file_name=f"py50_{safe_slug}.csv",
            key=f"stats_posthoc_csv_{safe_slug}",
        )
        return stat_df

    def omnibus_results(
        self,
        dv_col: str,
        group_col: str,
        subgroup_col: str | None,
        selected_data: pd.DataFrame,
        test: str,
    ) -> pd.DataFrame | None:
        """Compute, display, and offer CSV download for an omnibus statistical test."""
        if not pd.api.types.is_numeric_dtype(selected_data[dv_col]):
            st.error(f"Dependent Variable `{dv_col}` must be numeric.")
            return None

        if test == "ANOVA":
            if subgroup_col is not None:
                st.info(f"Running Two-Way ANOVA with `{group_col}` and `{subgroup_col}`.")
            else:
                st.caption("Running One-Way ANOVA. Select a Subgroup column above for Two-Way ANOVA.")
        elif test == "Welch-ANOVA" and subgroup_col is not None:
            st.info("Subgroup Column not needed for Welch-ANOVA; calculating with Group column only.")
        elif test == "Kruskal-Wallis (Non-Parametric)" and subgroup_col is not None:
            st.info("Subgroup Column not needed for Kruskal-Wallis; calculating with Group column only.")
        elif test in ("Cochran (Non-Parametric)", "Friedman (Non-Parametric)") and subgroup_col is None:
            st.warning(f"{test} requires a **Subgroup** column.")
            return None

        with st.spinner(f"Running {test}..."):
            try:
                stat_df = compute_omnibus(
                    data=selected_data,
                    dv_col=dv_col,
                    group_col=group_col,
                    subgroup_col=subgroup_col,
                    test_name=test,
                )
            except Exception as exc:
                st.error(f"Could not run {test}: {exc}")
                return None

        if stat_df is None or stat_df.empty:
            st.warning(f"{test} returned no results for the current selection.")
            return None

        st.dataframe(stat_df, width="stretch")
        safe_slug = test.lower().replace(" ", "_").replace("(", "").replace(")", "")
        download_csv_button(
            stat_df,
            file_name=f"py50_{safe_slug}.csv",
            key=f"stats_omnibus_csv_{safe_slug}",
        )
        return stat_df

    def run_normality(
        self,
        dv_col: str,
        group_col: str,
        selected_data: pd.DataFrame,
    ) -> None:
        """Render the normality testing table and optional diagnostic plots."""
        st.subheader("Available Statistical Tests")
        normality_enabled = st.toggle("Test for Normality", key="stats_normality_toggle")
        if not normality_enabled:
            return

        col1, col2 = st.columns(2)
        with col1:
            with st.spinner("Running Shapiro-Wilk normality test..."):
                try:
                    normality_df = compute_normality(
                        data=selected_data,
                        dv_col=dv_col,
                        group_col=group_col,
                    )
                except Exception as exc:
                    st.error(f"Could not compute normality test: {exc}")
                    return

            st.caption("A check mark (`True`) in `normal` indicates data does not significantly deviate from normality.")
            display_df = normality_df.copy()
            for num_col in display_df.select_dtypes(include="number").columns:
                display_df[num_col] = display_df[num_col].round(4)
            st.dataframe(display_df, width="stretch", hide_index=True)
            download_csv_button(
                normality_df,
                file_name="py50_normality.csv",
                key="stats_normality_csv",
            )

        with col2:
            _render_normality_plot_fragment(selected_data=selected_data, dv_col=dv_col)
