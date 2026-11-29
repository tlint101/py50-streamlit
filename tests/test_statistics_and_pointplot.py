"""Comprehensive tests for statistics computations, all 7 plot types, and Plots.pointplot()."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from page.functions.common import APP_DIR, STATS_DATASET_DIR, load_sample_dataset
from page.functions.stat_func import (
    DEFAULT_MATRIX_CMAP,
    PLOT_TYPES,
    POST_HOC_TESTS,
    build_normality_figure,
    build_p_matrix_figure,
    build_stat_figure,
    compute_normality,
    compute_omnibus,
    compute_p_matrix,
    compute_post_hoc,
    extract_post_hoc_pairs,
    format_pair_label,
    get_test,
    guess_default_columns,
    parse_group_order,
    parse_subgroup_linestyles,
    prepare_selected_data,
    render_stat_figure,
    resolve_matrix_cmap,
    resolve_palette,
)

STATISTICS_PAGE = str(APP_DIR / "page" / "Statistics.py")


def _load_stats(name: str) -> pd.DataFrame:
    return load_sample_dataset(str(STATS_DATASET_DIR / name)).copy()


def _balanced_tips_subset(n_per_cell: int = 8) -> pd.DataFrame:
    """Create a deterministic balanced (day, sex) subset of tips.csv for subgroup Wilcoxon."""
    tips = _load_stats("tips.csv")
    return (
        tips.groupby(["day", "sex"], sort=True, group_keys=False)
        .head(n_per_cell)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Pure helper & validation tests
# ---------------------------------------------------------------------------


def test_stat_helper_parsers_and_validators() -> None:
    assert get_test("Tukey") == "tukey"
    assert get_test("Pairwise Mann-Whitney U") == "mannu"
    assert get_test("Unknown") is None
    assert get_test(None) is None

    anova = _load_stats("anova.csv")
    assert guess_default_columns(anova) == ("Hair color", "Pain threshold")

    # Penguins NaN cleaning
    penguins = _load_stats("penguins.csv")
    clean_no_sub, dropped_no_sub = prepare_selected_data(
        penguins, group_col="species", dv_col="bill_length_mm"
    )
    assert dropped_no_sub == 2
    assert not clean_no_sub.isna().any().any()

    clean_sub, dropped_sub = prepare_selected_data(
        penguins, group_col="species", dv_col="bill_length_mm", subgroup_col="sex"
    )
    assert dropped_sub == 11
    assert not clean_sub.isna().any().any()

    with pytest.raises(ValueError, match="distinct"):
        prepare_selected_data(anova, group_col="Hair color", dv_col="Hair color")
    with pytest.raises(ValueError, match="distinct"):
        prepare_selected_data(
            penguins, group_col="species", dv_col="bill_length_mm", subgroup_col="species"
        )

    # Group order parsing
    groups = ["A", "B", "C"]
    assert parse_group_order("", groups) == (None, None)
    assert parse_group_order("C, A, B", groups) == (["C", "A", "B"], None)
    assert parse_group_order("A, A, B", groups)[0] is None
    assert parse_group_order("A, B, Z", groups)[0] is None

    # Subgroup linestyles parsing
    assert parse_subgroup_linestyles("", 2) == (None, None)
    assert parse_subgroup_linestyles("-, --", 2) == (["-", "--"], None)
    assert parse_subgroup_linestyles(":, none", 2) == ([":", "none"], None)
    assert parse_subgroup_linestyles("-", 2)[0] is None
    assert parse_subgroup_linestyles("-, invalid", 2)[0] is None

    # Palette & matrix colormap validators
    assert resolve_palette("Default", False, "") == (None, None)
    assert resolve_palette("Greens", False, "") == ("Greens", None)
    assert resolve_palette("Default", True, "red, blue") == (["red", "blue"], None)
    assert resolve_palette("Default", True, "not_a_real_palette_xyz")[0] == "tab10"
    assert resolve_palette("Default", True, "not_a_real_palette_xyz")[1] is not None

    assert resolve_matrix_cmap("") == (list(DEFAULT_MATRIX_CMAP), None)
    assert resolve_matrix_cmap("white, red")[1] is not None
    assert resolve_matrix_cmap("white, red, green, blue, black") == (
        ["white", "red", "green", "blue", "black"],
        None,
    )

    # Pair formatting for single & subgroup tuple pairs
    assert format_pair_label(("setosa", "virginica")) == "setosa vs virginica"
    assert (
        format_pair_label((("Sun", "Female"), ("Sun", "Male")))
        == "Sun / Female vs Sun / Male"
    )


# ---------------------------------------------------------------------------
# Normality, Omnibus, Post-Hoc, and P-Matrix tests (pingouin 0.7.0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "group_col", "dv_col"),
    [
        ("anova.csv", "Hair color", "Pain threshold"),
        ("iris.csv", "species", "sepal_length"),
        ("penguins.csv", "species", "bill_length_mm"),
        ("tips.csv", "day", "total_bill"),
    ],
)
def test_normality_table_and_figure(
    filename: str, group_col: str, dv_col: str
) -> None:
    df = _load_stats(filename)
    clean, _ = prepare_selected_data(df, group_col=group_col, dv_col=dv_col)
    norm_df = compute_normality(clean, dv_col=dv_col, group_col=group_col)

    assert not norm_df.empty
    for col in (group_col, "W", "pval", "normal"):
        assert col in norm_df.columns
    assert len(norm_df) == clean[group_col].nunique()

    fig, warns = build_normality_figure(clean, dv_col=dv_col)
    try:
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 2
        assert isinstance(warns, list)
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0


@pytest.mark.parametrize(
    ("filename", "group_col", "dv_col", "subgroup_col"),
    [
        ("anova.csv", "Hair color", "Pain threshold", None),
        ("iris.csv", "species", "sepal_length", None),
        ("penguins.csv", "species", "bill_length_mm", None),
        ("penguins.csv", "species", "bill_length_mm", "sex"),
        ("tips.csv", "day", "total_bill", None),
        ("tips.csv", "day", "total_bill", "sex"),
    ],
)
def test_omnibus_anova_welch_kruskal(
    filename: str, group_col: str, dv_col: str, subgroup_col: str | None
) -> None:
    df = _load_stats(filename)
    clean, _ = prepare_selected_data(
        df, group_col=group_col, dv_col=dv_col, subgroup_col=subgroup_col
    )

    anova_res = compute_omnibus(clean, dv_col, group_col, subgroup_col, "ANOVA")
    assert not anova_res.empty
    assert {"Source", "F", "p_unc", "significance"}.issubset(anova_res.columns)

    welch_res = compute_omnibus(clean, dv_col, group_col, subgroup_col, "Welch-ANOVA")
    assert not welch_res.empty
    assert {"Source", "F", "p_unc", "significance"}.issubset(welch_res.columns)

    kruskal_res = compute_omnibus(
        clean, dv_col, group_col, subgroup_col, "Kruskal-Wallis (Non-Parametric)"
    )
    assert not kruskal_res.empty
    assert {"Source", "H", "p_unc", "significance"}.issubset(kruskal_res.columns)


def test_omnibus_cochran_and_friedman() -> None:
    cochran_df = pd.DataFrame(
        {
            "subject": [1, 2, 3, 4, 5, 6] * 3,
            "cond": ["A"] * 6 + ["B"] * 6 + ["C"] * 6,
            "val": [0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0],
        }
    )
    with pytest.raises(ValueError, match="Subgroup"):
        compute_omnibus(cochran_df, "val", "cond", None, "Cochran (Non-Parametric)")
    cochran_res = compute_omnibus(
        cochran_df, "val", "cond", "subject", "Cochran (Non-Parametric)"
    )
    assert {"Source", "Q", "p_unc", "significance"}.issubset(cochran_res.columns)

    friedman_df = pd.DataFrame(
        {
            "subject": [1, 2, 3, 4, 5] * 3,
            "cond": ["A"] * 5 + ["B"] * 5 + ["C"] * 5,
            "val": [1.0, 2.0, 3.0, 4.0, 5.0, 2.0, 3.5, 4.0, 5.5, 6.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        }
    )
    with pytest.raises(ValueError, match="Subgroup"):
        compute_omnibus(friedman_df, "val", "cond", None, "Friedman (Non-Parametric)")
    friedman_res = compute_omnibus(
        friedman_df, "val", "cond", "subject", "Friedman (Non-Parametric)"
    )
    assert {"Source", "W", "Q", "p_unc", "significance"}.issubset(friedman_res.columns)


@pytest.mark.parametrize(
    ("test_name", "expected_cols"),
    [
        ("Tukey", {"A", "B", "mean_A", "mean_B", "p_tukey", "significance"}),
        ("Games-Howell", {"A", "B", "mean_A", "mean_B", "pval", "significance"}),
        ("Pairwise T-Tests", {"A", "B", "T", "p_unc", "significance"}),
        ("Wilcoxon", {"A", "B", "W-val", "p-val", "significance"}),
        ("Pairwise Mann-Whitney U", {"A", "B", "U-val", "p-val", "significance"}),
        ("Pairwise T-Tests (Non-Parametric)", {"A", "B", "U_val", "p_unc", "significance"}),
    ],
)
def test_post_hoc_all_tests_single_group_iris(
    test_name: str, expected_cols: set[str]
) -> None:
    """All 6 post-hoc tests (including single-group Wilcoxon) match pingouin 0.7.0 schema."""
    iris = _load_stats("iris.csv")
    res = compute_post_hoc(iris, "sepal_length", "species", None, test_name)
    assert len(res) == 3  # 3 species -> C(3, 2) = 3 pairs
    assert expected_cols.issubset(res.columns)

    pairs = extract_post_hoc_pairs(res)
    assert len(pairs) == 3

    py50_test = get_test(test_name)
    assert py50_test is not None
    matrix = compute_p_matrix(res, py50_test)
    assert matrix.shape == (3, 3)

    fig, _ = build_p_matrix_figure(matrix, title=f"Matrix: {test_name}")
    try:
        assert isinstance(fig, plt.Figure)
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0


def test_post_hoc_subgrouped_tips_mannu_and_wilcoxon() -> None:
    tips = _load_stats("tips.csv")
    clean_tips, _ = prepare_selected_data(
        tips, group_col="day", dv_col="total_bill", subgroup_col="sex"
    )

    # Subgrouped Mann-Whitney U on full tips.csv (4 days x 2 sexes = 8 cells -> 28 pairs)
    mannu_df = compute_post_hoc(
        clean_tips, "total_bill", "day", "sex", "Pairwise Mann-Whitney U"
    )
    assert len(mannu_df) == 28
    assert {"A", "B", "U-val", "p-val", "significance"}.issubset(mannu_df.columns)
    assert isinstance(mannu_df["A"].iloc[0], tuple)

    pairs = extract_post_hoc_pairs(mannu_df)
    assert len(pairs) == 28
    assert isinstance(pairs[0][0], tuple)

    matrix = compute_p_matrix(mannu_df, "mannu")
    assert matrix.shape == (8, 8)
    fig, _ = build_p_matrix_figure(matrix, title="Subgrouped Mann-U Matrix")
    try:
        assert isinstance(fig, plt.Figure)
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0

    # Raw tips.csv has unequal subgroup sizes -> Wilcoxon cleanly raises ValueError
    with pytest.raises(ValueError, match="not equal"):
        compute_post_hoc(clean_tips, "total_bill", "day", "sex", "Wilcoxon")

    # Balanced subgrouped subset of tips.csv -> Wilcoxon succeeds with tuple pairs & 8x8 matrix
    balanced = _balanced_tips_subset(8)
    wilcoxon_df = compute_post_hoc(balanced, "total_bill", "day", "sex", "Wilcoxon")
    assert len(wilcoxon_df) == 28
    assert {"A", "B", "W-val", "p-val", "significance"}.issubset(wilcoxon_df.columns)
    assert isinstance(wilcoxon_df["A"].iloc[0], tuple)
    w_matrix = compute_p_matrix(wilcoxon_df, "wilcoxon")
    assert w_matrix.shape == (8, 8)

    # Subgrouped Tukey & Games-Howell are rejected cleanly
    with pytest.raises(ValueError, match="Subgroup"):
        compute_post_hoc(clean_tips, "total_bill", "day", "sex", "Tukey")
    with pytest.raises(ValueError, match="Subgroup"):
        compute_post_hoc(clean_tips, "total_bill", "day", "sex", "Games-Howell")


# ---------------------------------------------------------------------------
# All 7 Plots types (annotated & no_annotation=True) + zero figure leaks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fig_type", PLOT_TYPES)
@pytest.mark.parametrize("no_annotation", [False, True])
def test_all_seven_plot_types_single_group(
    fig_type: str, no_annotation: bool
) -> None:
    anova = _load_stats("anova.csv")
    fig, warns = build_stat_figure(
        anova,
        fig_type=fig_type,
        group_col="Hair color",
        dv_col="Pain threshold",
        test_type="tukey",
        no_annotation=no_annotation,
        title=f"{fig_type} (no_annot={no_annotation})",
    )
    try:
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) >= 1
        assert isinstance(warns, list)
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0


@pytest.mark.parametrize("fig_type", PLOT_TYPES)
@pytest.mark.parametrize("no_annotation", [False, True])
def test_all_seven_plot_types_subgrouped(
    fig_type: str, no_annotation: bool
) -> None:
    tips = _load_stats("tips.csv")
    fig, warns = build_stat_figure(
        tips,
        fig_type=fig_type,
        group_col="day",
        dv_col="total_bill",
        subgroup_col="sex",
        test_type="mannu",
        no_annotation=no_annotation,
        legend_loc="best",
    )
    try:
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) >= 1
        assert isinstance(warns, list)
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0


def test_render_stat_figure_exports_png_and_closes_figure() -> None:
    anova = _load_stats("anova.csv")
    png_bytes, warns = render_stat_figure(
        anova,
        dpi=100,
        fig_type="Point Plot",
        group_col="Hair color",
        dv_col="Pain threshold",
        test_type="tukey",
    )
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 500
    assert isinstance(warns, list)
    assert len(plt.get_fignums()) == 0


# ---------------------------------------------------------------------------
# Exhaustive Plots.pointplot() coverage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "test_type",
    ["tukey", "gameshowell", "pairwise-parametric", "pairwise-nonparametric"],
)
def test_pointplot_single_group_tests(test_type: str) -> None:
    iris = _load_stats("iris.csv")
    fig, _ = build_stat_figure(
        iris,
        fig_type="Point Plot",
        group_col="species",
        dv_col="sepal_length",
        test_type=test_type,
        palette="Blues",
        title=f"Point Plot ({test_type})",
    )
    try:
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) >= 1
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0


@pytest.mark.parametrize("test_type", ["mannu", "wilcoxon"])
@pytest.mark.parametrize("dodge", [None, False, 0.35])
def test_pointplot_subgrouped_dodge_modes(
    test_type: str, dodge: float | bool | None
) -> None:
    data = _load_stats("tips.csv") if test_type == "mannu" else _balanced_tips_subset(8)
    fig, _ = build_stat_figure(
        data,
        fig_type="Point Plot",
        group_col="day",
        dv_col="total_bill",
        subgroup_col="sex",
        test_type=test_type,
        dodge=dodge,
        legend_loc="upper right",
    )
    try:
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) >= 1
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0


@pytest.mark.parametrize("orientation", ["v", "h"])
@pytest.mark.parametrize("use_subgroup", [False, True])
def test_pointplot_orientations(orientation: str, use_subgroup: bool) -> None:
    if use_subgroup:
        data = _load_stats("tips.csv")
        kwargs = dict(
            group_col="day",
            dv_col="total_bill",
            subgroup_col="sex",
            test_type="mannu",
        )
    else:
        data = _load_stats("iris.csv")
        kwargs = dict(
            group_col="species",
            dv_col="sepal_length",
            subgroup_col=None,
            test_type="tukey",
        )

    fig, _ = build_stat_figure(
        data,
        fig_type="Point Plot",
        orientation=orientation,
        **kwargs,
    )
    try:
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) >= 1
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0


@pytest.mark.parametrize("errorbar", ["sd", "se", "pi", "ci", None])
def test_pointplot_errorbars_including_none_with_loc_inside(
    errorbar: str | None,
) -> None:
    """All errorbar modes work; errorbar=None with loc='inside' falls back cleanly without crashing."""
    iris = _load_stats("iris.csv")
    fig, warns = build_stat_figure(
        iris,
        fig_type="Point Plot",
        group_col="species",
        dv_col="sepal_length",
        test_type="tukey",
        errorbar=errorbar,
        loc="inside",
    )
    try:
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) >= 1
        if errorbar is None:
            assert any("outside" in w.lower() for w in warns)
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0


@pytest.mark.parametrize("linestyles", ["-", "--", None, ["-", "--"]])
@pytest.mark.parametrize("markers", ["o", "s", "D"])
def test_pointplot_linestyles_and_markers(
    linestyles: str | list[str] | None, markers: str
) -> None:
    if isinstance(linestyles, list):
        data = _load_stats("tips.csv")
        kwargs = dict(
            group_col="day",
            dv_col="total_bill",
            subgroup_col="sex",
            test_type="mannu",
        )
    else:
        data = _load_stats("iris.csv")
        kwargs = dict(
            group_col="species",
            dv_col="sepal_length",
            subgroup_col=None,
            test_type="tukey",
        )

    for no_annot in (False, True):
        fig, _ = build_stat_figure(
            data,
            fig_type="Point Plot",
            linestyles=linestyles,
            markers=markers,
            no_annotation=no_annot,
            **kwargs,
        )
        try:
            assert isinstance(fig, plt.Figure)
        finally:
            plt.close(fig)
        assert len(plt.get_fignums()) == 0


def test_pointplot_hide_ns_zero_significant_pairs_surfaces_user_warning_only() -> None:
    """hide_ns=True with 0 significant pairs surfaces UserWarning and drops Deprecation/Pandas4Warning."""
    identical_groups = pd.DataFrame(
        {
            "group": ["G1"] * 10 + ["G2"] * 10 + ["G3"] * 10,
            "val": [10.0, 10.2, 9.8, 10.1, 9.9, 10.0, 10.3, 9.7, 10.0, 10.1] * 3,
        }
    )
    fig, warns = build_stat_figure(
        identical_groups,
        fig_type="Point Plot",
        group_col="group",
        dv_col="val",
        test_type="tukey",
        hide_ns=True,
    )
    try:
        assert isinstance(fig, plt.Figure)
        assert any("no significant" in w.lower() for w in warns)
        assert not any("inplace" in w.lower() or "pandas4" in w.lower() for w in warns)
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0


def test_pointplot_custom_pairs_and_pvalue_labels_single_and_subgrouped() -> None:
    iris = _load_stats("iris.csv")
    single_pairs = [("setosa", "versicolor"), ("setosa", "virginica")]
    fig_single, _ = build_stat_figure(
        iris,
        fig_type="Point Plot",
        group_col="species",
        dv_col="sepal_length",
        test_type="tukey",
        pairs=single_pairs,
        pvalue_label=["p < 0.001", "p < 0.0001"],
    )
    try:
        assert isinstance(fig_single, plt.Figure)
    finally:
        plt.close(fig_single)
    assert len(plt.get_fignums()) == 0

    tips = _load_stats("tips.csv")
    subgroup_pairs = [
        (("Sun", "Female"), ("Sun", "Male")),
        (("Sat", "Female"), ("Sat", "Male")),
    ]
    fig_sub, _ = build_stat_figure(
        tips,
        fig_type="Point Plot",
        group_col="day",
        dv_col="total_bill",
        subgroup_col="sex",
        test_type="mannu",
        pairs=subgroup_pairs,
        pvalue_label=["ns", "p = 0.04"],
    )
    try:
        assert isinstance(fig_sub, plt.Figure)
    finally:
        plt.close(fig_sub)
    assert len(plt.get_fignums()) == 0


def test_pointplot_invalid_combinations_guarded_with_zero_leaks() -> None:
    tips = _load_stats("tips.csv")
    iris = _load_stats("iris.csv")

    with pytest.raises(ValueError, match="not supported"):
        build_stat_figure(
            iris,
            fig_type="Point Plot",
            group_col="species",
            dv_col="sepal_length",
            test_type="kruskal",
        )
    assert len(plt.get_fignums()) == 0

    for disallowed in ("tukey", "gameshowell", "pairwise-parametric"):
        with pytest.raises(ValueError, match="Subgroup"):
            build_stat_figure(
                tips,
                fig_type="Point Plot",
                group_col="day",
                dv_col="total_bill",
                subgroup_col="sex",
                test_type=disallowed,
            )
        assert len(plt.get_fignums()) == 0

    with pytest.raises(ValueError, match="Unsupported plot type"):
        build_stat_figure(
            iris,
            fig_type="Radar Plot",
            group_col="species",
            dv_col="sepal_length",
            test_type="tukey",
        )
    assert len(plt.get_fignums()) == 0

    with pytest.raises(ValueError, match="Orientation"):
        build_stat_figure(
            iris,
            fig_type="Point Plot",
            group_col="species",
            dv_col="sepal_length",
            test_type="tukey",
            orientation="diagonal",
        )
    assert len(plt.get_fignums()) == 0


# ---------------------------------------------------------------------------
# AppTest coverage on py50-streamlit/page/Statistics.py
# ---------------------------------------------------------------------------


def test_apptest_statistics_pointplot_single_and_subgrouped() -> None:
    at = AppTest.from_file(STATISTICS_PAGE, default_timeout=25).run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(plt.get_fignums()) == 0

    # Enable Normality + Normality Plot
    at.toggle(key="stats_normality_toggle").set_value(True).run()
    at.toggle(key="stats_normality_plot_toggle").set_value(True).run()
    assert len(at.exception) == 0
    assert len(plt.get_fignums()) == 0

    # Enable Post-Hoc (Tukey) and Generate Point Plot
    at.toggle(key="stats_posthoc_toggle").set_value(True).run()
    at.radio(key="stats_posthoc_radio").set_value("Tukey").run()
    at.toggle(key="stats_plot_toggle").set_value(True).run()
    at.radio(key="stats_plot_type_radio").set_value("Point Plot").run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(plt.get_fignums()) == 0

    # Toggle Point Plot options: errorbar=None (auto-forces loc='outside'), linestyle, orientation, hide_ns
    at.selectbox(key="stats_point_errorbar").set_value("None (No Error Bars)").run()
    assert len(at.exception) == 0
    assert any("outside" in info.value.lower() for info in at.info)
    assert len(plt.get_fignums()) == 0

    at.selectbox(key="stats_point_linestyle").set_value("Dashed ('--')").run()
    at.selectbox(key="stats_point_markers").set_value("D").run()
    at.radio(key="stats_plot_orientation").set_value("Horizontal").run()
    at.checkbox(key="stats_hide_ns").set_value(True).run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(plt.get_fignums()) == 0

    # Toggle Hide Annotations and Matrix Plot
    at.checkbox(key="stats_hide_annotations").set_value(True).run()
    at.toggle(key="stats_matrix_toggle").set_value(True).run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(plt.get_fignums()) == 0

    # Switch to Tips dataset with Subgroup='sex' -> guard Tukey, then succeed with Mann-Whitney U
    at.checkbox(key="stats_hide_annotations").set_value(False).run()
    at.selectbox(key="stats_sample_select").set_value(
        "Tips Dataset — with Subgroups (tips.csv)"
    ).run()
    at.selectbox(key="stats_group_col").set_value("day").run()
    at.selectbox(key="stats_dv_col").set_value("total_bill").run()
    at.selectbox(key="stats_subgroup_col").set_value("sex").run()
    assert len(at.exception) == 0
    assert any("cannot run with a **subgroup**" in e.value.lower() for e in at.error)

    at.radio(key="stats_posthoc_radio").set_value("Pairwise Mann-Whitney U").run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(plt.get_fignums()) == 0

    at.selectbox(key="stats_point_dodge_mode").set_value("Custom").run()
    at.text_input(key="stats_point_subgroup_linestyles").set_value("-, --").run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(plt.get_fignums()) == 0


def test_apptest_statistics_penguins_nans_and_iris_wilcoxon() -> None:
    at = AppTest.from_file(STATISTICS_PAGE, default_timeout=25).run()

    # Penguins dataset drops NaNs cleanly with caption and runs ANOVA
    at.selectbox(key="stats_sample_select").set_value(
        "Penguins Dataset (penguins.csv)"
    ).run()
    at.toggle(key="stats_omnibus_toggle").set_value(True).run()
    at.radio(key="stats_omnibus_radio").set_value("ANOVA").run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert any("dropped" in c.value.lower() for c in at.caption)
    assert len(plt.get_fignums()) == 0

    # Iris dataset supports single-group Wilcoxon (subgroup=None)
    at.selectbox(key="stats_sample_select").set_value("Iris Dataset (iris.csv)").run()
    at.toggle(key="stats_posthoc_toggle").set_value(True).run()
    at.radio(key="stats_posthoc_radio").set_value("Wilcoxon").run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(plt.get_fignums()) == 0
