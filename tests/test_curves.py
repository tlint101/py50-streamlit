"""Unit and AppTest coverage for Plot Curves helpers, rendering, and state handoff."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from py50 import CBMARKERS, CBPALETTE
from streamlit.testing.v1 import AppTest

from page.functions.common import APP_DIR, IC50_DATASET_DIR, load_sample_dataset
from page.functions.curve_func import (
    Plot_Logic,
    build_curve_figure,
    get_default_xscale_ticks,
    infer_default_ic50_columns,
    infer_default_replicate_columns,
    parse_csv_tokens,
    parse_xscale_ticks,
    prepare_curve_dataframe,
)

CALCULATOR_PAGE = str(APP_DIR / "page" / "Calculator.py")
PLOT_CURVES_PAGE = str(APP_DIR / "page" / "Plot_Curves.py")

SINGLE_CSVS = [
    "single_example.csv",
    "single_example_negative.csv",
    "absolute_example.csv",
]
MULTI_CSVS = [
    "multiple_example.csv",
    "multiple_example_negative.csv",
]


@pytest.mark.parametrize(
    ("raw_input", "unit", "expected_ticks", "expect_warning"),
    [
        ("", "µM", (-2.5, 2.5), False),
        (None, "nM", None, False),
        ("   ", "pM", (3.0, 8.0), False),
        ("-2.5, 2.5", "µM", (-2.5, 2.5), False),
        (" 0 , 5 ", "nM", (0.0, 5.0), False),
        ("2.5, 7.5", "pM", (2.5, 7.5), False),
        ("invalid, range", "µM", (-2.5, 2.5), True),
        ("1.0, abc", "nM", None, True),
        ("5, 1", "µM", (-2.5, 2.5), True),
        ("2.0, 2.0", "pM", (3.0, 8.0), True),
        ("1.0, ", "µM", (-2.5, 2.5), True),
        (", 2.5", "µM", (-2.5, 2.5), True),
        ("1, 2, 3", "nM", None, True),
        ("nan, 5", "µM", (-2.5, 2.5), True),
        ("-inf, inf", "pM", (3.0, 8.0), True),
    ],
)
def test_parse_xscale_ticks(
    raw_input: str | None,
    unit: str,
    expected_ticks: tuple[float, float] | None,
    expect_warning: bool,
) -> None:
    ticks, warn = parse_xscale_ticks(raw_input, unit)
    assert ticks == expected_ticks
    if expect_warning:
        assert warn is not None and len(warn) > 0
    else:
        assert warn is None


def test_curve_helper_utilities() -> None:
    assert parse_csv_tokens("", CBPALETTE) == CBPALETTE
    assert parse_csv_tokens("  ", CBMARKERS) == CBMARKERS
    assert parse_csv_tokens("red, #00ff00 , blue", CBPALETTE) == [
        "red",
        "#00ff00",
        "blue",
    ]

    opts, warn = Plot_Logic.label_plot_options(
        title="  Dose Curve  ",
        titlesize=18,
        xlabel="Conc",
        ylabel="% Resp",
        ymin=None,
        ymax=None,
    )
    assert warn is None
    assert opts["title"] == "Dose Curve"
    assert opts["titlesize"] == 18
    assert opts["ymin"] is None
    assert opts["ymax"] is None

    opts_bad, warn_bad = Plot_Logic.label_plot_options(ymin=100, ymax=50)
    assert warn_bad is not None
    assert opts_bad["ymin"] is None
    assert opts_bad["ymax"] is None

    cols = ["Compound Name", "Compound Conc", "% Inhibition 1", "% Inhibition Avg"]
    assert infer_default_ic50_columns(cols) == (0, 1, 3)
    assert infer_default_ic50_columns(
        cols,
        saved_cols={
            "name": "Compound Name",
            "conc": "Compound Conc",
            "resp": "% Inhibition 1",
        },
    ) == (0, 1, 2)

    dirty = pd.DataFrame(
        {
            "Name": ["C1", "", "C2", "C3"],
            "Conc": ["10", "50", "bad", np.inf],
            "Resp": ["20", "30", "40", "50"],
        }
    )
    clean, dropped = prepare_curve_dataframe(dirty, "Name", "Conc", "Resp")
    assert dropped == 3
    assert len(clean) == 1
    assert clean.loc[0, "Name"] == "C1"


@pytest.mark.parametrize("filename", SINGLE_CSVS)
@pytest.mark.parametrize("conc_unit", ["µM", "nM", "pM"])
@pytest.mark.parametrize("xscale", ["log", "linear"])
def test_build_curve_figure_single_compound(
    filename: str, conc_unit: str, xscale: str
) -> None:
    df = load_sample_dataset(str(IC50_DATASET_DIR / filename))
    compound = str(df["Compound Name"].iloc[0])
    fig, warns = build_curve_figure(
        df,
        fig_type="Single Plot",
        name_col="Compound Name",
        conc_col="Compound Conc",
        resp_col="% Inhibition Avg",
        query=compound,
        title=f"{compound} ({conc_unit}, {xscale})",
        titlesize=18,
        conc_unit=conc_unit,
        xscale=xscale,
        xscale_ticks=get_default_xscale_ticks(conc_unit),
        box=(xscale == "log"),
        legend=True,
        legend_loc="best",
    )
    try:
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) >= 1
        assert isinstance(warns, list)
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0


@pytest.mark.parametrize("filename", MULTI_CSVS)
@pytest.mark.parametrize("conc_unit", ["µM", "nM", "pM"])
def test_build_curve_figure_multi_csv_single_query(
    filename: str, conc_unit: str
) -> None:
    df = load_sample_dataset(str(IC50_DATASET_DIR / filename))
    compounds = df["Compound Name"].drop_duplicates().tolist()
    assert len(compounds) >= 2

    for target in compounds[:2]:
        fig, _ = build_curve_figure(
            df,
            fig_type="Single Plot",
            name_col="Compound Name",
            conc_col="Compound Conc",
            resp_col="% Inhibition Avg",
            query=target,
            title=f"Queried: {target}",
            titlesize=16,
            conc_unit=conc_unit,
            xscale="log",
            xscale_ticks=get_default_xscale_ticks(conc_unit),
        )
        try:
            assert isinstance(fig, plt.Figure)
            assert len(fig.axes) >= 1
        finally:
            plt.close(fig)
        assert len(plt.get_fignums()) == 0

    # Calling Single Plot on multi-compound data without query raises and leaks 0 figures
    with pytest.raises(ValueError):
        build_curve_figure(
            df,
            fig_type="Single Plot",
            name_col="Compound Name",
            conc_col="Compound Conc",
            resp_col="% Inhibition Avg",
            query=None,
            conc_unit=conc_unit,
            xscale_ticks=get_default_xscale_ticks(conc_unit),
        )
    assert len(plt.get_fignums()) == 0


@pytest.mark.parametrize("filename", MULTI_CSVS)
@pytest.mark.parametrize("highlight_target", [False, True])
def test_build_curve_figure_multi_curve_plot(
    filename: str, highlight_target: bool
) -> None:
    df = load_sample_dataset(str(IC50_DATASET_DIR / filename))
    target = str(df["Compound Name"].iloc[0]) if highlight_target else None

    fig, _ = build_curve_figure(
        df,
        fig_type="Multi-Curve Plot",
        name_col="Compound Name",
        conc_col="Compound Conc",
        resp_col="% Inhibition Avg",
        title="Multi-Curve Comparison",
        titlesize=14,
        conc_unit="µM",
        xscale="log",
        xscale_ticks=(-2.5, 2.5),
        line_color=CBPALETTE,
        marker=CBMARKERS,
        legend=True,
        legend_loc="best",
        box_target=target,
    )
    try:
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) >= 1
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0


@pytest.mark.parametrize("filename", MULTI_CSVS)
@pytest.mark.parametrize("column_num", [2, 3])
def test_build_curve_figure_grid_plot(filename: str, column_num: int) -> None:
    df = load_sample_dataset(str(IC50_DATASET_DIR / filename))
    fig, _ = build_curve_figure(
        df,
        fig_type="Grid Plot",
        name_col="Compound Name",
        conc_col="Compound Conc",
        resp_col="% Inhibition Avg",
        title=f"Grid ({column_num} cols)",
        titlesize=20,
        conc_unit="µM",
        xscale="log",
        xscale_ticks=(-2.5, 2.5),
        line_color=CBPALETTE,
        box=True,
        column_num=column_num,
        figsize=(10.0, 6.0),
    )
    try:
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) >= 4
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0


def test_build_curve_figure_grid_plot_odd_compound_subset() -> None:
    """Grid Plot handles an odd number of compounds (3) cleanly with zero leaks."""
    df = load_sample_dataset(str(IC50_DATASET_DIR / "multiple_example.csv"))
    three = df["Compound Name"].drop_duplicates().tolist()[:3]
    subset = df[df["Compound Name"].isin(three)].reset_index(drop=True)

    fig, _ = build_curve_figure(
        subset,
        fig_type="Grid Plot",
        name_col="Compound Name",
        conc_col="Compound Conc",
        resp_col="% Inhibition Avg",
        title="Odd Grid",
        titlesize=18,
        conc_unit="nM",
        xscale="log",
        xscale_ticks=None,
        line_color=CBPALETTE,
        column_num=2,
    )
    try:
        assert isinstance(fig, plt.Figure)
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0


def test_apptest_plot_curves_modes_and_form_validation() -> None:
    at = AppTest.from_file(PLOT_CURVES_PAGE, default_timeout=20).run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(plt.get_fignums()) == 0

    # Switch to Multi-Compound sample and exercise Single, Multi-Curve, and Grid modes
    at.selectbox(key="curves_sample_select").set_value(
        "Multiple Compounds (multiple_example.csv)"
    ).run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(plt.get_fignums()) == 0

    # Invalid xscale_ticks in sidebar form should emit warning, fallback cleanly, and not crash
    at.sidebar.text_input(key="curves_single_xscale_ticks").set_value("5, 1")
    at.sidebar.button[0].click().run()
    assert len(at.exception) == 0
    assert any("min < max" in w.value for w in at.warning)
    assert len(plt.get_fignums()) == 0

    # Switch to Multi-Curve Plot
    at.radio(key="curves_fig_type").set_value("Multi-Curve Plot").run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(plt.get_fignums()) == 0

    # Switch to Grid Plot
    at.radio(key="curves_fig_type").set_value("Grid Plot").run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(plt.get_fignums()) == 0

    # Paste Data empty state
    at.radio(key="curves_input_option").set_value("Paste Data").run()
    assert len(at.exception) == 0
    assert len(plt.get_fignums()) == 0


def test_apptest_calculator_to_plot_curves_session_handoff() -> None:
    """Dataset & column selections from Calculator persist seamlessly into Plot Curves."""
    calc_at = AppTest.from_file(CALCULATOR_PAGE, default_timeout=15).run()
    calc_at.selectbox(key="calc_sample_select").set_value(
        "Multiple Compounds (multiple_example.csv)"
    ).run()
    calc_at.selectbox(key="calc_resp_col").set_value("% Inhibition 1").run()
    assert len(calc_at.exception) == 0
    assert calc_at.session_state["ic50_active_source"] == "multiple_example.csv"
    assert calc_at.session_state["ic50_cols"] == {
        "name": "Compound Name",
        "conc": "Compound Conc",
        "resp": "% Inhibition 1",
    }

    # Transfer shared session state keys to Plot Curves (simulating multipage navigation)
    curves_at = AppTest.from_file(PLOT_CURVES_PAGE, default_timeout=20)
    curves_at.session_state["ic50_active_df"] = calc_at.session_state["ic50_active_df"]
    curves_at.session_state["ic50_active_source"] = calc_at.session_state[
        "ic50_active_source"
    ]
    curves_at.session_state["ic50_cols"] = calc_at.session_state["ic50_cols"]
    curves_at.run()

    assert len(curves_at.exception) == 0
    assert len(curves_at.error) == 0
    assert curves_at.radio(key="curves_input_option").value == "Upload CSV File"
    assert any("multiple_example.csv" in c.value for c in curves_at.caption)
    assert curves_at.selectbox(key="curves_name_col").value == "Compound Name"
    assert curves_at.selectbox(key="curves_conc_col").value == "Compound Conc"
    assert curves_at.selectbox(key="curves_resp_col").value == "% Inhibition 1"
    assert len(plt.get_fignums()) == 0


def test_apptest_multipage_navigation_calculator_to_plot_curves_handoff() -> None:
    """Native st.navigation() switch from Calculator to Plot Curves preserves dataset and columns."""
    main_app = str(APP_DIR / "py50-streamlit.py")
    at = AppTest.from_file(main_app, default_timeout=20).run()

    at.switch_page("page/Calculator.py").run()
    at.selectbox(key="calc_sample_select").set_value(
        "Multiple Compounds (multiple_example.csv)"
    ).run()
    at.selectbox(key="calc_resp_col").set_value("% Inhibition 2").run()
    assert len(at.exception) == 0

    at.switch_page("page/Plot_Curves.py").run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert at.radio(key="curves_input_option").value == "Upload CSV File"
    assert any("multiple_example.csv" in c.value for c in at.caption)
    assert at.selectbox(key="curves_resp_col").value == "% Inhibition 2"
    assert len(plt.get_fignums()) == 0


def test_infer_default_replicate_columns_and_prepare_multi_response() -> None:
    cols = [
        "Compound Name",
        "Compound Conc",
        "% Inhibition 1",
        "% Inhibition 2",
        "% Inhibition Avg",
    ]
    assert infer_default_replicate_columns(cols, "Compound Name", "Compound Conc") == [
        "% Inhibition 1",
        "% Inhibition 2",
    ]

    dirty = pd.DataFrame(
        {
            "Name": ["C1", "C1", "C2"],
            "Conc": ["10", "100", "10"],
            "Rep1": ["20", "bad", "80"],
            "Rep2": ["25", "70", "85"],
        }
    )
    clean, dropped = prepare_curve_dataframe(dirty, "Name", "Conc", ["Rep1", "Rep2"])
    assert dropped == 1
    assert len(clean) == 2
    assert list(clean.columns) == ["Name", "Conc", "Rep1", "Rep2"]


@pytest.mark.parametrize("fig_type", ["Single Plot", "Multi-Curve Plot"])
@pytest.mark.parametrize("errorbar", ["sd", "se", "pi", "ci"])
def test_build_curve_figure_replicate_errorbars(fig_type: str, errorbar: str) -> None:
    df = load_sample_dataset(str(IC50_DATASET_DIR / "multiple_example.csv"))
    query = str(df["Compound Name"].iloc[0]) if fig_type == "Single Plot" else None
    fig, _ = build_curve_figure(
        df,
        fig_type=fig_type,
        name_col="Compound Name",
        conc_col="Compound Conc",
        resp_col=["% Inhibition 1", "% Inhibition 2"],
        query=query,
        title=f"{fig_type} ({errorbar})",
        conc_unit="µM",
        xscale="log",
        xscale_ticks=(-2.5, 2.5),
        line_color="black" if fig_type == "Single Plot" else CBPALETTE,
        marker="o" if fig_type == "Single Plot" else CBMARKERS,
        errorbar=errorbar,
        markersize=9,
        legend=True,
    )
    try:
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) >= 1
    finally:
        plt.close(fig)
    assert len(plt.get_fignums()) == 0


def test_build_curve_figure_grid_plot_rejects_replicate_list() -> None:
    df = load_sample_dataset(str(IC50_DATASET_DIR / "multiple_example.csv"))
    with pytest.raises(ValueError, match="Grid Plot requires a single response column"):
        build_curve_figure(
            df,
            fig_type="Grid Plot",
            name_col="Compound Name",
            conc_col="Compound Conc",
            resp_col=["% Inhibition 1", "% Inhibition 2"],
        )
    assert len(plt.get_fignums()) == 0


def test_apptest_plot_curves_errorbars_toggle_and_grid_guard() -> None:
    at = AppTest.from_file(PLOT_CURVES_PAGE, default_timeout=20).run()
    assert len(at.exception) == 0
    assert at.checkbox(key="curves_show_errorbars").value is False
    assert at.checkbox(key="curves_show_errorbars").disabled is False

    # Enable error bars on Single Plot -> auto-selects replicate columns and renders
    at.checkbox(key="curves_show_errorbars").set_value(True).run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert at.multiselect(key="curves_resp_cols").value == [
        "% Inhibition 1",
        "% Inhibition 2",
    ]
    assert at.sidebar.selectbox(key="curves_single_errorbar").value == "sd"
    assert at.sidebar.slider(key="curves_single_markersize").value == 8
    assert len(plt.get_fignums()) == 0

    # Switch to Multi-Compound sample and Multi-Curve Plot with error bars
    at.selectbox(key="curves_sample_select").set_value(
        "Multiple Compounds (multiple_example.csv)"
    ).run()
    at.radio(key="curves_fig_type").set_value("Multi-Curve Plot").run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert at.sidebar.selectbox(key="curves_multi_errorbar").value == "sd"
    at.sidebar.selectbox(key="curves_multi_errorbar").set_value("se")
    at.sidebar.slider(key="curves_multi_markersize").set_value(10)
    at.sidebar.button[0].click().run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(plt.get_fignums()) == 0

    # Deselecting down to 1 replicate shows a clear warning without crashing
    at.multiselect(key="curves_resp_cols").set_value(["% Inhibition 1"]).run()
    assert len(at.exception) == 0
    assert any("at least 2 replicate" in w.value for w in at.warning)
    assert len(plt.get_fignums()) == 0

    # Switching to Grid Plot disables the checkbox and renders cleanly with a single response col
    at.radio(key="curves_fig_type").set_value("Grid Plot").run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert at.checkbox(key="curves_show_errorbars").disabled is True
    assert len(plt.get_fignums()) == 0
