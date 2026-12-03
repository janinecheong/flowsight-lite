"""Tests for app.py: AppTest smoke tests plus projection-chart presentation checks.

AppTest runs the dashboard script headlessly, without a browser or server.
These tests don't re-check calculations (the module tests do that). They
confirm the page renders without errors, shows the expected headline
results and alerts for the fictional sample data, and that the projection
chart is styled as approved while plotting the exact calculated balances.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import app as dashboard  # chart-building functions, for the chart tests below
from src.analytics import calculate_cash_summary, costs_by_category, format_cad
from src.data_loader import SAMPLE_OPENING_BALANCE, SAMPLE_REPORTING_DATE, load_sample_data
from src.forecast import (
    apply_scenario_expense,
    apply_scenario_payments,
    build_baseline_projection,
    detect_cash_shortage,
    scenario_payment_schedule,
)

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app() -> AppTest:
    """Run the dashboard once with its default inputs (sample data, default scenario)."""
    return AppTest.from_file(APP_PATH, default_timeout=30).run()


def number_input(app: AppTest, label: str):
    """Find a number input by its visible label."""
    return next(widget for widget in app.number_input if widget.label == label)


def test_dashboard_renders_sample_data_without_errors(app):
    # The default demo must render cleanly and show the documented headline figures.
    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Current cash balance"] == "CA$9,830.56"
    assert metrics["Warranty cost per unique customer (actual transactions)"] == "CA$49.44"


def test_default_scenario_shows_baseline_ok_and_scenario_shortage(app):
    # Demo story: the baseline stays positive, while 25 extra replacements cause a shortage.
    assert any("Baseline: no cash shortage projected" in box.value for box in app.success)
    assert any("Scenario: cash shortage projected" in box.value for box in app.error)
    # The overdue expected transactions are disclosed, not silently dropped.
    assert any("2 overdue expected transaction(s)" in box.value for box in app.warning)


def test_expense_summary_lists_the_three_payment_batches(app):
    # The default 40 units are shown as three dated batches that add up to CA$8,200.
    summary = next(m.value for m in app.markdown if "Additional expense" in m.value)
    assert "CA\\$8,200.00" in summary
    for batch in ("Day 7 (Dec 7, 2026): 14 unit(s)", "Day 14", "Day 21"):
        assert batch in summary


def test_zero_replacements_reproduce_the_baseline(app):
    # With no extra units the scenario equals the baseline, so no shortage alert remains.
    number_input(app, "Additional replacement units").set_value(0).run()

    assert not app.exception
    assert not app.error
    assert any("scenario equals the baseline" in box.value for box in app.info)


def test_upload_mode_without_a_file_prompts_the_user(app):
    # Choosing upload with no file shows guidance instead of failing or showing stale figures.
    app.radio[0].set_value("Upload a CSV file").run()

    assert not app.exception
    assert not app.metric
    assert any("Upload a transactions CSV" in box.value for box in app.info)


def test_upload_mode_asks_for_fictional_or_anonymized_data(app):
    # Privacy: users are reminded not to upload real customer data.
    app.radio[0].set_value("Upload a CSV file").run()
    assert any("fictional or anonymized data only" in caption.value for caption in app.caption)


def test_uploaded_data_is_never_cached_but_sample_data_is():
    # st.cache_data is shared by every user of a deployed app, so uploaded
    # files must not go through it. Cached functions gain a .clear() method;
    # the upload loader must not have one, while the shared fictional sample may.
    assert not hasattr(dashboard.load_uploaded_transactions, "clear")
    assert hasattr(dashboard.load_sample_cached, "clear")


# --- Projection chart (presentation checks on the Plotly figure) -------------------
# These build the chart directly from the tested src/ functions and inspect the
# figure. They confirm styling choices and that the chart plots exactly the
# projected balances, without recalculating anything.

def sample_projections(additional_expense: float):
    """Return (baseline, scenario) projections for the sample data with a given scenario expense."""
    data = load_sample_data().data
    summary = calculate_cash_summary(data, SAMPLE_OPENING_BALANCE, SAMPLE_REPORTING_DATE)
    baseline = build_baseline_projection(data, summary.current_balance, SAMPLE_REPORTING_DATE)
    return baseline, apply_scenario_expense(baseline, additional_expense)


def sample_chart(additional_expense: float = 5125.0):
    """Build the projection chart for the sample data, as the dashboard does."""
    baseline, scenario = sample_projections(additional_expense)
    return dashboard.build_projection_chart(
        baseline, detect_cash_shortage(baseline), scenario, detect_cash_shortage(scenario)
    ), baseline, scenario


def trace_named(figure, name: str):
    """Find a chart trace by its legend name."""
    return next(trace for trace in figure.data if trace.name == name)


def test_projection_lines_are_linear_with_distinct_styles():
    # Straight segments (no staircase, no spline). The baseline is a solid brand
    # green and the scenario a dotted muted gray, so the two lines differ in style
    # as well as color. Both show small daily markers in their line's color.
    figure, _, _ = sample_chart()
    baseline_line = trace_named(figure, "Baseline")
    scenario_line = trace_named(figure, "Scenario")

    for line in (baseline_line, scenario_line):
        assert line.line.shape == "linear"
        assert "markers" in line.mode
    assert (baseline_line.line.dash, baseline_line.line.color) == ("solid", dashboard.BRAND_GREEN)
    assert (scenario_line.line.dash, scenario_line.line.color) == ("dot", dashboard.SCENARIO_GRAY)
    for line in (baseline_line, scenario_line):
        assert line.marker.color == line.line.color


def test_chart_plots_and_hovers_the_exact_projected_balances():
    # The chart must show the calculated balances unchanged, and the hover text
    # must read them out to the cent.
    figure, baseline, scenario = sample_chart()
    for name, projection in (
        ("Baseline", baseline),
        ("Scenario", scenario),
    ):
        line = trace_named(figure, name)
        assert list(line.y) == projection["balance"].tolist()
        assert list(line.customdata) == [format_cad(v) for v in projection["balance"]]


def test_first_shortage_is_marked_in_red_only_when_a_shortage_exists():
    # Sample scenario: first shortage on Dec 10 gets a red marker. The baseline
    # (no shortage) and the zero-expense chart have no marker at all.
    figure, _, _ = sample_chart(5125.0)
    markers = [trace for trace in figure.data if trace.name == "First shortage"]
    assert len(markers) == 1
    assert markers[0].marker.color == dashboard.SHORTAGE_RED
    assert str(markers[0].x[0])[:10] == "2026-12-10"

    no_shortage_figure, _, _ = sample_chart(0.0)
    assert not [trace for trace in no_shortage_figure.data if trace.name == "First shortage"]


def test_zero_threshold_is_a_visible_red_line():
    # The CA$0 threshold is drawn in red, and the y-axis range always includes zero.
    figure, _, _ = sample_chart()
    zero_lines = [
        shape for shape in figure.layout.shapes if shape.type == "line" and shape.y0 == shape.y1 == 0
    ]
    assert zero_lines and zero_lines[0].line.color == dashboard.SHORTAGE_RED
    y_bottom, y_top = figure.layout.yaxis.range
    assert y_bottom < 0 < y_top


def test_end_labels_are_pushed_apart_when_day_30_values_are_close():
    # A CA$1 scenario ends almost exactly where the baseline ends, so the two
    # end labels would overlap. They must be shifted apart by at least the
    # minimum gap: the higher one up, the lower one down.
    figure, _, _ = sample_chart(1.0)
    shifts = {
        annotation.text.split("</b>")[0].removeprefix("<b>"): annotation.yshift
        for annotation in figure.layout.annotations
        if annotation.text.startswith("<b>")
    }
    assert shifts["Baseline"] > 0 > shifts["Scenario"]  # baseline ends CA$1 higher
    assert shifts["Baseline"] - shifts["Scenario"] >= dashboard.END_LABEL_MIN_GAP_PX


def test_end_labels_stay_in_place_when_values_are_far_apart():
    # With the default scenario the Day 30 values differ by CA$5,125: no shift is needed.
    assert dashboard.end_label_shifts(7271.06, 2146.06, -3000.0, 17000.0) == (0, 0)


# --- Visual QA corrections (margins, label placement, KPI styling keys) ------------


def shortage_annotations(figure):
    """Return the chart's first-shortage labels."""
    return [a for a in figure.layout.annotations if a.text.startswith("First shortage")]


def test_cost_chart_reserves_room_for_category_and_value_labels():
    # Category names get an automatic left margin (so "Warranty replacements"
    # isn't clipped), value labels are padded off the bar ends, and the x-axis
    # extends past the largest bar so the longest currency label fits.
    data = load_sample_data().data
    costs = costs_by_category(data, SAMPLE_REPORTING_DATE)
    figure = dashboard.build_cost_chart(costs)

    assert figure.layout.yaxis.automargin is True
    assert figure.layout.yaxis.ticklabelstandoff >= 8
    assert all(label.startswith(dashboard.BAR_LABEL_PADDING) for label in figure.data[0].text)
    assert figure.layout.xaxis.range[1] >= costs["amount"].max() * 1.3
    # Hover still shows the exact unpadded amounts.
    assert list(figure.data[0].customdata) == [format_cad(v) for v in costs["amount"]]


def test_projection_chart_has_room_for_axis_labels_and_legend():
    # Axis labels size the margins automatically (no clipped CA$ labels), and the
    # legend sits below the date labels with a bottom margin big enough to hold it.
    figure, _, _ = sample_chart()

    assert figure.layout.yaxis.automargin is True
    assert figure.layout.xaxis.automargin is True
    assert figure.layout.legend.y <= -0.15
    assert figure.layout.margin.b >= 60


def test_shortage_label_points_into_the_plot_not_onto_the_date_axis():
    # The sample scenario's shortage marker is in the lower part of the chart,
    # so its label must go above it (negative offset), away from the date labels.
    figure, _, _ = sample_chart()
    (label,) = shortage_annotations(figure)
    assert label.ay < 0


def test_two_shortage_labels_are_stacked_apart():
    # With a negative opening balance both lines hit a shortage on Day 1. Their
    # labels must sit at different distances so they don't cover each other,
    # and Day 1 labels are anchored inward (left) so the text isn't cut off.
    data = load_sample_data().data
    baseline = build_baseline_projection(data, -50_000.0, SAMPLE_REPORTING_DATE)
    scenario = apply_scenario_expense(baseline, 5125.0)
    figure = dashboard.build_projection_chart(
        baseline, detect_cash_shortage(baseline), scenario, detect_cash_shortage(scenario)
    )
    labels = shortage_annotations(figure)

    assert len(labels) == 2
    assert labels[0].ay != labels[1].ay
    assert all(label.xanchor == "left" for label in labels)


@pytest.mark.parametrize(("quantity", "expected_labels"), [
    (40, ["Batch 1 · CA$2,870.00", "Batch 2 · CA$2,665.00", "Batch 3 · CA$2,665.00"]),
    (1, ["Batch 1 · CA$205.00"]),
])
def test_chart_marks_each_scenario_payment_batch(quantity, expected_labels):
    # One payment marker per non-empty batch (Days 7, 14, 21), labelled with the
    # amount actually paid. A single unit means one batch, so only one marker.
    baseline, _ = sample_projections(0.0)
    scenario = apply_scenario_payments(baseline, scenario_payment_schedule(quantity, 180.0, 25.0))
    figure = dashboard.build_projection_chart(
        baseline, detect_cash_shortage(baseline), scenario, detect_cash_shortage(scenario)
    )
    labels = [a.text for a in figure.layout.annotations if a.text.startswith("Batch")]
    assert labels == expected_labels
    payment_lines = [s for s in figure.layout.shapes if s.type == "line" and s.yref == "paper"]
    assert len(payment_lines) == len(expected_labels)


def test_zero_cost_batches_get_no_payment_markers():
    # Units with CA$0 costs pay nothing, so no zero-amount markers are drawn.
    baseline, _ = sample_projections(0.0)
    scenario = apply_scenario_payments(baseline, scenario_payment_schedule(40, 0.0, 0.0))
    assert dashboard.scenario_payments_in_chart(baseline, scenario) == []


@pytest.mark.parametrize(
    ("label", "amount", "emphasis", "expected_key"),
    [
        ("Net cash flow", -30169.44, False, "kpi-card-net-cash-flow-negative"),
        ("Total inflows", 56216.35, False, "kpi-card-total-inflows"),
        ("Current cash balance", 9830.56, True, "kpi-emphasis-current-cash-balance"),
        ("Current cash balance", -10.0, True, "kpi-emphasis-current-cash-balance-negative"),
        ("Warranty cost per unique customer (actual transactions)", None, False,
         "kpi-card-warranty-cost-per-unique-customer-actual-transactions"),
    ],
)
def test_kpi_container_keys_drive_card_styling(label, amount, emphasis, expected_key):
    # The CSS turns values red when the key ends in "-negative" and adds the
    # green accent for "kpi-emphasis"; an N/A value (None) is never negative.
    assert dashboard.kpi_container_key(label, amount, emphasis) == expected_key
