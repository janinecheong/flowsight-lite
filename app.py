"""FlowSight Lite: Streamlit dashboard (user interface only).

This file draws the dashboard and collects the user's inputs. It contains
no business calculations. Every number comes from the tested functions in
``src/``, so the UI can't disagree with the tests.

Run locally with:  .venv\\Scripts\\python -m streamlit run app.py
"""

from __future__ import annotations

import io
import re
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics import (
    CashSummary,
    calculate_cash_summary,
    calculate_key_costs,
    calculate_warranty_cost_per_customer,
    costs_by_category,
    count_actual_transactions_after,
    format_cad,
)
from src.data_loader import (
    CATEGORY_DIRECTIONS,
    REQUIRED_COLUMNS,
    SAMPLE_OPENING_BALANCE,
    SAMPLE_REPORTING_DATE,
    ValidationResult,
    load_sample_data,
    load_transactions,
    round_to_cents,
)
from src.forecast import (
    DEFAULT_REPLACEMENT_COST_PER_UNIT,
    DEFAULT_SCENARIO_QUANTITY,
    DEFAULT_SHIPPING_COST_PER_UNIT,
    PROJECTION_DAYS,
    SCENARIO_PAYMENT_DAYS,
    ShortageAlert,
    apply_scenario_payments,
    build_baseline_projection,
    detect_cash_shortage,
    scenario_payment_schedule,
    summarize_overdue_expected,
)

# --- Display settings (presentation only) -----------------------------------------

# Readable names for the stored category codes.
CATEGORY_LABELS: dict[str, str] = {
    "sales": "Sales",
    "carrier_claim_reimbursements": "Carrier claim reimbursements",
    "refunds": "Refunds",
    "warranty_replacements": "Warranty replacements",
    "shipping": "Shipping",
    "supplier_payments": "Supplier payments",
    "support_costs": "Support costs",
}

# Nature-inspired palette. Contrast was measured against WCAG AA: every line
# color is at least 3:1 on white and every text color at least 4.5:1. The
# baseline and scenario lines are also told apart by line style (solid vs
# dotted), the legend and the end labels, so color is never the only cue.
BRAND_GREEN = "#2E7D5B"  # baseline line, cost bars, emphasis accent (5.0:1 on white)
SECTION_LABEL_GREEN = "#2B7356"  # small uppercase labels: slightly darker for 5.1:1 on the page
SCENARIO_GRAY = "#7A8087"  # hypothetical scenario line, dotted (4.0:1 on white)
SHORTAGE_RED = "#D64545"  # zero threshold and first-shortage marker (4.4:1)
SHORTAGE_RED_TEXT = "#B83232"  # red text needs a darker shade for 4.5:1 (5.9:1)
TEXT_COLOR = "#1F2A24"
SECONDARY_TEXT_COLOR = "#4A5650"  # captions, labels, axis ticks (6.9:1 on the page, 7.7:1 on white)
CARD_BORDER_COLOR = "#CBD5CC"
TABLE_HEADER_COLOR = "#E3EAE4"
NEUTRAL_LINE_COLOR = "#B5BBB4"  # scenario payment-day markers
GRID_COLOR = "#EEF0EC"  # hairline gridlines
CHART_FONT = "Source Sans Pro, Source Sans 3, sans-serif"  # matches Streamlit's default font

# Container keys. Streamlit adds a CSS class "st-key-<key>" to a container
# created with key=..., which lets the CSS below style specific cards.
CHART_CARD_KEY_PREFIX = "chart-card"
KPI_KEY_PREFIX = "kpi"

# A few CSS adjustments that Streamlit's theme settings can't make:
#   * KPI cards: white surface, visible border, a subtle shadow, equal minimum
#     height, and long labels that wrap instead of being cut off with "...".
#   * The current cash balance card gets a green accent; negative KPI values are red.
#   * Chart cards get a white surface; captions get darker, more readable text.
#   * The comparison table gets a distinct header, row separators and right-aligned figures.
# Most selectors use Streamlit's internal test IDs. If a future Streamlit
# version renames them, the page still works; only these touches are lost.
CUSTOM_CSS = f"""
<style>
[data-testid="stMetric"] {{
    background: #FFFFFF;
    border: 1px solid {CARD_BORDER_COLOR} !important;
    box-shadow: 0 1px 2px rgba(31, 42, 36, 0.06), 0 2px 6px rgba(31, 42, 36, 0.04);
    min-height: 7.5rem;
}}
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {{
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    height: auto !important;
}}
[data-testid="stMetricLabel"] p {{
    color: {SECONDARY_TEXT_COLOR};
    font-size: 0.9rem;
    line-height: 1.3;
}}
[class*="st-key-{KPI_KEY_PREFIX}-emphasis"] [data-testid="stMetric"] {{
    border-top: 4px solid {BRAND_GREEN} !important;
}}
[class*="st-key-{KPI_KEY_PREFIX}-emphasis"] [data-testid="stMetricValue"] {{
    font-size: 2rem;
}}
[class*="st-key-{KPI_KEY_PREFIX}-"][class*="-negative"] [data-testid="stMetricValue"] {{
    color: {SHORTAGE_RED_TEXT};
}}
[class*="st-key-{CHART_CARD_KEY_PREFIX}"] {{
    background: #FFFFFF;
    box-shadow: 0 1px 2px rgba(31, 42, 36, 0.05);
}}
/* Streamlit fades captions with an opacity setting on top of their color, so a
   darker color alone isn't enough: opacity is reset to 1 to show the intended #4A5650. */
[data-testid="stCaptionContainer"] {{
    opacity: 1 !important;
}}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {{
    color: {SECONDARY_TEXT_COLOR} !important;
}}
[data-testid="stTable"] th {{
    background: {TABLE_HEADER_COLOR} !important;
    font-weight: 600;
}}
[data-testid="stTable"] td,
[data-testid="stTable"] th {{
    border-bottom: 1px solid {CARD_BORDER_COLOR} !important;
}}
[data-testid="stTable"] td:not(:first-child),
[data-testid="stTable"] th:not(:first-child) {{
    text-align: right !important;
}}
.fs-eyebrow {{
    color: {SECTION_LABEL_GREEN};
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    margin: 0 0 -0.6rem 0;
}}
</style>
"""

SAMPLE_SOURCE = "Fictional sample data"
UPLOAD_SOURCE = "Upload a CSV file"


# --- Small formatting helpers ------------------------------------------------------


def escape_dollars(text: str) -> str:
    """Escape '$' for Streamlit markdown.

    Streamlit reads text between two dollar signs as a LaTeX formula, so
    "CA$180.00 + CA$25.00" would display as garbled math. Escaped dollars
    display as plain '$'. Use this for any text shown through markdown
    (alerts, captions, markdown blocks), but not for tables or charts.
    """
    return text.replace("$", "\\$")


def cad_md(amount: float) -> str:
    """Format CAD for display inside markdown text (alerts, captions, markdown blocks)."""
    return escape_dollars(format_cad(amount))


def format_day(value: date) -> str:
    """Format a date for display, e.g. 'Dec 10, 2026'. Works the same on every operating system."""
    return f"{value:%b} {value.day}, {value.year}"


def projection_day_number(value: date, reporting_date: date) -> int:
    """Return which projection day (1-30) a date falls on, for labels like 'Day 10'."""
    return (value - reporting_date).days


def kpi_container_key(label: str, amount: float | None, emphasis: bool = False) -> str:
    """Build the container key that tells the CSS how to style a KPI card.

    Example: ("Net cash flow", -30169.44) gives "kpi-card-net-cash-flow-negative",
    which turns the value red. ``emphasis`` marks the headline card with a green accent.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
    kind = "emphasis" if emphasis else "card"
    negative = "-negative" if amount is not None and amount < 0 else ""
    return f"{KPI_KEY_PREFIX}-{kind}-{slug}{negative}"


def kpi_card(
    column,
    label: str,
    amount: float | None,
    help_text: str | None = None,
    emphasis: bool = False,
) -> None:
    """Show one KPI card. ``None`` amounts (no meaningful value) display as 'N/A'."""
    with column.container(key=kpi_container_key(label, amount, emphasis)):
        st.metric(
            label,
            "N/A" if amount is None else format_cad(amount),
            help=help_text,
            border=True,
        )


def section_header(eyebrow: str, title: str, caption: str | None = None) -> None:
    """Draw a section heading: a small uppercase label, a title and an optional caption."""
    st.markdown(f'<p class="fs-eyebrow">{eyebrow}</p>', unsafe_allow_html=True)
    st.subheader(title)
    if caption:
        st.caption(caption)


def apply_chart_style(figure: go.Figure, height: int) -> None:
    """Shared chart styling: white background, light horizontal gridlines, theme font and text colors."""
    figure.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": CHART_FONT, "size": 13, "color": TEXT_COLOR},
        hoverlabel={"font": {"family": CHART_FONT, "size": 13}},
    )
    # automargin lets Plotly widen the margins to fit tick labels such as
    # "CA$-80,000", so axis labels are never clipped.
    figure.update_xaxes(
        showgrid=False,
        linecolor="#D5D9D2",
        tickfont={"color": SECONDARY_TEXT_COLOR},
        automargin=True,
    )
    figure.update_yaxes(
        gridcolor=GRID_COLOR,
        zeroline=False,
        tickfont={"color": SECONDARY_TEXT_COLOR},
        automargin=True,
    )


# --- Data loading (cached so changing a slider doesn't re-read the file) ----------


@st.cache_data(show_spinner=False)
def load_sample_cached() -> ValidationResult:
    """Load the bundled fictional dataset once per session."""
    return load_sample_data()


def load_uploaded_transactions(file_bytes: bytes) -> ValidationResult:
    """Validate an uploaded file on every rerun.

    Deliberately not cached: st.cache_data is shared by everyone using the
    app, and user uploads must never be kept in a cache that other sessions
    can reach. Files are small, so re-reading them is fast.
    """
    return load_transactions(io.BytesIO(file_bytes))


def render_expected_format() -> None:
    """Show the CSV format users need when they upload their own file."""
    with st.expander("Expected CSV format"):
        st.markdown(
            "One row per transaction with these columns (header row required):\n\n"
            + "\n".join(f"- `{column}`" for column in REQUIRED_COLUMNS)
        )
        st.markdown(
            "- `date`: **YYYY-MM-DD** (for example 2026-11-30)\n"
            "- `amount`: positive number in CAD; `direction` decides in or out\n"
            "- `status`: `actual` (already happened) or `expected` (scheduled)\n"
            "- `customer_id`: required for sales, refunds and warranty replacements"
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "category": list(CATEGORY_DIRECTIONS),
                    "required direction": list(CATEGORY_DIRECTIONS.values()),
                }
            ),
            hide_index=True,
        )


def render_validation_messages(result: ValidationResult) -> None:
    """Show validation errors (blocking) or warnings (informational)."""
    if result.errors:
        st.error(
            "**The file was not loaded.** Fix the issues below and upload it again. "
            "Nothing is calculated from a file with errors, so no figures are based on partial data.",
            icon=":material/error:",
        )
        # Error text can quote the user's own values (e.g. an amount of '$50'), so escape it.
        st.markdown("\n".join(f"- {escape_dollars(error)}" for error in result.errors))
    for warning in result.warnings:
        st.warning(escape_dollars(warning), icon=":material/warning:")


# --- Charts --------------------------------------------------------------------------

# Gap between a bar's end and its value label. Leading spaces can be trimmed
# when Plotly renders text, so the gap is two transparent characters instead:
# they take up space but can't be seen. (Hover text uses the unpadded amounts.)
BAR_LABEL_PADDING = '<span style="color:rgba(0,0,0,0)">00</span>'
COST_CHART_HEADROOM = 1.35  # x-axis extends 35% past the largest bar, for value labels
COST_CHART_LEFT_MARGIN_PX = 180  # fits "Warranty replacements" plus the label gap
PROJECTION_LEFT_MARGIN_PX = 100  # fits y-axis labels such as "CA$-100,000"


def build_cost_chart(costs: pd.DataFrame) -> go.Figure:
    """Ranked horizontal bars of actual spending per outflow category (one series, one color)."""
    labels = costs["category"].map(CATEGORY_LABELS)
    # A transparent spacer keeps each value label from touching the end of its bar.
    amount_text = [f"{BAR_LABEL_PADDING}{format_cad(amount)}" for amount in costs["amount"]]

    figure = go.Figure(
        go.Bar(
            x=costs["amount"],
            y=labels,
            orientation="h",
            marker={"color": BRAND_GREEN, "cornerradius": 4},
            text=amount_text,
            textposition="outside",
            textfont={"color": TEXT_COLOR},
            cliponaxis=False,
            customdata=[format_cad(amount) for amount in costs["amount"]],
            hovertemplate="%{y}: %{customdata}<extra></extra>",
        )
    )
    apply_chart_style(figure, height=300)
    # Headroom on the right: the x-axis extends 35% past the largest bar, so
    # even the longest currency label fits outside its bar without clipping.
    largest = max(float(costs["amount"].max()), 1.0)
    figure.update_xaxes(
        range=[0, largest * COST_CHART_HEADROOM],
        tickprefix="CA$",
        tickformat=",.0f",
        showgrid=True,
        gridcolor=GRID_COLOR,
    )
    # An explicit left margin fits the longest category name ("Warranty
    # replacements"); automargin can still widen it, and standoff adds a gap
    # between the names and the bars.
    figure.update_yaxes(
        autorange="reversed",  # largest cost at the top
        showgrid=False,
        automargin=True,
        ticklabelstandoff=8,
    )
    figure.update_layout(
        bargap=0.35,
        margin={"l": COST_CHART_LEFT_MARGIN_PX, "r": 24, "t": 10, "b": 10},
        showlegend=False,
    )
    return figure


# Projection chart layout. The end-of-line labels are two lines of 12px text
# (about 32px tall), so two labels closer than END_LABEL_MIN_GAP_PX would overlap.
PROJECTION_CHART_HEIGHT = 480
PROJECTION_PLOT_HEIGHT_PX = 340  # approximate plot area: chart height minus legend, margins, axis
PROJECTION_BOTTOM_MARGIN_PX = 80  # room for the date labels and the legend beneath them
PROJECTION_LEGEND_Y = -0.2  # legend position below the plot (fraction of plot height)
END_LABEL_MIN_GAP_PX = 36


def end_label_shifts(
    baseline_end: float, scenario_end: float, y_min: float, y_max: float
) -> tuple[int, int]:
    """Calculate vertical pixel shifts for the (baseline, scenario) end labels so they can't overlap.

    The Day 30 values are converted into an approximate on-screen distance. If
    the labels would sit closer than END_LABEL_MIN_GAP_PX, the higher one moves
    up and the lower one moves down by the same amount. Only the labels move;
    the plotted points stay exactly where the data puts them.

    Returns:
        ``(baseline_shift, scenario_shift)`` in pixels; positive means up.
    """
    value_span = (y_max - y_min) or 1.0
    gap_px = abs(baseline_end - scenario_end) / value_span * PROJECTION_PLOT_HEIGHT_PX
    if gap_px >= END_LABEL_MIN_GAP_PX:
        return 0, 0
    half_push = int((END_LABEL_MIN_GAP_PX - gap_px) / 2) + 1
    if baseline_end >= scenario_end:
        return half_push, -half_push
    return -half_push, half_push


def add_projection_line(
    figure: go.Figure, projection: pd.DataFrame, legend_name: str, style: dict
) -> None:
    """Add one projected-balance line with small daily markers and CAD-formatted hover text.

    Straight (linear) segments connect the end-of-day balances. The markers
    show the exact daily values, and the hover text reads them out to the cent.
    """
    figure.add_trace(
        go.Scatter(
            x=projection["date"],
            y=projection["balance"],
            name=legend_name,
            mode="lines+markers",
            line={"color": style["color"], "width": 2, "dash": style["dash"], "shape": "linear"},
            marker={"size": 5, "symbol": style["marker_symbol"], "color": style["color"]},
            customdata=[format_cad(balance) for balance in projection["balance"]],
            hovertemplate=f"{style['short_name']}: %{{customdata}}<extra></extra>",
        )
    )


def add_end_label(
    figure: go.Figure, projection: pd.DataFrame, name: str, color: str, y_shift: int
) -> None:
    """Label a line at its Day 30 end with its name and final balance."""
    last_row = projection.iloc[-1]
    figure.add_annotation(
        x=last_row["date"].strftime("%Y-%m-%d"),
        y=last_row["balance"],
        text=f"<b>{name}</b><br>{format_cad(last_row['balance'])}",
        showarrow=False,
        xanchor="left",
        xshift=10,
        yshift=y_shift,
        align="left",
        font={"size": 12, "color": color},
    )


SHORTAGE_LABEL_DISTANCE_PX = 44  # gap between a shortage marker and its label
SHORTAGE_LABEL_STACK_PX = 30  # extra gap for a second label, so two labels never sit on each other


def shortage_label_offset(balance: float, y_bottom: float, y_top: float, stack_level: int) -> int:
    """Return the vertical pixel offset of a shortage label from its marker (negative = above).

    The label always points toward the middle of the plot: a marker in the lower
    half (shortages usually are) gets its label above it, so the label stays
    inside the plotting area instead of falling onto the date labels below.
    ``stack_level`` (0 or 1) pushes a second label further away, so the
    baseline and scenario labels don't overlap when both lines have a shortage.
    """
    distance = SHORTAGE_LABEL_DISTANCE_PX + stack_level * SHORTAGE_LABEL_STACK_PX
    middle = (y_bottom + y_top) / 2
    return -distance if balance <= middle else distance


def shortage_label_anchor(day: int) -> str:
    """Anchor labels near the chart edges on their inner side, so their text isn't cut off."""
    if day <= 5:
        return "left"
    if day >= PROJECTION_DAYS - 4:
        return "right"
    return "center"


def mark_first_shortage(
    figure: go.Figure,
    alert: ShortageAlert,
    projection: pd.DataFrame,
    y_range: tuple[float, float],
    stack_level: int = 0,
) -> None:
    """Highlight the first day a projection drops below zero with a red marker and label.

    Args:
        y_range: The chart's (bottom, top) y-axis values, used to keep the label inside the plot.
        stack_level: 1 for the second shortage label on the chart, which is placed further out.
    """
    if not alert.has_shortage:
        return
    shortage_date = pd.Timestamp(alert.first_shortage_date)
    shortage_row = projection.loc[projection["date"] == shortage_date].iloc[0]
    balance = shortage_row["balance"]
    figure.add_trace(
        go.Scatter(
            x=[shortage_date],
            y=[balance],
            mode="markers",
            name="First shortage",
            marker={"size": 12, "color": SHORTAGE_RED, "line": {"color": "#FFFFFF", "width": 2}},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    figure.add_annotation(
        x=shortage_date.strftime("%Y-%m-%d"),
        y=balance,
        text=(
            f"First shortage · {format_day(alert.first_shortage_date)} · {format_cad(balance)}"
        ),
        showarrow=True,
        arrowhead=0,
        arrowcolor=SHORTAGE_RED,
        ax=0,
        ay=shortage_label_offset(balance, *y_range, stack_level),
        xanchor=shortage_label_anchor(int(shortage_row["day"])),
        font={"size": 12, "color": SHORTAGE_RED_TEXT},
        bgcolor="rgba(255,255,255,0.92)",
        borderpad=3,
    )


def scenario_payments_in_chart(
    baseline: pd.DataFrame, scenario: pd.DataFrame
) -> list[tuple[pd.Timestamp, float]]:
    """Return (date, amount) for each day the scenario pays more than the baseline.

    Reading the payments from the two projections (instead of recalculating
    them) means every marker matches a real difference in the plotted data,
    and a zero-expense batch never gets a marker.
    """
    extra_outflows = round_to_cents(scenario["outflows"] - baseline["outflows"])
    paid = extra_outflows > 0
    return list(zip(baseline.loc[paid, "date"], extra_outflows[paid]))


def add_payment_markers(figure: go.Figure, baseline: pd.DataFrame, scenario: pd.DataFrame) -> None:
    """Draw a thin vertical line and a short amount label on each scenario payment day.

    The payment days are a week apart, so the short labels have room and don't overlap.
    """
    for batch_number, (payment_date, amount) in enumerate(
        scenario_payments_in_chart(baseline, scenario), start=1
    ):
        payment_x = payment_date.strftime("%Y-%m-%d")
        figure.add_shape(
            type="line",
            x0=payment_x,
            x1=payment_x,
            yref="paper",
            y0=0,
            y1=1,
            line={"color": NEUTRAL_LINE_COLOR, "width": 1},
        )
        figure.add_annotation(
            x=payment_x,
            y=1,
            yref="paper",
            text=f"Batch {batch_number} · {format_cad(amount)}",
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            xshift=4,
            font={"size": 11, "color": SECONDARY_TEXT_COLOR},
        )


# The baseline is the plan of record, so it gets the solid brand-green line;
# the hypothetical scenario is drawn as a lighter, dotted gray line.
BASELINE_STYLE = {
    "color": BRAND_GREEN,
    "dash": "solid",
    "marker_symbol": "circle",
    "short_name": "Baseline",
}
SCENARIO_STYLE = {
    "color": SCENARIO_GRAY,
    "dash": "dot",
    "marker_symbol": "circle-open",
    "short_name": "Scenario",
}
PROJECTION_LEGEND_ENTRY_WIDTH_PX = 150  # fixed width per legend entry, leaving a clear gap between them


def build_projection_chart(
    baseline: pd.DataFrame,
    baseline_alert: ShortageAlert,
    scenario: pd.DataFrame | None,
    scenario_alert: ShortageAlert | None,
) -> go.Figure:
    """Line chart of projected daily balances: the baseline, plus the scenario when it differs.

    Presentation only: it plots the balances it receives without recalculating them.
    """
    show_scenario = scenario is not None and scenario_alert is not None
    figure = go.Figure()

    # Fix the vertical range so the zero line is always visible, with some
    # padding above and below the data.
    all_balances = [*baseline["balance"], *(scenario["balance"] if show_scenario else [])]
    y_min, y_max = min(0.0, *all_balances), max(0.0, *all_balances)
    padding = (y_max - y_min) * 0.12 or 1.0
    y_bottom, y_top = y_min - padding, y_max + padding

    # Shortage zone: a faint red band below zero plus a solid red threshold line.
    figure.add_hrect(
        y0=y_bottom, y1=0, fillcolor=SHORTAGE_RED, opacity=0.05, line_width=0, layer="below"
    )
    figure.add_hline(
        y=0,
        line={"color": SHORTAGE_RED, "width": 1.5},
        annotation_text="Cash shortage threshold (CA$0)",
        annotation_position="bottom left",
        annotation_font={"size": 11, "color": SHORTAGE_RED_TEXT},
    )

    # Short legend names; what each line means is explained in the caption above the chart.
    add_projection_line(figure, baseline, "Baseline", BASELINE_STYLE)
    if show_scenario:
        add_projection_line(figure, scenario, "Scenario", SCENARIO_STYLE)

    # End labels: pushed apart vertically if the two Day 30 values are close.
    if show_scenario:
        baseline_shift, scenario_shift = end_label_shifts(
            baseline["balance"].iloc[-1], scenario["balance"].iloc[-1], y_bottom, y_top
        )
        add_end_label(figure, baseline, "Baseline", BASELINE_STYLE["color"], baseline_shift)
        add_end_label(figure, scenario, "Scenario", SCENARIO_STYLE["color"], scenario_shift)
    else:
        add_end_label(figure, baseline, "Baseline", BASELINE_STYLE["color"], 0)

    # Shortage markers go on last so they sit on top of the lines. If both
    # lines have a shortage, the scenario's label is stacked further out.
    y_range = (y_bottom, y_top)
    mark_first_shortage(figure, baseline_alert, baseline, y_range, stack_level=0)
    if show_scenario:
        scenario_stack_level = 1 if baseline_alert.has_shortage else 0
        mark_first_shortage(
            figure, scenario_alert, scenario, y_range, stack_level=scenario_stack_level
        )

        add_payment_markers(figure, baseline, scenario)

    apply_chart_style(figure, height=PROJECTION_CHART_HEIGHT)
    figure.update_xaxes(hoverformat="%b %d, %Y", tickformat="%b %d")
    figure.update_yaxes(range=[y_bottom, y_top], tickprefix="CA$", tickformat=",.0f")
    figure.update_layout(
        hovermode="x unified",
        # Margins: the right fits the end labels, the top fits the payment labels and
        # the bottom leaves room for the date labels plus the legend below them.
        # The left is set wide enough for the CA$ axis labels (automargin can still widen it).
        margin={
            "l": PROJECTION_LEFT_MARGIN_PX,
            "r": 120,
            "t": 36,
            "b": PROJECTION_BOTTOM_MARGIN_PX,
        },
        # Legend below the date labels, so it can't overlap them or the payment labels at the top.
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": PROJECTION_LEGEND_Y,
            "x": 0,
            # Each entry gets a fixed width wider than its symbol plus name, so the
            # two names never touch and neither is cut short.
            "entrywidth": PROJECTION_LEGEND_ENTRY_WIDTH_PX,
            "entrywidthmode": "pixels",
            "itemwidth": 40,
            "font": {"size": 13, "color": TEXT_COLOR},
        },
    )
    return figure


# --- Page sections -------------------------------------------------------------------


def render_cash_position(summary: CashSummary, reporting_date: date) -> None:
    """Show the four headline cash KPIs from actual transactions."""
    section_header(
        "Historical actuals",
        "Cash position",
        f"Based on **actual** transactions through {format_day(reporting_date)}.",
    )
    columns = st.columns(4)
    kpi_card(
        columns[0],
        "Current cash balance",
        summary.current_balance,
        help_text="Opening balance + actual inflows − actual outflows through the reporting date.",
        emphasis=True,  # the headline figure: green accent and a slightly larger value
    )
    kpi_card(columns[1], "Total inflows", summary.total_inflows)
    kpi_card(columns[2], "Total outflows", summary.total_outflows)
    kpi_card(
        columns[3],
        "Net cash flow",
        summary.net_cash_flow,
        help_text="Total inflows − total outflows.",
    )


def render_operational_costs(transactions: pd.DataFrame, reporting_date: date) -> None:
    """Show customer-driven cost KPIs and the cost-by-category chart."""
    section_header(
        "Historical actuals",
        "Customer operations costs",
        f"Based on **actual** transactions through {format_day(reporting_date)}.",
    )

    key_costs = calculate_key_costs(transactions, reporting_date)
    warranty_per_customer = calculate_warranty_cost_per_customer(transactions, reporting_date)

    columns = st.columns(4)
    kpi_card(columns[0], "Refunds", key_costs["refunds"])
    kpi_card(columns[1], "Warranty replacements", key_costs["warranty_replacements"])
    kpi_card(columns[2], "Shipping", key_costs["shipping"])
    kpi_card(
        columns[3],
        "Warranty cost per unique customer (actual transactions)",
        warranty_per_customer,
        help_text=(
            "Actual warranty replacement costs ÷ unique customer IDs appearing in actual "
            "transactions through the reporting date. Not the entire customer base. "
            "Shows N/A when no customers appear."
        ),
    )

    costs = costs_by_category(transactions, reporting_date)
    st.space("small")
    with st.container(border=True, key=f"{CHART_CARD_KEY_PREFIX}-costs"):
        st.markdown("**Operational costs by category**")
        st.plotly_chart(
            build_cost_chart(costs), width="stretch", theme=None, config={"displayModeBar": False}
        )
    with st.expander("View cost table"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Category": costs["category"].map(CATEGORY_LABELS),
                    "Actual cost (CAD)": [format_cad(amount) for amount in costs["amount"]],
                }
            ),
            hide_index=True,
            width="stretch",
        )


def render_shortage_alert(
    label: str, alert: ShortageAlert, reporting_date: date, current_balance: float
) -> None:
    """Show one projection's shortage status as a labelled alert box (icon + text).

    Layout: a bold one-line verdict, then one fact per line, which is quicker
    to scan than a single long sentence.
    """
    # "  \n" is a markdown line break inside the same alert box.
    lowest_line = (
        f"Lowest balance: **{cad_md(alert.minimum_balance)}** on "
        f"{format_day(alert.minimum_balance_date)} "
        f"(Day {projection_day_number(alert.minimum_balance_date, reporting_date)})"
    )
    if alert.has_shortage:
        first_day = alert.first_shortage_date
        lines = [
            f"**{label}: cash shortage projected**",
            f"First shortage: **{format_day(first_day)}** "
            f"(Day {projection_day_number(first_day, reporting_date)})",
            lowest_line,
        ]
        if current_balance < 0:
            lines.append("Cash is already negative on the reporting date.")
        st.error("  \n".join(lines), icon=":material/error:")
    else:
        lines = [
            f"**{label}: no cash shortage projected**",
            f"Balance stays at or above CA\\$0.00 for all {PROJECTION_DAYS} days",
            lowest_line,
        ]
        st.success("  \n".join(lines), icon=":material/check_circle:")


def render_comparison_table(
    baseline: pd.DataFrame,
    baseline_alert: ShortageAlert,
    scenario: pd.DataFrame,
    scenario_alert: ShortageAlert,
) -> None:
    """Show baseline and scenario results side by side, with the difference."""

    def first_shortage_text(alert: ShortageAlert) -> str:
        return format_day(alert.first_shortage_date) if alert.has_shortage else "None"

    baseline_end = baseline["balance"].iloc[-1]
    scenario_end = scenario["balance"].iloc[-1]
    table = pd.DataFrame(
        {
            "Measure": [
                f"Balance on Day {PROJECTION_DAYS}",
                "Lowest projected balance",
                "Date of lowest balance",
                "First shortage date",
            ],
            "Baseline": [
                format_cad(baseline_end),
                format_cad(baseline_alert.minimum_balance),
                format_day(baseline_alert.minimum_balance_date),
                first_shortage_text(baseline_alert),
            ],
            "Scenario": [
                format_cad(scenario_end),
                format_cad(scenario_alert.minimum_balance),
                format_day(scenario_alert.minimum_balance_date),
                first_shortage_text(scenario_alert),
            ],
            "Change": [
                format_cad(scenario_end - baseline_end),
                format_cad(scenario_alert.minimum_balance - baseline_alert.minimum_balance),
                "",
                "",
            ],
        }
    )

    def color_value(text: str) -> str:
        """Red text for negative amounts (formatted amounts start with '-')."""
        return f"color: {SHORTAGE_RED_TEXT}" if text.startswith("-") else ""

    # pandas Styler (already installed with pandas) adds presentation only:
    # right-aligned figures, a bold Change column and red negatives.
    styled = (
        table.style.hide(axis="index")
        .map(color_value, subset=["Baseline", "Scenario", "Change"])
        .set_properties(subset=["Baseline", "Scenario", "Change"], **{"text-align": "right"})
        .set_properties(subset=["Change"], **{"font-weight": "600"})
        .set_properties(subset=["Measure"], **{"color": SECONDARY_TEXT_COLOR})
        .set_table_styles([{"selector": "th", "props": "text-align: right;"}])
    )
    st.table(styled, border="horizontal", hide_index=True)


def render_projection_table(baseline: pd.DataFrame, scenario: pd.DataFrame) -> None:
    """Show the day-by-day projection: the table version of the chart."""
    with st.expander("View daily projection table"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Day": baseline["day"],
                    "Date": [format_day(d) for d in baseline["date"]],
                    "Expected inflows": [format_cad(v) for v in baseline["inflows"]],
                    "Expected outflows": [format_cad(v) for v in baseline["outflows"]],
                    "Baseline balance": [format_cad(v) for v in baseline["balance"]],
                    "Scenario balance": [format_cad(v) for v in scenario["balance"]],
                }
            ),
            hide_index=True,
            width="stretch",
        )


def render_assumptions(reporting_date: date) -> None:
    """Disclose every rule behind the projection and scenario."""
    first_day = date.fromordinal(reporting_date.toordinal() + 1)
    last_day = date.fromordinal(reporting_date.toordinal() + PROJECTION_DAYS)
    payment_days = ", ".join(
        f"Day {day} ({format_day(date.fromordinal(reporting_date.toordinal() + day))})"
        for day in SCENARIO_PAYMENT_DAYS
    )
    with st.expander("Projection assumptions", icon=":material/info:"):
        st.markdown(
            f"""
- **Deterministic, not predictive.** The projection only adds up scheduled transactions.
  It uses no statistics or machine learning.
- **Starting point:** the current cash balance on {format_day(reporting_date)}, which is the
  opening balance plus all *actual* transactions through that date.
- **Window:** exactly {PROJECTION_DAYS} days, Day 1 = {format_day(first_day)} to
  Day {PROJECTION_DAYS} = {format_day(last_day)}.
- **What moves cash:** only transactions with status *expected* dated inside the window.
  Expected transactions after Day {PROJECTION_DAYS} are not included.
- **Days without transactions** keep the previous day's balance.
- **Overdue expected transactions** (expected, dated on or before the reporting date) are
  excluded and listed in the warning above, because their timing is unknown.
- **Cash shortage** means a projected balance strictly below CA\\$0.00. A balance of exactly
  CA\\$0.00 is not a shortage.
- **Scenario expense** = additional replacement units × (replacement cost per unit +
  shipping cost per unit). It is hypothetical and is never added to the baseline.
- **Scenario payment timing:** replacements are paid in three batches, on {payment_days}.
  Units are split as evenly as possible, with any extra units in the earliest batches
  (e.g. 40 units = 14 + 13 + 13). Each payment lowers the scenario balance from its
  date onward, so the gap to the baseline widens in steps. The batches always add up
  to the full scenario expense, to the cent.
- All amounts are in **CAD** and rounded to the cent.
"""
        )


# --- Main page -----------------------------------------------------------------------


def main() -> None:
    """Build the dashboard from top to bottom on every Streamlit rerun."""
    st.set_page_config(
        page_title="FlowSight Lite", page_icon=":material/monitoring:", layout="wide"
    )
    st.html(CUSTOM_CSS)
    st.markdown(
        '<p class="fs-eyebrow">Customer Operations & Cash Flow Intelligence</p>',
        unsafe_allow_html=True,
    )
    st.title("FlowSight Lite")
    st.caption(
        "Understand operational costs, anticipate cash flow risks and test the financial "
        "impact of warranty decisions. "
        "**All business data is fictional and for demonstration purposes only.**"
    )

    # --- Sidebar inputs ---------------------------------------------------------------
    with st.sidebar:
        st.header("Data")
        source = st.radio("Transaction data", [SAMPLE_SOURCE, UPLOAD_SOURCE])
        uploaded_file = None
        if source == UPLOAD_SOURCE:
            uploaded_file = st.file_uploader("Transactions CSV", type=["csv"])
            st.caption(
                "Please upload fictional or anonymized data only. Files are processed in "
                "server memory during your session and are not saved."
            )
            render_expected_format()

        st.header("Reporting inputs")
        reporting_date = st.date_input(
            "Reporting date",
            value=SAMPLE_REPORTING_DATE,
            help="KPIs include actual transactions up to and including this date. "
            "The projection starts the next day.",
        )
        opening_balance = st.number_input(
            "Opening cash balance (CAD)",
            value=SAMPLE_OPENING_BALANCE,
            step=1000.0,
            format="%.2f",
            help="Cash held before the earliest transaction in the dataset. "
            "Enter a negative number for an overdraft.",
        )

    # --- Load and validate data -----------------------------------------------------
    if source == SAMPLE_SOURCE:
        result = load_sample_cached()
    elif uploaded_file is None:
        st.info(
            "Upload a transactions CSV in the sidebar to begin, or switch back to the "
            "fictional sample data.",
            icon=":material/upload_file:",
        )
        return
    else:
        result = load_uploaded_transactions(uploaded_file.getvalue())

    render_validation_messages(result)
    if not result.is_valid:
        return
    # A date picker can be cleared by the user, so check before calculating.
    if not isinstance(reporting_date, date):
        st.warning("Choose a reporting date in the sidebar to continue.", icon=":material/event:")
        return

    transactions = result.data

    # --- Data notices: anything excluded is always disclosed ------------------------
    later_actuals = count_actual_transactions_after(transactions, reporting_date)
    if later_actuals:
        st.info(
            f"{later_actuals} actual transaction(s) dated after {format_day(reporting_date)} "
            "are excluded from all figures, because they haven't happened as of the reporting date.",
            icon=":material/info:",
        )
    overdue = summarize_overdue_expected(transactions, reporting_date)
    if overdue.count:
        st.warning(
            f"**{overdue.count} overdue expected transaction(s)** are dated on or before "
            f"{format_day(reporting_date)} but haven't been recorded as actual. They are "
            "excluded from the current balance and the projection.\n\n"
            f"- Overdue expected inflows: **{cad_md(overdue.total_inflows)}**\n"
            f"- Overdue expected outflows: **{cad_md(overdue.total_outflows)}**",
            icon=":material/schedule:",
        )

    # --- Historical KPIs ----------------------------------------------------------------
    summary = calculate_cash_summary(transactions, float(opening_balance), reporting_date)
    st.space("medium")
    render_cash_position(summary, reporting_date)
    st.space("medium")
    render_operational_costs(transactions, reporting_date)
    st.space("medium")

    # --- Projection and what-if scenario ------------------------------------------------
    section_header(
        "Forecast & scenario",
        f"{PROJECTION_DAYS}-day cash flow projection",
        "**Baseline** = current balance + scheduled **expected** transactions. "
        "**Scenario** = baseline + a **hypothetical** warranty replacement expense.",
    )

    st.markdown("**Warranty replacement what-if**")
    input_columns = st.columns(3)
    quantity = input_columns[0].number_input(
        "Additional replacement units",
        min_value=0,
        max_value=100_000,
        value=DEFAULT_SCENARIO_QUANTITY,
        step=1,
    )
    unit_cost = input_columns[1].number_input(
        "Incremental replacement cash cost per unit (CAD)",
        min_value=0.0,
        max_value=1_000_000.0,
        value=DEFAULT_REPLACEMENT_COST_PER_UNIT,
        step=5.0,
        format="%.2f",
    )
    shipping_cost = input_columns[2].number_input(
        "Shipping cost per unit (CAD)",
        min_value=0.0,
        max_value=1_000_000.0,
        value=DEFAULT_SHIPPING_COST_PER_UNIT,
        step=1.0,
        format="%.2f",
    )

    try:
        payments = scenario_payment_schedule(int(quantity), float(unit_cost), float(shipping_cost))
    except ValueError as exc:
        st.error(f"Scenario inputs are not valid: {exc}", icon=":material/error:")
        return
    # The batches add up to exactly quantity × (cost + shipping), so their sum is the total.
    additional_expense = round_to_cents(sum(expense for _day, _units, expense in payments))

    expense_summary = (
        f"Additional expense = {int(quantity):,} × ({cad_md(unit_cost)} + "
        f"{cad_md(shipping_cost)}) = **{cad_md(additional_expense)}**"
    )
    if payments:
        batch_text = " · ".join(
            f"Day {day} ({format_day(date.fromordinal(reporting_date.toordinal() + day))}): "
            f"{units:,} unit(s), {cad_md(expense)}"
            for day, units, expense in payments
        )
        batch_count = "1 batch" if len(payments) == 1 else f"{len(payments)} batches"
        expense_summary += f", paid in {batch_count}  \n{batch_text}"
    st.markdown(expense_summary + ".")

    baseline = build_baseline_projection(transactions, summary.current_balance, reporting_date)
    scenario = apply_scenario_payments(baseline, payments)
    baseline_alert = detect_cash_shortage(baseline)
    scenario_alert = detect_cash_shortage(scenario)

    alert_columns = st.columns(2)
    with alert_columns[0]:
        render_shortage_alert("Baseline", baseline_alert, reporting_date, summary.current_balance)
    with alert_columns[1]:
        if additional_expense > 0:
            render_shortage_alert(
                "Scenario", scenario_alert, reporting_date, summary.current_balance
            )
        else:
            st.info(
                "No additional replacements entered, so the scenario equals the baseline.",
                icon=":material/info:",
            )

    # Only draw the scenario line when it differs from the baseline; with no
    # extra expense the two lines would sit exactly on top of each other.
    show_scenario = additional_expense > 0
    with st.container(border=True, key=f"{CHART_CARD_KEY_PREFIX}-projection"):
        st.markdown("**Projected daily cash balance**")
        st.plotly_chart(
            build_projection_chart(
                baseline,
                baseline_alert,
                scenario if show_scenario else None,
                scenario_alert if show_scenario else None,
            ),
            width="stretch",
            theme=None,
            config={"displayModeBar": False},
        )
        st.caption(
            "Points show end-of-day balances. Lines connect consecutive days for readability; "
            "cash changes only on days with scheduled transactions. Hover over the chart for "
            "exact daily values."
        )

    st.space("small")
    st.markdown("**Baseline vs scenario**")
    render_comparison_table(baseline, baseline_alert, scenario, scenario_alert)
    render_projection_table(baseline, scenario)
    render_assumptions(reporting_date)


if __name__ == "__main__":
    main()
