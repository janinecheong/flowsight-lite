"""30-day cash flow projection, warranty what-if scenario and shortage detection.

The projection is deterministic: no statistics or machine learning. It starts
from the current cash balance and applies the *expected* transactions
scheduled for each of the next 30 days. Days with nothing scheduled keep the
previous day's balance.

The what-if scenario adds extra warranty-replacement payments, split into
three batches paid on Days 7, 14 and 21. It always returns a new table, so
the baseline projection is never changed and the two can be compared side
by side.

All money values are rounded to cents with the shared ``round_to_cents`` helper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import pandas as pd

from src.data_loader import round_to_cents

PROJECTION_DAYS = 30
# Default day for a single scenario payment (used by apply_scenario_expense).
SCENARIO_PAYMENT_DAY = 7
# Approved assumption: replacements (and their shipping) are paid in three
# batches, one week apart, instead of all at once. Days count from the reporting date.
SCENARIO_PAYMENT_DAYS = (7, 14, 21)

# Default what-if inputs: 40 extra replacements at CA$180 incremental cash cost
# plus CA$25 shipping each (40 × 205 = CA$8,200, paid as 14 / 13 / 13 units).
# The app pre-fills these, and with the sample data they turn a positive
# baseline into a projected shortage.
DEFAULT_SCENARIO_QUANTITY = 40
DEFAULT_REPLACEMENT_COST_PER_UNIT = 180.00
DEFAULT_SHIPPING_COST_PER_UNIT = 25.00

PROJECTION_COLUMNS =["day", "date", "inflows", "outflows", "net_change", "balance"]


@dataclass(frozen=True)
class OverdueSummary:
    """Expected transactions dated on or before the reporting date.

    These were planned but haven't been confirmed as actual. They aren't
    history and they fall outside the projection window, so they're left out
    of all calculations and reported to the user instead.

    Attributes:
        count: Number of overdue expected transactions.
        total_inflows: Overdue money still expected to come in (CAD).
        total_outflows: Overdue money still expected to go out (CAD), as a positive number.
    """

    count: int
    total_inflows: float
    total_outflows: float


@dataclass(frozen=True)
class ShortageAlert:
    """Result of checking a projection for cash shortages.

    Attributes:
        has_shortage: True if any projected balance is strictly below zero.
        first_shortage_date: The first day the balance goes below zero, or None.
        minimum_balance: The lowest projected balance (CAD).
        minimum_balance_date: The first day that lowest balance is reached.
    """

    has_shortage: bool
    first_shortage_date: date | None
    minimum_balance: float
    minimum_balance_date: date


def build_baseline_projection(
    transactions: pd.DataFrame, current_balance: float, reporting_date: date
) -> pd.DataFrame:
    """Project the daily cash balance for the 30 days after the reporting date.

    Rules:
      * Day 1 is the day after the reporting date and Day 30 is reporting date + 30.
      * Only ``expected`` transactions dated inside that window move cash.
        Actual rows are history; expected rows outside the window are ignored.
      * Several transactions on the same day are added together.
      * Balance on day N = current balance + the net change of days 1..N.
        A day with no transactions keeps the previous balance.

    Args:
        transactions: Validated transaction table.
        current_balance: Cash on the reporting date (from ``calculate_cash_summary``).
        reporting_date: The "as of" date chosen by the user.

    Returns:
        A table with exactly 30 rows and columns ``day``, ``date``, ``inflows``,
        ``outflows``, ``net_change`` and ``balance``. Money is rounded to cents
        and outflows are positive numbers.

    Raises:
        ValueError: If ``current_balance`` is NaN or infinite.
    """
    if not math.isfinite(current_balance):
        raise ValueError(f"Current balance must be a finite number, got {current_balance!r}")

    # The 30 calendar days of the projection window.
    first_day = pd.Timestamp(reporting_date) + pd.Timedelta(days=1)
    window_dates = pd.date_range(start=first_day, periods=PROJECTION_DAYS, freq="D")

    # Keep only expected transactions that fall inside the window.
    in_window = transactions[
        (transactions["status"] == "expected")
        & (transactions["date"] >= window_dates[0])
        & (transactions["date"] <= window_dates[-1])
    ]

    # Total inflows and outflows for each date. reindex() adds the days with
    # no transactions as 0.0, so every one of the 30 days has a row.
    daily_inflows = _daily_totals(in_window, "inflow", window_dates)
    daily_outflows = _daily_totals(in_window, "outflow", window_dates)
    net_change = round_to_cents(daily_inflows - daily_outflows)

    # Running total: each day's balance is the previous balance plus that
    # day's net change. Rounding to cents stops floating-point noise from
    # turning an exact 0.00 into a tiny negative "shortage".
    balance = round_to_cents(current_balance + net_change.cumsum())

    return pd.DataFrame(
        {
            "day": range(1, PROJECTION_DAYS + 1),
            "date": window_dates,
            "inflows": daily_inflows.to_numpy(),
            "outflows": daily_outflows.to_numpy(),
            "net_change": net_change.to_numpy(),
            "balance": balance.to_numpy(),
        },
        columns=PROJECTION_COLUMNS,
    )


def _daily_totals(
    in_window: pd.DataFrame, direction: str, window_dates: pd.DatetimeIndex
) -> pd.Series:
    """Add up one direction's amounts per date, giving 0.0 on days without transactions."""
    rows = in_window[in_window["direction"] == direction]
    totals = rows.groupby("date")["amount"].sum().reindex(window_dates, fill_value=0.0)
    return round_to_cents(totals.astype("float64"))


def calculate_additional_replacement_expense(
    quantity: int, replacement_cost_per_unit: float, shipping_cost_per_unit: float
) -> float:
    """Calculate the extra cash needed for additional warranty replacements.

    Formula (approved): quantity × (replacement cost per unit + shipping cost per unit).
    Both costs apply to every unit, which is why they're added before multiplying.

    Args:
        quantity: Number of additional replacement units (a whole number, 0 or more).
        replacement_cost_per_unit: Incremental cash cost of one replacement unit (CAD).
        shipping_cost_per_unit: Cost of shipping one replacement unit (CAD).

    Returns:
        The total additional expense in CAD, rounded to cents.

    Raises:
        ValueError: If any input is negative or not finite, or quantity isn't a whole number.
    """
    # Negative quantities or costs would turn an expense into income, so they're refused.
    if not math.isfinite(quantity) or quantity < 0 or quantity != int(quantity):
        raise ValueError(f"Quantity must be a whole number of 0 or more, got {quantity!r}")
    for name, cost in (
        ("Replacement cost per unit", replacement_cost_per_unit),
        ("Shipping cost per unit", shipping_cost_per_unit),
    ):
        if not math.isfinite(cost) or cost < 0:
            raise ValueError(f"{name} must be a finite number of 0 or more, got {cost!r}")

    return round_to_cents(int(quantity) * (replacement_cost_per_unit + shipping_cost_per_unit))


def apply_scenario_expense(
    baseline: pd.DataFrame, additional_expense: float, payment_day: int = SCENARIO_PAYMENT_DAY
) -> pd.DataFrame:
    """Return a new projection with an extra one-off expense paid on ``payment_day``.

    The expense is added to that day's outflows. Because it's paid once, it
    lowers the balance on that day *and every day after*. Earlier days are
    unchanged.

    The baseline is copied first and never modified, so the app can show the
    baseline and the scenario side by side. An expense of 0 gives a table
    identical to the baseline.

    Args:
        baseline: The table returned by ``build_baseline_projection``.
        additional_expense: Extra cash paid out, in CAD (0 or more).
        payment_day: The day the expense is paid (1-30). Defaults to Day 7.

    Returns:
        A new projection table with the same columns as the baseline.

    Raises:
        ValueError: If the expense is negative or not finite, or payment_day is outside the window.
    """
    if not math.isfinite(additional_expense) or additional_expense < 0:
        raise ValueError(
            f"Additional expense must be a finite number of 0 or more, got {additional_expense!r}"
        )
    if not 1 <= payment_day <= len(baseline):
        raise ValueError(f"Payment day must be between 1 and {len(baseline)}, got {payment_day!r}")

    scenario = baseline.copy()  # a separate copy, so the baseline stays untouched
    expense = round_to_cents(additional_expense)

    is_payment_day = scenario["day"] == payment_day
    from_payment_day_on = scenario["day"] >= payment_day

    scenario.loc[is_payment_day, "outflows"] += expense
    scenario.loc[is_payment_day, "net_change"] -= expense
    # A one-off payment lowers every balance from that day onward by the same amount.
    scenario.loc[from_payment_day_on, "balance"] -= expense

    for column in ("outflows", "net_change", "balance"):
        scenario[column] = round_to_cents(scenario[column])
    return scenario


def split_units_into_batches(quantity: int) -> list[int]:
    """Split replacement units as evenly as possible across the payment batches.

    Any remainder goes to the earliest batches, e.g. 40 -> [14, 13, 13] and
    2 -> [1, 1, 0]. The result always sums to ``quantity``.
    """
    base_units, remainder = divmod(int(quantity), len(SCENARIO_PAYMENT_DAYS))
    batch_count = len(SCENARIO_PAYMENT_DAYS)
    return [base_units + (1 if batch < remainder else 0) for batch in range(batch_count)]


def scenario_payment_schedule(
    quantity: int, replacement_cost_per_unit: float, shipping_cost_per_unit: float
) -> list[tuple[int, int, float]]:
    """Return the scenario's payments as (day, units, expense), one per non-empty batch.

    Each batch costs its units × (replacement cost + shipping cost). The last
    batch takes the total minus the earlier batches, so the batches always
    add up to exactly the single-payment total, to the cent, even when the
    unit costs have more than two decimals. Batches with 0 units are left out,
    so 0 units gives an empty schedule.

    Raises:
        ValueError: If any input is invalid (see ``calculate_additional_replacement_expense``).
    """
    total_expense = calculate_additional_replacement_expense(
        quantity, replacement_cost_per_unit, shipping_cost_per_unit
    )
    batches = [
        (day, units)
        for day, units in zip(SCENARIO_PAYMENT_DAYS, split_units_into_batches(quantity))
        if units > 0
    ]
    payments: list[tuple[int, int, float]] = []
    paid_so_far = 0.0
    for index, (day, units) in enumerate(batches):
        if index == len(batches) - 1:
            expense = round_to_cents(total_expense - paid_so_far)  # absorbs any rounding difference
        else:
            expense = calculate_additional_replacement_expense(
                units, replacement_cost_per_unit, shipping_cost_per_unit
            )
        paid_so_far = round_to_cents(paid_so_far + expense)
        payments.append((day, units, expense))
    return payments


def apply_scenario_payments(
    baseline: pd.DataFrame, payments: list[tuple[int, int, float]]
) -> pd.DataFrame:
    """Return a new projection with each scheduled payment applied on its own day.

    Reuses ``apply_scenario_expense`` once per payment. Each call works on a
    copy, so the baseline is never changed, and each batch has its own day,
    so no expense is counted twice. An empty schedule returns a copy of the baseline.
    """
    scenario = baseline.copy()
    for day, _units, expense in payments:
        scenario = apply_scenario_expense(scenario, expense, payment_day=day)
    return scenario


def summarize_overdue_expected(transactions: pd.DataFrame, reporting_date: date) -> OverdueSummary:
    """Summarize expected transactions dated on or before the reporting date.

    Approved rule: these are excluded from both the current balance and the
    projection. The user sees their count, inflows and outflows separately,
    so the exclusion is visible and can be followed up.
    """
    overdue = transactions[
        (transactions["status"] == "expected")
        & (transactions["date"] <= pd.Timestamp(reporting_date))
    ]
    return OverdueSummary(
        count=len(overdue),
        total_inflows=round_to_cents(overdue.loc[overdue["direction"] == "inflow", "amount"].sum()),
        total_outflows=round_to_cents(
            overdue.loc[overdue["direction"] == "outflow", "amount"].sum()
        ),
    )


def detect_cash_shortage(projection: pd.DataFrame) -> ShortageAlert:
    """Check a projection (baseline or scenario) for days with negative cash.

    A shortage means a balance *strictly below* zero. A balance of exactly
    0.00 means the business has run out of cash but isn't overdrawn, so it's
    not a shortage (approved rule). Balances are already rounded to cents,
    so this comparison is exact.

    Returns:
        A ``ShortageAlert`` with the first shortage date (if any) and the
        lowest balance with the first day it occurs.
    """
    balances = projection["balance"]
    shortage_days = projection[balances < 0]

    # idxmin() returns the first row holding the minimum, so ties go to the earliest day.
    lowest_row = projection.loc[balances.idxmin()]

    return ShortageAlert(
        has_shortage=not shortage_days.empty,
        first_shortage_date=(
            None if shortage_days.empty else shortage_days["date"].iloc[0].date()
        ),
        minimum_balance=float(lowest_row["balance"]),
        minimum_balance_date=lowest_row["date"].date(),
    )
