"""Historical financial and operational KPIs for FlowSight Lite.

Every function here looks backward from the user's reporting date. It uses
only transactions that have *actually happened* (``status == "actual"``) on or
before that date. Planned future transactions belong to ``forecast.py``.

All inputs are transaction tables already validated by ``data_loader``. All
money results are rounded to cents with the shared ``round_to_cents`` helper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import pandas as pd

from src.data_loader import CATEGORY_DIRECTIONS, round_to_cents

# The three customer-driven costs the dashboard highlights as headline tiles.
KEY_COST_CATEGORIES: list[str] = ["refunds", "warranty_replacements", "shipping"]

# Every outflow category, taken from the data model so the list can't drift
# out of step with validation.
OUTFLOW_CATEGORIES: list[str] = [
    category for category, direction in CATEGORY_DIRECTIONS.items() if direction == "outflow"
]


@dataclass(frozen=True)
class CashSummary:
    """Headline cash position as of the reporting date (all values in CAD).

    Attributes:
        total_inflows: Money received from actual transactions.
        total_outflows: Money paid out in actual transactions, as a positive number.
        net_cash_flow: total_inflows minus total_outflows.
        current_balance: opening balance plus net_cash_flow.
    """

    total_inflows: float
    total_outflows: float
    net_cash_flow: float
    current_balance: float


def actual_transactions_through(transactions: pd.DataFrame, reporting_date: date) -> pd.DataFrame:
    """Return the historical scope: actual transactions dated on or before the reporting date.

    The reporting date itself is *included*: a payment made on that day is
    already part of the current balance.

    Args:
        transactions: Validated transaction table.
        reporting_date: The "as of" date chosen by the user.

    Returns:
        A filtered copy. The input table is never modified.
    """
    is_actual = transactions["status"] == "actual"
    is_on_or_before = transactions["date"] <= pd.Timestamp(reporting_date)
    return transactions[is_actual & is_on_or_before].copy()


def count_actual_transactions_after(transactions: pd.DataFrame, reporting_date: date) -> int:
    """Count actual transactions dated after the reporting date.

    These are left out of every KPI because they haven't happened yet as of
    the chosen date. The app shows this count, so the exclusion is never silent.
    """
    is_actual = transactions["status"] == "actual"
    is_after = transactions["date"] > pd.Timestamp(reporting_date)
    return int((is_actual & is_after).sum())


def calculate_cash_summary(
    transactions: pd.DataFrame, opening_balance: float, reporting_date: date
) -> CashSummary:
    """Calculate inflows, outflows, net cash flow and the current cash balance.

    Business rule: the opening balance is the cash held *before* the earliest
    transaction in the dataset, so
    current balance = opening balance + inflows - outflows (actuals through the reporting date).

    Args:
        transactions: Validated transaction table.
        opening_balance: Starting cash supplied by the user, in CAD. It may be
            negative (an overdraft), but must be a finite number.
        reporting_date: The "as of" date chosen by the user.

    Returns:
        A ``CashSummary`` with every value rounded to cents.

    Raises:
        ValueError: If ``opening_balance`` is NaN or infinite.
    """
    if not math.isfinite(opening_balance):
        raise ValueError(f"Opening balance must be a finite number, got {opening_balance!r}")

    history = actual_transactions_through(transactions, reporting_date)

    # Amounts are always stored as positive numbers. The direction column
    # decides whether each one adds to cash or takes cash away.
    total_inflows = round_to_cents(history.loc[history["direction"] == "inflow", "amount"].sum())
    total_outflows = round_to_cents(history.loc[history["direction"] == "outflow", "amount"].sum())
    net_cash_flow = round_to_cents(total_inflows - total_outflows)
    current_balance = round_to_cents(opening_balance + net_cash_flow)

    return CashSummary(
        total_inflows=total_inflows,
        total_outflows=total_outflows,
        net_cash_flow=net_cash_flow,
        current_balance=current_balance,
    )


def calculate_key_costs(transactions: pd.DataFrame, reporting_date: date) -> dict[str, float]:
    """Total the headline customer-driven costs: refunds, warranty replacements and shipping.

    Returns:
        A dict keyed by category name, in the order of ``KEY_COST_CATEGORIES``.
        A category with no transactions shows 0.0 rather than being missing,
        so the dashboard can always display all three tiles.
    """
    history = actual_transactions_through(transactions, reporting_date)
    totals_by_category = history.groupby("category")["amount"].sum()
    return {
        category: round_to_cents(totals_by_category.get(category, 0.0))
        for category in KEY_COST_CATEGORIES
    }


def calculate_warranty_cost_per_customer(
    transactions: pd.DataFrame, reporting_date: date
) -> float | None:
    """Average warranty replacement cost per unique customer seen in actual transactions.

    Approved definition:
        actual warranty replacement costs through the reporting date
        ÷ number of unique, non-empty customer_ids in *all* actual transactions
          through the reporting date (any category, not only warranty).

    The denominator counts only customers who appear in the data, not the
    company's whole customer base. The dashboard label must say so.

    Returns:
        The average rounded to cents, or ``None`` when no customers appear.
        Dividing by zero has no meaningful answer, so the UI shows "N/A"
        instead of a misleading 0.
    """
    history = actual_transactions_through(transactions, reporting_date)

    # Blank IDs ("") belong to general business costs such as shipping or
    # supplier payments. They aren't customers, so they aren't counted.
    customer_ids = history.loc[history["customer_id"] != "", "customer_id"]
    unique_customer_count = customer_ids.nunique()
    if unique_customer_count == 0:
        return None

    warranty_total = history.loc[history["category"] == "warranty_replacements", "amount"].sum()
    return round_to_cents(warranty_total / unique_customer_count)


def costs_by_category(transactions: pd.DataFrame, reporting_date: date) -> pd.DataFrame:
    """Total actual spending per outflow category, for the operational cost chart.

    Every outflow category is listed, including any with no spending (shown as
    0.0), so the chart keeps the same categories whatever reporting date is chosen.

    Returns:
        A DataFrame with columns ``category`` and ``amount``, largest cost
        first. Ties are ordered alphabetically, so the order is always the same.
    """
    history = actual_transactions_through(transactions, reporting_date)
    outflows = history[history["direction"] == "outflow"]

    totals = (
        outflows.groupby("category")["amount"]
        .sum()
        .reindex(OUTFLOW_CATEGORIES, fill_value=0.0)  # add categories with no rows as 0.0
        .rename_axis("category")
        .reset_index(name="amount")
    )
    totals["amount"] = round_to_cents(totals["amount"])
    return totals.sort_values(["amount", "category"], ascending=[False, True]).reset_index(
        drop=True
    )


def format_cad(amount: float) -> str:
    """Format a number as Canadian dollars for display, e.g. ``CA$12,345.67``.

    Negative amounts put the minus sign before the currency symbol
    (``-CA$1,200.00``), the usual way to write a deficit. The value is
    rounded to cents first, so a tiny negative like -0.001 shows as ``CA$0.00``
    rather than ``-CA$0.00``.
    """
    rounded = round_to_cents(amount)
    sign = "-" if rounded < 0 else ""
    return f"{sign}CA${abs(rounded):,.2f}"
