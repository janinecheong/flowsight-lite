"""Tests for src/analytics.py: historical KPIs, reporting-date boundaries and CAD formatting.

Expected values are worked out by hand from the small fixture below (see the
comments next to each row) rather than recalculated with the code under test.
The fixture goes through the real CSV loader, so the data has exactly the
types the app will use.
"""

from __future__ import annotations

import io
from datetime import date

import pandas as pd
import pytest

from src.analytics import (
    CashSummary,
    actual_transactions_through,
    calculate_cash_summary,
    calculate_key_costs,
    calculate_warranty_cost_per_customer,
    costs_by_category,
    count_actual_transactions_after,
    format_cad,
)
from src.data_loader import (
    SAMPLE_OPENING_BALANCE,
    SAMPLE_REPORTING_DATE,
    load_sample_data,
    load_transactions,
)

HEADER = "transaction_id,date,customer_id,batch_id,category,direction,amount,status"
REPORTING_DATE = date(2026, 11, 30)
OPENING_BALANCE = 10_000.00

# Hand-checked fixture. With a reporting date of 2026-11-30:
#   inflows  = 1000 + 500 + 25.50 + 80               = 1,605.50
#   outflows = 100 + 200 + 150 + 50.25 + 300 + 75    =   875.25
#   net      = 1,605.50 - 875.25                     =   730.25
#   balance  = 10,000 + 730.25                       = 10,730.25
#   customers in actual history: C1, C2, C3, C4      = 4
#   warranty = 200 + 150 = 350 -> 350 / 4            =    87.50
FIXTURE_ROWS = [
    "A01,2026-11-01,C1,B1,sales,inflow,1000,actual",
    "A02,2026-11-05,C2,B1,sales,inflow,500,actual",
    "A03,2026-11-10,C1,B1,refunds,outflow,100,actual",
    "A04,2026-11-12,C3,B2,warranty_replacements,outflow,200,actual",
    "A05,2026-11-15,C2,B2,warranty_replacements,outflow,150,actual",
    "A06,2026-11-20,,,shipping,outflow,50.25,actual",
    "A07,2026-11-25,,,supplier_payments,outflow,300,actual",
    "A08,2026-11-28,,,support_costs,outflow,75,actual",
    "A09,2026-11-29,,,carrier_claim_reimbursements,inflow,25.50,actual",
    "A10,2026-11-30,C4,,sales,inflow,80,actual",  # on the reporting date: included
    # Actual but dated after the reporting date: excluded everywhere.
    "F01,2026-12-01,C5,,sales,inflow,9999,actual",
    "F02,2026-12-02,C6,B2,warranty_replacements,outflow,777,actual",
    # Expected rows are forecasts, never history, even when dated in the past.
    "E01,2026-11-15,C7,,sales,inflow,4444,expected",
    "E02,2026-12-10,,,supplier_payments,outflow,3333,expected",
]


def load_rows(*rows: str) -> pd.DataFrame:
    """Build a validated transaction table from CSV rows, failing loudly if a row is invalid."""
    result = load_transactions(io.StringIO("\n".join([HEADER, *rows]) + "\n"))
    assert result.is_valid, result.errors
    return result.data


@pytest.fixture
def transactions() -> pd.DataFrame:
    return load_rows(*FIXTURE_ROWS)


# --- Historical scope ---------------------------------------------------------


def test_history_includes_only_actuals_on_or_before_reporting_date(transactions):
    # The historical scope is A01-A10. Later actuals (F*) and all expected rows (E*) are left out.
    history = actual_transactions_through(transactions, REPORTING_DATE)
    assert sorted(history["transaction_id"]) == [f"A{n:02d}" for n in range(1, 11)]


def test_reporting_date_itself_is_included(transactions):
    # A10 is dated exactly on the reporting date and counts as having happened.
    history = actual_transactions_through(transactions, REPORTING_DATE)
    assert "A10" in history["transaction_id"].tolist()


def test_actuals_after_reporting_date_are_counted_for_disclosure(transactions):
    # F01 and F02 are left out of KPIs, and the app reports how many were excluded.
    assert count_actual_transactions_after(transactions, REPORTING_DATE) == 2


def test_input_table_is_not_modified(transactions):
    # KPI functions must never change the user's data, because other parts of the app reuse it.
    original = transactions.copy()
    calculate_cash_summary(transactions, OPENING_BALANCE, REPORTING_DATE)
    costs_by_category(transactions, REPORTING_DATE)
    pd.testing.assert_frame_equal(transactions, original)


# --- Cash summary ---------------------------------------------------------------


def test_cash_summary_matches_hand_calculation(transactions):
    summary = calculate_cash_summary(transactions, OPENING_BALANCE, REPORTING_DATE)
    assert summary == CashSummary(
        total_inflows=1605.50,
        total_outflows=875.25,
        net_cash_flow=730.25,
        current_balance=10730.25,
    )


def test_moving_reporting_date_back_one_day_excludes_that_days_transactions(transactions):
    # On 2026-11-29, A10 (+80) hasn't happened yet: inflows 1,605.50 - 80 = 1,525.50.
    summary = calculate_cash_summary(transactions, OPENING_BALANCE, date(2026, 11, 29))
    assert summary.total_inflows == 1525.50
    assert summary.current_balance == 10650.25


def test_reporting_date_before_any_transaction_leaves_opening_balance_unchanged(transactions):
    summary = calculate_cash_summary(transactions, OPENING_BALANCE, date(2026, 1, 1))
    assert summary == CashSummary(0.0, 0.0, 0.0, OPENING_BALANCE)


def test_negative_opening_balance_is_allowed(transactions):
    # An overdraft is a real starting position, not invalid input: -1,000 + 730.25 = -269.75.
    summary = calculate_cash_summary(transactions, -1000.00, REPORTING_DATE)
    assert summary.current_balance == -269.75


def test_balance_that_should_be_zero_is_exactly_zero():
    # Without cent rounding, 0.30 - 0.10 - 0.20 in floating point is -2.8e-17,
    # a tiny negative that could be mistaken for a cash shortage.
    data = load_rows(
        "T1,2026-11-01,,,shipping,outflow,0.10,actual",
        "T2,2026-11-02,,,shipping,outflow,0.20,actual",
    )
    summary = calculate_cash_summary(data, 0.30, REPORTING_DATE)
    assert summary.current_balance == 0.0


@pytest.mark.parametrize("bad_opening_balance", [float("nan"), float("inf")])
def test_non_finite_opening_balance_is_rejected(transactions, bad_opening_balance):
    with pytest.raises(ValueError):
        calculate_cash_summary(transactions, bad_opening_balance, REPORTING_DATE)


# --- Key costs ------------------------------------------------------------------


def test_key_costs_match_hand_calculation(transactions):
    # Refunds: A03 = 100. Warranty: A04 + A05 = 350 (F02 is excluded). Shipping: A06 = 50.25.
    assert calculate_key_costs(transactions, REPORTING_DATE) == {
        "refunds": 100.00,
        "warranty_replacements": 350.00,
        "shipping": 50.25,
    }


def test_key_costs_show_zero_for_categories_with_no_transactions():
    # Every tile must always have a value, even when a category never occurs.
    data = load_rows("T1,2026-11-01,C1,,sales,inflow,10,actual")
    assert calculate_key_costs(data, REPORTING_DATE) == {
        "refunds": 0.0,
        "warranty_replacements": 0.0,
        "shipping": 0.0,
    }


# --- Warranty cost per customer -----------------------------------------------


def test_warranty_cost_per_customer_matches_hand_calculation(transactions):
    # 350 / 4 customers (C1-C4). C5 and C6 are only in later actuals and C7
    # only in an expected row, so none of them is counted.
    assert calculate_warranty_cost_per_customer(transactions, REPORTING_DATE) == 87.50


def test_warranty_denominator_counts_customers_from_all_categories():
    # C1 only bought something and C2 only had a warranty claim. Both count:
    # 90 / 2 = 45. A customer who appears several times is counted once.
    data = load_rows(
        "T1,2026-11-01,C1,,sales,inflow,500,actual",
        "T2,2026-11-02,C1,,refunds,outflow,20,actual",
        "T3,2026-11-03,C2,,warranty_replacements,outflow,90,actual",
    )
    assert calculate_warranty_cost_per_customer(data, REPORTING_DATE) == 45.00


def test_blank_customer_ids_are_not_counted_as_customers():
    # Shipping and supplier rows without a customer_id don't add to the
    # denominator: 100 / 1 customer = 100.
    data = load_rows(
        "T1,2026-11-01,C1,,warranty_replacements,outflow,100,actual",
        "T2,2026-11-02,,,shipping,outflow,40,actual",
        "T3,2026-11-03,,,supplier_payments,outflow,60,actual",
    )
    assert calculate_warranty_cost_per_customer(data, REPORTING_DATE) == 100.00


def test_warranty_cost_per_customer_is_rounded_to_cents():
    # 100 / 3 = 33.333... -> 33.33
    data = load_rows(
        "T1,2026-11-01,C1,,warranty_replacements,outflow,100,actual",
        "T2,2026-11-02,C2,,sales,inflow,10,actual",
        "T3,2026-11-03,C3,,sales,inflow,10,actual",
    )
    assert calculate_warranty_cost_per_customer(data, REPORTING_DATE) == 33.33


def test_warranty_cost_is_zero_when_customers_exist_but_no_warranty_claims():
    # 0 / 1 is a real answer (zero cost), unlike 0 / 0.
    data = load_rows("T1,2026-11-01,C1,,sales,inflow,10,actual")
    assert calculate_warranty_cost_per_customer(data, REPORTING_DATE) == 0.0


def test_warranty_cost_is_none_when_there_are_no_customers():
    # No customers means a zero denominator. Return None ("N/A") rather than
    # crashing or showing a misleading 0.
    data = load_rows("T1,2026-11-01,,,shipping,outflow,10,actual")
    assert calculate_warranty_cost_per_customer(data, REPORTING_DATE) is None


def test_warranty_cost_is_none_when_reporting_date_precedes_all_data(transactions):
    assert calculate_warranty_cost_per_customer(transactions, date(2026, 1, 1)) is None


# --- Costs by category ----------------------------------------------------------


def test_costs_by_category_lists_every_outflow_largest_first(transactions):
    # warranty 350 > supplier 300 > refunds 100 > support 75 > shipping 50.25
    result = costs_by_category(transactions, REPORTING_DATE)

    assert list(result.columns) == ["category", "amount"]
    assert list(zip(result["category"], result["amount"])) == [
        ("warranty_replacements", 350.00),
        ("supplier_payments", 300.00),
        ("refunds", 100.00),
        ("support_costs", 75.00),
        ("shipping", 50.25),
    ]


def test_costs_by_category_keeps_empty_categories_as_zero_in_stable_order():
    # Categories with no spending stay on the chart at 0, sorted alphabetically
    # after the non-zero ones, so the chart layout doesn't jump between reporting dates.
    data = load_rows("T1,2026-11-01,,,shipping,outflow,40,actual")
    result = costs_by_category(data, REPORTING_DATE)

    assert result["category"].tolist() == [
        "shipping",
        "refunds",
        "supplier_payments",
        "support_costs",
        "warranty_replacements",
    ]
    assert result["amount"].tolist() == [40.0, 0.0, 0.0, 0.0, 0.0]


def test_costs_by_category_excludes_inflows(transactions):
    result = costs_by_category(transactions, REPORTING_DATE)
    assert "sales" not in result["category"].tolist()
    assert "carrier_claim_reimbursements" not in result["category"].tolist()


# --- Bundled sample dataset ---------------------------------------------------------
# Expected figures were calculated independently with Python's csv module and
# Decimal arithmetic (no pandas, no FlowSight code). Sample reporting date
# 2026-11-30, opening balance CA$40,000.


def test_sample_dataset_cash_summary_matches_independent_calculation():
    # 40,000 + 56,216.35 - 86,385.79 = 9,830.56
    data = load_sample_data().data
    summary = calculate_cash_summary(data, SAMPLE_OPENING_BALANCE, SAMPLE_REPORTING_DATE)

    assert summary == CashSummary(
        total_inflows=56216.35,
        total_outflows=86385.79,
        net_cash_flow=-30169.44,
        current_balance=9830.56,
    )
    assert count_actual_transactions_after(data, SAMPLE_REPORTING_DATE) == 0


def test_sample_dataset_operational_costs_match_independent_calculation():
    data = load_sample_data().data

    assert calculate_key_costs(data, SAMPLE_REPORTING_DATE) == {
        "refunds": 2592.00,
        "warranty_replacements": 2966.55,
        "shipping": 10677.24,
    }
    # 2,966.55 / 60 unique customers = 49.4425 -> 49.44
    assert calculate_warranty_cost_per_customer(data, SAMPLE_REPORTING_DATE) == 49.44
    costs = costs_by_category(data, SAMPLE_REPORTING_DATE)
    assert list(zip(costs["category"], costs["amount"])) == [
        ("supplier_payments", 55450.00),
        ("support_costs", 14700.00),
        ("shipping", 10677.24),
        ("warranty_replacements", 2966.55),
        ("refunds", 2592.00),
    ]


# --- CAD formatting -------------------------------------------------------------


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        (12345.678, "CA$12,345.68"),
        (1_000_000, "CA$1,000,000.00"),
        (0, "CA$0.00"),
        (-1200, "-CA$1,200.00"),
        (-0.001, "CA$0.00"),  # rounds to zero, so it must not show as a negative deficit
        (2.675, "CA$2.68"),  # same half-up rule as the stored amounts
    ],
)
def test_format_cad(amount, expected):
    assert format_cad(amount) == expected
