"""Tests for src/forecast.py: 30-day projection, overdue summary, scenario and shortage alerts.

Expected balances are worked out by hand from the fixture below (see the
day-by-day table in the comment) rather than recalculated with the code under test.
"""

from __future__ import annotations

import io
from datetime import date

import pandas as pd
import pytest

from src.analytics import calculate_cash_summary
from src.data_loader import (
    SAMPLE_OPENING_BALANCE,
    SAMPLE_REPORTING_DATE,
    load_sample_data,
    load_transactions,
)
from src.forecast import (
    DEFAULT_REPLACEMENT_COST_PER_UNIT,
    DEFAULT_SCENARIO_QUANTITY,
    DEFAULT_SHIPPING_COST_PER_UNIT,
    PROJECTION_COLUMNS,
    PROJECTION_DAYS,
    OverdueSummary,
    ShortageAlert,
    apply_scenario_expense,
    apply_scenario_payments,
    build_baseline_projection,
    calculate_additional_replacement_expense,
    detect_cash_shortage,
    scenario_payment_schedule,
    split_units_into_batches,
    summarize_overdue_expected,
)

HEADER = "transaction_id,date,customer_id,batch_id,category,direction,amount,status"
REPORTING_DATE = date(2026, 11, 30)  # Day 1 = 2026-12-01, Day 30 = 2026-12-30

# Hand-checked fixture. Only expected rows from 2026-12-01 to 2026-12-30 move cash.
# Starting from a current balance of 1,000:
#   Day  1 (12-01): +100           -> 1,100
#   Day  3 (12-03): -250 - 50      ->   800   (two transactions on one day)
#   Day 10 (12-10): -900           ->  -100   (first shortage)
#   Day 30 (12-30): +300           ->   200
# All other days carry the previous balance forward.
FIXTURE_ROWS = [
    "O1,2026-11-30,C1,,sales,inflow,500,expected",  # on the reporting date -> overdue
    "O2,2026-11-20,,,supplier_payments,outflow,200,expected",  # before it -> overdue
    "E1,2026-12-01,C2,,sales,inflow,100,expected",  # Day 1
    "E2,2026-12-03,,,shipping,outflow,250,expected",  # Day 3
    "E3,2026-12-03,,,support_costs,outflow,50,expected",  # Day 3, same day
    "E4,2026-12-10,,,supplier_payments,outflow,900,expected",  # Day 10
    "E5,2026-12-30,C3,,sales,inflow,300,expected",  # Day 30 (last day, included)
    "E6,2026-12-31,,,supplier_payments,outflow,5000,expected",  # Day 31 -> outside window
    "A1,2026-12-05,C4,,sales,inflow,7777,actual",  # actual rows are never forecast
]


def load_rows(*rows: str) -> pd.DataFrame:
    """Build a validated transaction table from CSV rows, failing loudly if a row is invalid."""
    result = load_transactions(io.StringIO("\n".join([HEADER, *rows]) + "\n"))
    assert result.is_valid, result.errors
    return result.data


def expected_balances(changes: dict[int, float], start: float) -> list[float]:
    """Spell out the hand-calculated balance for each of the 30 days from a few known changes."""
    balances, balance = [], start
    for day in range(1, PROJECTION_DAYS + 1):
        balance += changes.get(day, 0.0)
        balances.append(round(balance, 2))
    return balances


@pytest.fixture
def transactions() -> pd.DataFrame:
    return load_rows(*FIXTURE_ROWS)


@pytest.fixture
def baseline(transactions) -> pd.DataFrame:
    return build_baseline_projection(transactions, 1000.00, REPORTING_DATE)


# --- Projection structure and date boundaries ------------------------------------


def test_projection_has_exactly_30_consecutive_days_starting_after_reporting_date(baseline):
    # Day 1 is the day after the reporting date. Nothing is skipped or repeated.
    assert list(baseline.columns) == PROJECTION_COLUMNS
    assert len(baseline) == 30
    assert baseline["day"].tolist() == list(range(1, 31))
    assert baseline["date"].iloc[0] == pd.Timestamp("2026-12-01")
    assert baseline["date"].iloc[-1] == pd.Timestamp("2026-12-30")
    assert (baseline["date"].diff().dropna() == pd.Timedelta(days=1)).all()


def test_daily_balances_match_hand_calculation(baseline):
    assert baseline["balance"].tolist() == expected_balances(
        {1: 100, 3: -300, 10: -900, 30: 300}, start=1000
    )


def test_same_day_transactions_are_added_together(baseline):
    # Day 3 has shipping 250 and support 50: outflows 300, net change -300.
    day_3 = baseline[baseline["day"] == 3].iloc[0]
    assert (day_3["inflows"], day_3["outflows"], day_3["net_change"]) == (0.0, 300.0, -300.0)


def test_days_without_transactions_carry_the_balance_forward(baseline):
    # Nothing happens on days 4-9, so they all keep Day 3's balance of 800.
    days_4_to_9 = baseline[baseline["day"].between(4, 9)]
    assert days_4_to_9["balance"].tolist() == [800.0] * 6
    assert days_4_to_9["net_change"].tolist() == [0.0] * 6


def test_day_30_is_included_and_day_31_is_excluded(baseline):
    # E5 (+300 on Day 30) counts. E6 (-5,000 on Day 31) does not.
    assert baseline["balance"].iloc[-1] == 200.0
    assert baseline["outflows"].sum() == 1200.0  # 250 + 50 + 900, without E6's 5,000


def test_actual_and_overdue_rows_do_not_move_projected_cash(baseline):
    # Total projected inflows are E1 + E5 only: A1 (actual 7,777) and O1 (overdue 500) are ignored.
    assert baseline["inflows"].sum() == 400.0


def test_projection_window_crosses_a_year_end():
    # Reporting date 2026-12-20: Day 30 is 2027-01-19, so a row on 2027-01-20 is outside.
    data = load_rows(
        "Y1,2027-01-19,,,support_costs,outflow,10,expected",
        "Y2,2027-01-20,,,support_costs,outflow,99,expected",
    )
    projection = build_baseline_projection(data, 50.0, date(2026, 12, 20))

    assert projection["date"].iloc[-1] == pd.Timestamp("2027-01-19")
    assert projection["balance"].iloc[-1] == 40.0


def test_no_expected_transactions_gives_a_flat_projection():
    data = load_rows("A1,2026-11-01,C1,,sales,inflow,10,actual")
    projection = build_baseline_projection(data, 2500.0, REPORTING_DATE)
    assert projection["balance"].tolist() == [2500.0] * 30


def test_non_finite_current_balance_is_rejected(transactions):
    with pytest.raises(ValueError):
        build_baseline_projection(transactions, float("nan"), REPORTING_DATE)


# --- Overdue expected transactions --------------------------------------------------


def test_overdue_expected_rows_are_summarized_separately(transactions):
    # O1 (inflow 500, dated on the reporting date) and O2 (outflow 200, before it).
    assert summarize_overdue_expected(transactions, REPORTING_DATE) == OverdueSummary(
        count=2, total_inflows=500.0, total_outflows=200.0
    )


def test_no_overdue_rows_gives_zero_summary(transactions):
    # Moved back before both rows, nothing is overdue yet.
    assert summarize_overdue_expected(transactions, date(2026, 11, 19)) == OverdueSummary(
        count=0, total_inflows=0.0, total_outflows=0.0
    )


# --- Shortage detection -----------------------------------------------------------


def test_shortage_reports_first_date_and_minimum_balance(baseline):
    # The balance first drops below zero on Day 10 (-100), which is also the lowest point.
    assert detect_cash_shortage(baseline) == ShortageAlert(
        has_shortage=True,
        first_shortage_date=date(2026, 12, 10),
        minimum_balance=-100.0,
        minimum_balance_date=date(2026, 12, 10),
    )


def test_balance_of_exactly_zero_is_not_a_shortage(transactions):
    # Starting at 1,100 instead of 1,000, the Day 10 low is exactly 0.00.
    # Approved rule: zero cash is not a shortage.
    projection = build_baseline_projection(transactions, 1100.00, REPORTING_DATE)
    alert = detect_cash_shortage(projection)

    assert alert.has_shortage is False
    assert alert.first_shortage_date is None
    assert alert.minimum_balance == 0.0
    assert alert.minimum_balance_date == date(2026, 12, 10)


def test_one_cent_below_zero_is_a_shortage(transactions):
    projection = build_baseline_projection(transactions, 1099.99, REPORTING_DATE)
    alert = detect_cash_shortage(projection)
    assert alert.has_shortage is True
    assert alert.minimum_balance == -0.01


def test_floating_point_noise_does_not_create_a_false_shortage():
    # 0.30 - 0.10 - 0.20 is -2.8e-17 in plain floating point. With cent
    # rounding the Day 2 balance is exactly 0.0, so no shortage is reported.
    data = load_rows(
        "F1,2026-12-01,,,shipping,outflow,0.10,expected",
        "F2,2026-12-02,,,shipping,outflow,0.20,expected",
    )
    projection = build_baseline_projection(data, 0.30, REPORTING_DATE)

    assert projection["balance"].iloc[1] == 0.0
    assert detect_cash_shortage(projection).has_shortage is False


def test_negative_current_balance_is_a_shortage_from_day_1():
    # Already overdrawn with nothing scheduled: every projected day is below zero.
    data = load_rows("A1,2026-11-01,C1,,sales,inflow,10,actual")
    projection = build_baseline_projection(data, -50.0, REPORTING_DATE)
    alert = detect_cash_shortage(projection)

    assert alert.first_shortage_date == date(2026, 12, 1)
    assert alert.minimum_balance == -50.0
    assert alert.minimum_balance_date == date(2026, 12, 1)  # ties go to the earliest day


# --- Scenario expense formula -------------------------------------------------------


@pytest.mark.parametrize(
    ("quantity", "unit_cost", "shipping", "expected"),
    [
        (25, 180.0, 25.0, 5125.00),  # 25 × (180 + 25), the demo scenario
        (2, 180.0, 25.0, 410.00),  # 2 × 205
        (0, 180.0, 25.0, 0.00),  # no extra replacements, no extra cost
        (10, 0.0, 12.5, 125.00),  # shipping only
        (3, 0.10, 0.20, 0.90),  # 3 × 0.3 is 0.8999999999999999 without rounding
    ],
)
def test_additional_replacement_expense(quantity, unit_cost, shipping, expected):
    assert calculate_additional_replacement_expense(quantity, unit_cost, shipping) == expected


@pytest.mark.parametrize(
    ("quantity", "unit_cost", "shipping"),
    [
        (-1, 180.0, 25.0),  # negative quantity
        (2.5, 180.0, 25.0),  # half a replacement unit
        (2, -180.0, 25.0),  # negative cost would turn an expense into income
        (2, 180.0, -25.0),
        (2, float("nan"), 25.0),
        (2, 180.0, float("inf")),
    ],
)
def test_invalid_scenario_inputs_are_rejected(quantity, unit_cost, shipping):
    with pytest.raises(ValueError):
        calculate_additional_replacement_expense(quantity, unit_cost, shipping)


# --- Scenario projection ------------------------------------------------------------


def test_scenario_expense_lowers_balance_from_day_7_onward(baseline):
    # 410 paid on Day 7 (2026-12-07): days 1-6 unchanged, every later balance is 410 lower.
    scenario = apply_scenario_expense(baseline, 410.0)

    assert scenario["balance"].tolist() == expected_balances(
        {1: 100, 3: -300, 7: -410, 10: -900, 30: 300}, start=1000
    )
    day_7 = scenario[scenario["day"] == 7].iloc[0]
    assert day_7["date"] == pd.Timestamp("2026-12-07")
    assert (day_7["outflows"], day_7["net_change"]) == (410.0, -410.0)


def test_scenario_only_changes_the_payment_day_flows(baseline):
    # Inflows and other days' outflows stay the same. Only Day 7 gains the extra expense.
    scenario = apply_scenario_expense(baseline, 410.0)
    other_days = scenario["day"] != 7

    pd.testing.assert_series_equal(scenario["inflows"], baseline["inflows"])
    pd.testing.assert_series_equal(
        scenario.loc[other_days, "outflows"], baseline.loc[other_days, "outflows"]
    )


def test_zero_scenario_reproduces_the_baseline_exactly(baseline):
    # Acceptance criterion: zero additional replacements must give the baseline unchanged.
    expense = calculate_additional_replacement_expense(0, 180.0, 25.0)
    pd.testing.assert_frame_equal(apply_scenario_expense(baseline, expense), baseline)


def test_scenario_does_not_modify_the_baseline(baseline):
    # The baseline must stay intact so the app can compare both lines.
    baseline_before = baseline.copy(deep=True)
    scenario = apply_scenario_expense(baseline, 5125.0)

    pd.testing.assert_frame_equal(baseline, baseline_before)
    assert scenario is not baseline


def test_scenario_can_create_a_shortage_the_baseline_does_not_have(transactions):
    # Start 1,100: Day 1 -> 1,200, Day 3 -> 900, Day 10 -> 0 (exactly zero: no shortage).
    # 5 units × (180 + 25) = 1,025 paid on Day 7: 900 - 1,025 = -125, so the
    # first shortage is Day 7. The low point is Day 10: 0 - 1,025 = -1,025.
    baseline = build_baseline_projection(transactions, 1100.00, REPORTING_DATE)
    expense = calculate_additional_replacement_expense(5, 180.0, 25.0)
    scenario = apply_scenario_expense(baseline, expense)

    assert detect_cash_shortage(baseline).has_shortage is False
    assert detect_cash_shortage(scenario) == ShortageAlert(
        has_shortage=True,
        first_shortage_date=date(2026, 12, 7),
        minimum_balance=-1025.0,
        minimum_balance_date=date(2026, 12, 10),
    )


def test_scenario_expense_below_the_day_7_balance_delays_the_shortage(transactions):
    # Same start, 4 units = 820: Day 7 is 900 - 820 = +80 (still positive), and
    # the balance first goes negative on Day 10 (0 - 820 = -820). The alert
    # should name Day 10, not the payment day.
    baseline = build_baseline_projection(transactions, 1100.00, REPORTING_DATE)
    expense = calculate_additional_replacement_expense(4, 180.0, 25.0)
    scenario = apply_scenario_expense(baseline, expense)

    assert scenario.loc[scenario["day"] == 7, "balance"].iloc[0] == 80.0
    assert detect_cash_shortage(scenario).first_shortage_date == date(2026, 12, 10)


def test_custom_payment_day_is_supported(baseline):
    # The default is Day 7, but the function accepts any day in the window.
    scenario = apply_scenario_expense(baseline, 100.0, payment_day=30)
    assert scenario["balance"].iloc[-1] == 100.0  # 200 - 100
    assert scenario["balance"].iloc[-2] == baseline["balance"].iloc[-2]


def test_sample_data_story():
    # R6 acceptance test for the demo story. With the bundled fictional data,
    # the default reporting date and opening balance, and the default scenario:
    #   * the baseline stays positive (low point CA$3,240.96 on Day 10, after
    #     the CA$11,268 batch-D supplier payment),
    #   * 40 replacements × (CA$180 + CA$25) = CA$8,200, paid in three batches
    #     of 14 / 13 / 13 units (CA$2,870 on Day 7, CA$2,665 on Days 14 and 21),
    #     cause a projected shortage. After the first two batches (CA$5,535), a
    #     scheduled outflow on Day 15 (Dec 15) takes the scenario to
    #     5,192.81 - 5,535 = -CA$342.19, the first shortage. The low point is
    #     Day 28 (Dec 28) at 7,089.06 - 8,200 = -CA$1,110.94.
    # Figures were calculated independently with Python's csv module and Decimal.
    data = load_sample_data().data
    summary = calculate_cash_summary(data, SAMPLE_OPENING_BALANCE, SAMPLE_REPORTING_DATE)
    assert summary.current_balance == 9830.56

    baseline = build_baseline_projection(data, summary.current_balance, SAMPLE_REPORTING_DATE)
    baseline_alert = detect_cash_shortage(baseline)
    assert baseline_alert == ShortageAlert(
        has_shortage=False,
        first_shortage_date=None,
        minimum_balance=3240.96,
        minimum_balance_date=date(2026, 12, 10),
    )
    assert baseline_alert.minimum_balance > 0
    assert baseline["balance"].iloc[-1] == 7271.06  # Day 30

    expense = calculate_additional_replacement_expense(
        DEFAULT_SCENARIO_QUANTITY, DEFAULT_REPLACEMENT_COST_PER_UNIT, DEFAULT_SHIPPING_COST_PER_UNIT
    )
    assert expense == 8200.00

    payments = scenario_payment_schedule(
        DEFAULT_SCENARIO_QUANTITY, DEFAULT_REPLACEMENT_COST_PER_UNIT, DEFAULT_SHIPPING_COST_PER_UNIT
    )
    assert payments == [(7, 14, 2870.0), (14, 13, 2665.0), (21, 13, 2665.0)]

    scenario = apply_scenario_payments(baseline, payments)
    scenario_alert = detect_cash_shortage(scenario)
    assert scenario_alert == ShortageAlert(
        has_shortage=True,
        first_shortage_date=date(2026, 12, 15),
        minimum_balance=-1110.94,
        minimum_balance_date=date(2026, 12, 28),
    )
    assert scenario_alert.minimum_balance < 0
    assert scenario["balance"].iloc[-1] == -928.94  # 7,271.06 - 8,200


# --- Three-batch payment timing (Days 7, 14 and 21) -----------------------------------


@pytest.mark.parametrize(
    ("quantity", "expected_batches"),
    [(40, [14, 13, 13]), (25, [9, 8, 8]), (3, [1, 1, 1]), (2, [1, 1, 0]), (0, [0, 0, 0])],
)
def test_units_are_split_evenly_with_the_remainder_first(quantity, expected_batches):
    # Even split across the three batches; leftover units go to the earliest batches.
    assert split_units_into_batches(quantity) == expected_batches
    assert sum(split_units_into_batches(quantity)) == quantity


def test_empty_batches_are_left_out_of_the_schedule():
    # 2 units only fill the Day 7 and Day 14 batches, so there is no Day 21
    # payment at all (not a CA$0 one). 0 units means no payments.
    assert scenario_payment_schedule(2, 180.0, 25.0) == [(7, 1, 205.0), (14, 1, 205.0)]
    assert scenario_payment_schedule(0, 180.0, 25.0) == []


@pytest.mark.parametrize(
    ("quantity", "unit_cost", "shipping"),
    [(40, 180.0, 25.0), (25, 180.0, 25.0), (7, 33.333, 0.0), (10, 0.335, 0.0), (1, 99.99, 0.01)],
)
def test_batches_add_up_to_the_single_payment_total(quantity, unit_cost, shipping):
    # However the units are split, the batches must cost exactly the same as
    # quantity × (cost + shipping), to the cent, even with awkward unit costs.
    payments = scenario_payment_schedule(quantity, unit_cost, shipping)
    total = calculate_additional_replacement_expense(quantity, unit_cost, shipping)
    assert round(sum(expense for _day, _units, expense in payments), 2) == total


def test_each_batch_lowers_the_balance_from_its_own_day(baseline):
    # 5 units × 205 split 2 / 2 / 1 = 410 (Day 7), 410 (Day 14), 205 (Day 21).
    # The gap to the baseline grows in steps: 0 on Days 1-6, 410 on Days 7-13,
    # 820 on Days 14-20 and the full 1,025 from Day 21 on.
    scenario = apply_scenario_payments(baseline, scenario_payment_schedule(5, 180.0, 25.0))

    assert scenario["balance"].tolist() == expected_balances(
        {1: 100, 3: -300, 7: -410, 10: -900, 14: -410, 21: -205, 30: 300}, start=1000
    )
    extra_outflows = (scenario["outflows"] - baseline["outflows"]).round(2)
    assert extra_outflows[extra_outflows > 0].tolist() == [410.0, 410.0, 205.0]
    assert scenario.loc[extra_outflows > 0, "day"].tolist() == [7, 14, 21]
    pd.testing.assert_series_equal(scenario["inflows"], baseline["inflows"])


def test_batch_payments_do_not_modify_the_baseline(baseline):
    # The baseline must stay exactly as it was after the scenario is built.
    baseline_before = baseline.copy(deep=True)
    apply_scenario_payments(baseline, scenario_payment_schedule(40, 180.0, 25.0))
    pd.testing.assert_frame_equal(baseline, baseline_before)


def test_batches_move_the_first_shortage_to_when_cash_actually_runs_out(transactions):
    # Start 1,100: baseline 1,200 (Day 1), 900 (Day 3), exactly 0 on Day 10 (no shortage).
    # 5 units in batches: Day 7 is 900 - 410 = 490 (still positive), so the first
    # shortage is Day 10 (0 - 410 = -410), not Day 7 as with a single payment.
    # The low point is Days 21-29 once all 1,025 is paid: 0 - 1,025 = -1,025.
    baseline = build_baseline_projection(transactions, 1100.00, REPORTING_DATE)
    scenario = apply_scenario_payments(baseline, scenario_payment_schedule(5, 180.0, 25.0))

    assert detect_cash_shortage(scenario) == ShortageAlert(
        has_shortage=True,
        first_shortage_date=date(2026, 12, 10),
        minimum_balance=-1025.0,
        minimum_balance_date=date(2026, 12, 21),
    )


def test_zero_units_in_batches_reproduce_the_baseline(baseline):
    # No units means no payments, so the scenario is identical to the baseline.
    pd.testing.assert_frame_equal(
        apply_scenario_payments(baseline, scenario_payment_schedule(0, 180.0, 25.0)), baseline
    )


def test_sample_data_shows_overdue_and_out_of_window_rows():
    # The sample includes 2 overdue expected rows (a late retailer payment of
    # CA$2,961 and an unpaid CA$650 support invoice) to demonstrate the
    # overdue warning. It also has 3 expected rows in January 2027 that the
    # 30-day window must leave out.
    data = load_sample_data().data
    assert summarize_overdue_expected(data, SAMPLE_REPORTING_DATE) == OverdueSummary(
        count=2, total_inflows=2961.00, total_outflows=650.00
    )
    after_window = data[(data["status"] == "expected") & (data["date"] > pd.Timestamp("2026-12-30"))]
    assert len(after_window) == 3


@pytest.mark.parametrize(
    ("expense", "payment_day"),
    [(-1.0, 7), (float("nan"), 7), (100.0, 0), (100.0, 31)],
)
def test_invalid_scenario_projection_inputs_are_rejected(baseline, expense, payment_day):
    with pytest.raises(ValueError):
        apply_scenario_expense(baseline, expense, payment_day=payment_day)
