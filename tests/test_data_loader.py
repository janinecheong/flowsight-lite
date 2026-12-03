"""Tests for src/data_loader.py: CSV loading, validation rules and cent rounding.

Each test builds a small CSV in memory, so the expected outcome can be read
straight from the test without opening any data file.
"""

from __future__ import annotations

import io
import math

import pandas as pd
import pytest

from src.data_loader import (
    CATEGORY_DIRECTIONS,
    MAX_REPORTED_ERRORS,
    REQUIRED_COLUMNS,
    load_sample_data,
    load_transactions,
    round_to_cents,
    validate_transactions,
)

HEADER = "transaction_id,date,customer_id,batch_id,category,direction,amount,status"

# One valid row per kind of case worth covering: customer and non-customer
# categories, both directions, both statuses, and blank optional IDs.
VALID_ROWS = [
    "TX-001,2026-11-01,CUST-001,BATCH-A,sales,inflow,1200.00,actual",
    "TX-002,2026-11-02,CUST-001,BATCH-A,warranty_replacements,outflow,180.50,actual",
    "TX-003,2026-11-03,,,shipping,outflow,25,actual",
    "TX-004,2026-12-05,,,supplier_payments,outflow,5000,expected",
    "TX-005,2026-11-04,,,carrier_claim_reimbursements,inflow,40,actual",
]


def load_csv(*rows: str, header: str = HEADER):
    """Load CSV text made from a header and rows, as an uploaded file would arrive."""
    text = "\n".join([header, *rows]) + "\n"
    return load_transactions(io.StringIO(text))


def replace_field(row: str, column: str, new_value: str) -> str:
    """Return a copy of a CSV row with one named column changed."""
    fields = row.split(",")
    fields[REQUIRED_COLUMNS.index(column)] = new_value
    return ",".join(fields)


def assert_rejected_with(result, expected_fragment: str) -> None:
    """Check the file was rejected as a whole and one error mentions the given text."""
    assert not result.is_valid
    assert result.data is None
    assert any(expected_fragment in error for error in result.errors), result.errors


# --- Valid input --------------------------------------------------------------


def test_valid_file_is_accepted_with_analysis_ready_types():
    # A clean file loads, keeps every row, and comes back typed for calculations.
    result = load_csv(*VALID_ROWS)

    assert result.is_valid
    assert result.errors == []
    data = result.data
    assert list(data.columns) == REQUIRED_COLUMNS
    assert len(data) == len(VALID_ROWS)
    assert pd.api.types.is_datetime64_any_dtype(data["date"])
    assert data["amount"].dtype == "float64"
    assert data["amount"].tolist() == [1200.00, 180.50, 25.00, 5000.00, 40.00]


def test_blank_optional_identifiers_become_empty_strings():
    # Optional IDs that are left blank become "" (never NaN), so later
    # "unique non-empty customer" counts can safely ignore them.
    data = load_csv(*VALID_ROWS).data

    shipping_row = data[data["transaction_id"] == "TX-003"].iloc[0]
    assert shipping_row["customer_id"] == ""
    assert shipping_row["batch_id"] == ""
    assert not data[["customer_id", "batch_id"]].isna().any().any()


def test_text_values_and_headers_are_trimmed_and_case_normalized():
    # Spreadsheet exports often add stray spaces and capitals. These are
    # cleaned up instead of rejected, because what the user meant is clear.
    header = " Transaction_ID , Date ,customer_id,batch_id, CATEGORY ,Direction,amount,Status "
    row = "  TX-001 , 2026-11-01 , CUST-001 ,, Sales , INFLOW , 99.5 , Actual "

    result = load_csv(row, header=header)

    assert result.is_valid, result.errors
    record = result.data.iloc[0]
    assert record["transaction_id"] == "TX-001"
    assert record["customer_id"] == "CUST-001"
    assert (record["category"], record["direction"], record["status"]) == (
        "sales",
        "inflow",
        "actual",
    )
    assert record["amount"] == 99.50


def test_extra_columns_are_ignored_with_a_warning():
    # Extra columns don't block analysis: they are dropped and the user is told.
    header = HEADER + ",notes"
    result = load_csv(VALID_ROWS[0] + ",fictional note", header=header)

    assert result.is_valid
    assert "notes" not in result.data.columns
    assert any("notes" in warning for warning in result.warnings)


def test_columns_in_a_different_order_are_accepted():
    # Columns are matched by name, not position, and returned in the standard order.
    header = "status,amount,direction,category,batch_id,customer_id,date,transaction_id"
    row = "actual,10,inflow,sales,,CUST-9,2026-11-01,TX-9"

    result = load_csv(row, header=header)

    assert result.is_valid, result.errors
    assert list(result.data.columns) == REQUIRED_COLUMNS


def test_byte_upload_with_excel_byte_order_mark_is_accepted():
    # Streamlit uploads arrive as bytes, and Excel often adds a UTF-8 byte-order mark.
    text = "\n".join([HEADER, VALID_ROWS[0]]) + "\n"
    upload = io.BytesIO(text.encode("utf-8-sig"))

    result = load_transactions(upload)

    assert result.is_valid, result.errors


def test_blank_lines_are_skipped_and_row_numbers_stay_accurate():
    # Blank lines are ignored, but error messages must still point at the
    # real line in the file: the bad row below is on line 4 of the file.
    bad_row = replace_field(VALID_ROWS[1], "amount", "abc")
    result = load_csv(VALID_ROWS[0], "", bad_row)

    assert_rejected_with(result, "Row 4:")


# --- File-level problems ------------------------------------------------------


def test_empty_file_is_rejected_without_crashing():
    result = load_transactions(io.StringIO(""))
    assert_rejected_with(result, "empty")


def test_header_only_file_is_rejected():
    # A file with no transactions has nothing to analyse.
    result = load_csv()
    assert_rejected_with(result, "no transactions")


def test_missing_file_path_is_reported_as_an_error():
    result = load_transactions("does/not/exist.csv")
    assert_rejected_with(result, "File not found")


def test_one_row_with_extra_fields_is_reported_as_an_error():
    # One row with more fields than the header can't be lined up with the columns.
    result = load_csv(VALID_ROWS[0], VALID_ROWS[1] + ",unexpected")
    assert_rejected_with(result, "not a well-formed CSV")


def test_every_row_with_extra_fields_is_rejected_not_shifted():
    # When *every* row has extra fields, pandas' default reader would quietly
    # shift values into the wrong columns. The loader must reject the file
    # rather than analyse misaligned data.
    result = load_csv(VALID_ROWS[0] + ",unexpected,extra", VALID_ROWS[1] + ",more,extra")
    assert_rejected_with(result, "not a well-formed CSV")


# --- Duplicate column headers -------------------------------------------------
# pandas normally renames repeated headers ("amount" -> "amount.1") without
# telling anyone. Two columns with the same name are ambiguous, so the whole
# file must be rejected with an error naming the duplicates.


def test_exact_duplicate_header_is_rejected_with_positions():
    header = HEADER + ",amount"
    result = load_csv(VALID_ROWS[0] + ",999", header=header)

    assert_rejected_with(result, "Duplicate column header 'amount' appears 2 times (columns 7, 9")


def test_headers_that_only_differ_by_case_or_spaces_are_duplicates():
    # " Amount " and "amount" normalize to the same name, so they collide
    # even though pandas would treat them as different columns.
    header = HEADER + ", Amount "
    result = load_csv(VALID_ROWS[0] + ",999", header=header)

    assert_rejected_with(result, "'amount', ' Amount '")


def test_duplicate_unrecognized_columns_are_also_rejected():
    # Even extra columns that would be ignored must not repeat. A repeated
    # name is a sign the file was assembled incorrectly.
    header = HEADER + ",notes,Notes"
    result = load_csv(VALID_ROWS[0] + ",a,b", header=header)

    assert_rejected_with(result, "Duplicate column header 'notes'")


def test_every_duplicate_header_is_reported():
    header = HEADER + ",date,status"
    result = load_csv(VALID_ROWS[0] + ",2026-11-01,actual", header=header)

    assert_rejected_with(result, "'date' appears 2 times")
    assert_rejected_with(result, "'status' appears 2 times")


def test_duplicate_and_missing_headers_are_reported_together():
    # Both header problems are shown at once, so the user can fix the header row in one pass.
    header = "transaction_id,date,date,customer_id,batch_id,category,direction,amount"
    row = "TX-1,2026-11-01,2026-11-01,CUST-1,,sales,inflow,10"
    result = load_csv(row, header=header)

    assert_rejected_with(result, "Duplicate column header 'date'")
    assert_rejected_with(result, "Missing required column(s): status")


def test_validate_transactions_detects_duplicates_in_a_dataframe():
    # Code that builds a DataFrame directly (bypassing CSV reading) gets the same protection.
    columns = REQUIRED_COLUMNS + ["Category"]
    raw_table = pd.DataFrame(
        [["TX-1", "2026-11-01", "CUST-1", "", "sales", "inflow", "10", "actual", "sales"]],
        columns=columns,
    )

    result = validate_transactions(raw_table)

    assert_rejected_with(result, "Duplicate column header 'category'")


def test_missing_required_columns_are_all_named():
    # Every missing column is listed at once, so the user can fix them together.
    header = "transaction_id,date,category,direction,amount,status"
    row = "TX-1,2026-11-01,shipping,outflow,10,actual"

    result = load_csv(row, header=header)

    assert_rejected_with(result, "customer_id")
    assert_rejected_with(result, "batch_id")


def test_row_with_too_few_fields_is_rejected_not_crashing():
    # Missing trailing fields are treated as blank, which then fails the normal rules.
    result = load_csv("TX-1,2026-11-01,CUST-1")
    assert_rejected_with(result, "Row 2:")


# --- Transaction IDs ----------------------------------------------------------


def test_duplicate_transaction_ids_are_rejected_with_row_numbers():
    # IDs must be unique so a transaction can never be counted twice.
    duplicate = replace_field(VALID_ROWS[2], "transaction_id", "TX-001")
    result = load_csv(VALID_ROWS[0], VALID_ROWS[1], duplicate)

    assert_rejected_with(result, "'TX-001' is duplicated (rows 2, 4)")


def test_blank_transaction_id_is_rejected():
    result = load_csv(replace_field(VALID_ROWS[0], "transaction_id", ""))
    assert_rejected_with(result, "transaction_id is required")


# --- Dates --------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_date",
    ["2026-1-5", "2026/01/05", "05-01-2026", "2026-01-05 00:00", "20260105", "Nov 1 2026", ""],
)
def test_dates_must_match_exact_yyyy_mm_dd_format(bad_date):
    # Only the exact YYYY-MM-DD text is accepted, even when a lenient parser
    # could guess the meaning. Day-first and month-first dates are ambiguous.
    result = load_csv(replace_field(VALID_ROWS[0], "date", bad_date))
    assert_rejected_with(result, "must use the format YYYY-MM-DD")


@pytest.mark.parametrize("impossible_date", ["2026-02-30", "2026-13-01", "2026-00-10", "2025-02-29"])
def test_dates_must_be_real_calendar_dates(impossible_date):
    # The text shape is right, but no such day exists (2025 is not a leap year).
    result = load_csv(replace_field(VALID_ROWS[0], "date", impossible_date))
    assert_rejected_with(result, "is not a real calendar date")


def test_leap_day_in_a_leap_year_is_accepted():
    result = load_csv(replace_field(VALID_ROWS[0], "date", "2028-02-29"))
    assert result.is_valid, result.errors


# --- Amounts ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_amount", "expected_message"),
    [
        ("0", "must be greater than 0"),
        ("-5", "must be greater than 0"),
        ("abc", "is not a number"),
        ('"1,200"', "is not a number"),  # quoted so the comma stays inside the field
        ("$50", "is not a number"),
        ("", "amount is required"),
        ("inf", "must be a finite number"),
        ("-inf", "must be a finite number"),
        ("nan", "must be a finite number"),
        ("0.004", "rounds to 0.00"),
    ],
)
def test_amounts_must_be_finite_positive_numbers(bad_amount, expected_message):
    # Amounts are positive CAD values. The direction column alone decides
    # whether money comes in or goes out.
    result = load_csv(replace_field(VALID_ROWS[0], "amount", bad_amount))
    assert_rejected_with(result, expected_message)


@pytest.mark.parametrize(
    ("amount_text", "expected"),
    [("10.005", 10.01), ("2.675", 2.68), ("0.005", 0.01), ("1e2", 100.0), ("7", 7.0)],
)
def test_amounts_are_rounded_half_up_to_cents(amount_text, expected):
    # Money is stored to the cent with the usual "half rounds up" rule.
    # Python's round(2.675, 2) would give 2.67.
    result = load_csv(replace_field(VALID_ROWS[0], "amount", amount_text))

    assert result.is_valid, result.errors
    assert result.data["amount"].iloc[0] == expected


def test_rounding_extra_decimals_produces_a_warning():
    # Rounding changes what the user supplied, so they are told how many amounts changed.
    result = load_csv(replace_field(VALID_ROWS[0], "amount", "10.005"), VALID_ROWS[1])

    assert result.is_valid
    assert any("1 amount(s)" in warning for warning in result.warnings)


def test_two_decimal_amounts_produce_no_rounding_warning():
    result = load_csv(*VALID_ROWS)
    assert result.warnings == []


# --- Categories, directions and statuses ---------------------------------------


@pytest.mark.parametrize(
    ("column", "bad_value", "expected_message"),
    [
        ("category", "marketing", "category 'marketing' is not supported"),
        ("direction", "in", "direction 'in' must be 'inflow' or 'outflow'"),
        ("status", "pending", "status 'pending' must be 'actual' or 'expected'"),
    ],
)
def test_values_outside_the_approved_lists_are_rejected(column, bad_value, expected_message):
    result = load_csv(replace_field(VALID_ROWS[2], column, bad_value))
    assert_rejected_with(result, expected_message)


@pytest.mark.parametrize(
    ("category", "wrong_direction"),
    [
        ("sales", "outflow"),
        ("carrier_claim_reimbursements", "outflow"),
        ("refunds", "inflow"),
        ("warranty_replacements", "inflow"),
        ("shipping", "inflow"),
        ("supplier_payments", "inflow"),
        ("support_costs", "inflow"),
    ],
)
def test_category_and_direction_must_be_consistent(category, wrong_direction):
    # Each category has exactly one valid direction. A refund recorded as an
    # inflow would turn a cost into income.
    row = f"TX-1,2026-11-01,CUST-1,,{category},{wrong_direction},10,actual"
    result = load_csv(row)
    assert_rejected_with(result, f"category '{category}' must have direction")


def test_unknown_category_does_not_also_report_a_direction_mismatch():
    # One typo should produce one clear error, not a confusing second one.
    result = load_csv(replace_field(VALID_ROWS[2], "category", "shiping"))

    assert len(result.errors) == 1


# --- Customer IDs ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("category", "direction"),
    [("sales", "inflow"), ("refunds", "outflow"), ("warranty_replacements", "outflow")],
)
def test_customer_id_is_required_for_customer_transactions(category, direction):
    # Sales, refunds and warranty replacements always involve a customer.
    row = f"TX-1,2026-11-01,,,{category},{direction},10,actual"
    result = load_csv(row)
    assert_rejected_with(result, f"customer_id is required for '{category}'")


@pytest.mark.parametrize(
    ("category", "direction"),
    [
        ("shipping", "outflow"),
        ("supplier_payments", "outflow"),
        ("support_costs", "outflow"),
        ("carrier_claim_reimbursements", "inflow"),
    ],
)
def test_customer_id_is_optional_for_general_business_transactions(category, direction):
    # These can be company-wide costs or receipts with no single customer.
    row = f"TX-1,2026-11-01,,,{category},{direction},10,actual"
    assert load_csv(row).is_valid


# --- Error reporting ------------------------------------------------------------


def test_all_errors_across_rows_are_collected_and_whole_file_rejected():
    # One bad row rejects the whole file, but the user sees every problem at
    # once, so they can fix everything in a single pass.
    bad_date_row = replace_field(VALID_ROWS[1], "date", "2026/11/02")
    bad_amount_row = replace_field(VALID_ROWS[2], "amount", "-1")
    result = load_csv(VALID_ROWS[0], bad_date_row, bad_amount_row)

    assert result.data is None
    assert len(result.errors) == 2
    assert result.errors[0].startswith("Row 3:")
    assert result.errors[1].startswith("Row 4:")


def test_error_list_is_capped_with_a_count_of_hidden_errors():
    # A badly broken file still gives a readable report: the first errors plus a count of the rest.
    bad_rows = [f"TX-{n},2026-11-01,,,shipping,outflow,-1,actual" for n in range(30)]
    result = load_csv(*bad_rows)

    assert len(result.errors) == MAX_REPORTED_ERRORS + 1
    assert result.errors[-1] == "...and 10 more error(s) not shown."


# --- Bundled sample dataset -------------------------------------------------------


def test_sample_dataset_passes_validation_cleanly():
    # The demo file must load with no errors and no warnings. A warning
    # (rounded amounts, extra columns) would distract in a demo.
    result = load_sample_data()

    assert result.is_valid, result.errors
    assert result.warnings == []
    data = result.data
    # Counts checked independently with Python's csv module while building the file.
    assert len(data) == 145
    assert data["status"].value_counts().to_dict() == {"actual": 112, "expected": 33}


def test_sample_dataset_uses_every_approved_category():
    # Every category appears at least once, so each KPI and chart bar has data to show.
    categories = set(load_sample_data().data["category"])
    assert categories == set(CATEGORY_DIRECTIONS)


# --- round_to_cents --------------------------------------------------------------


def test_round_to_cents_removes_floating_point_noise():
    # 0.1 + 0.2 is 0.30000000000000004 in binary floating point. Rounding to
    # cents makes money comparisons exact.
    assert round_to_cents(0.1 + 0.2) == 0.30
    assert round_to_cents(0.1 + 0.2 - 0.3) == 0.0


def test_round_to_cents_never_returns_negative_zero():
    # -0.0 would print as "-0.00" and look like a deficit even though it
    # isn't. The approved rule is that a zero balance is not a shortage.
    result = round_to_cents(-1e-12)
    assert result == 0.0
    assert math.copysign(1.0, result) == 1.0


def test_round_to_cents_rounds_halves_away_from_zero_for_negative_balances():
    assert round_to_cents(-2.675) == -2.68


def test_round_to_cents_works_on_a_series():
    rounded = round_to_cents(pd.Series([1.005, 2.675, 3.0]))
    assert rounded.tolist() == [1.01, 2.68, 3.0]
    assert rounded.dtype == "float64"


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_round_to_cents_rejects_non_finite_values(bad_value):
    # A NaN or infinite balance is a programming error, so it fails loudly
    # instead of flowing silently into financial results.
    with pytest.raises(ValueError):
        round_to_cents(bad_value)
