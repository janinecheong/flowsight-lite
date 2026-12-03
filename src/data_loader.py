"""Load, validate and normalize FlowSight Lite transaction CSV files.

This module is the gate every dataset passes through before any calculation.
It never raises for bad user input. Instead it collects every problem into a
``ValidationResult``. If there is even one error, the whole file is rejected
(``data`` is ``None``), so financial totals are never based on partial data.

The module also owns ``round_to_cents``, the single money-rounding rule used
by the analytics and forecast modules.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import IO, Any

import pandas as pd

# --- Data model -------------------------------------------------------------

REQUIRED_COLUMNS: list[str] = [
    "transaction_id",
    "date",
    "customer_id",
    "batch_id",
    "category",
    "direction",
    "amount",
    "status",
]

# Each approved category and the only direction it may have. Holding this in
# one place lets validation catch errors like a "refunds" row marked as inflow.
CATEGORY_DIRECTIONS: dict[str, str] = {
    "sales": "inflow",
    "carrier_claim_reimbursements": "inflow",
    "refunds": "outflow",
    "warranty_replacements": "outflow",
    "shipping": "outflow",
    "supplier_payments": "outflow",
    "support_costs": "outflow",
}
VALID_DIRECTIONS: frozenset[str] = frozenset({"inflow", "outflow"})
VALID_STATUSES: frozenset[str] = frozenset({"actual", "expected"})

# Categories that always involve a specific customer, so they must carry a
# customer_id. Shipping, supplier payments, support costs and carrier claims
# can be general business costs, so customer_id is optional for them.
CUSTOMER_REQUIRED_CATEGORIES: frozenset[str] = frozenset(
    {"sales", "refunds", "warranty_replacements"}
)

# The exact text pattern is checked before the calendar check because the
# date parser on its own would accept looser input such as "2026-1-5".
DATE_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")
DATE_FORMAT = "%Y-%m-%d"

# A badly broken file could produce thousands of errors. Showing the first 20
# is enough for a user to spot the pattern and fix the file.
MAX_REPORTED_ERRORS = 20

SAMPLE_DATA_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "sample_transactions.csv"
)
# The fictional sample dataset is designed around these two inputs. The app
# uses them as defaults, and the sample-data tests check results against them.
SAMPLE_REPORTING_DATE: date = date(2026, 11, 30)
SAMPLE_OPENING_BALANCE: float = 40_000.00

_ONE_CENT = Decimal("0.01")


@dataclass
class ValidationResult:
    """Outcome of loading a transaction file.

    Attributes:
        data: Normalized transactions, or ``None`` when the file was rejected.
        errors: Problems that caused rejection, written for the end user.
        warnings: Non-blocking notices, such as ignored extra columns.
    """

    data: pd.DataFrame | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """True when the file was accepted and ``data`` is safe to analyse."""
        return self.data is not None and not self.errors


# --- Money rounding ---------------------------------------------------------


def _round_number_to_cents(value: float) -> float:
    """Round one finite number to 2 decimal places, with halves rounded up (away from zero)."""
    if not math.isfinite(value):
        raise ValueError(f"Cannot round a non-finite amount to cents: {value!r}")
    # Python's built-in round() uses "banker's rounding" and works on the binary
    # float, so round(2.675, 2) gives 2.67. Going through Decimal(str(value))
    # rounds the number a person actually sees, which is the usual rule for money.
    rounded = float(Decimal(str(value)).quantize(_ONE_CENT, rounding=ROUND_HALF_UP))
    # Adding 0.0 turns -0.0 into 0.0, so a zero balance never displays as negative.
    return rounded + 0.0


def round_to_cents(value: float | pd.Series) -> float | pd.Series:
    """Round money to cents for a single number or a pandas Series.

    Every FlowSight Lite calculation uses this one rule, so totals and
    balances stay consistent. It also stops tiny floating-point errors
    (0.1 + 0.2 - 0.3 = 5.5e-17) from making a zero balance look like a shortage.

    Args:
        value: A number or a Series of numbers.

    Returns:
        The same kind of input, rounded half-up to 2 decimal places.

    Raises:
        ValueError: If any value is NaN or infinite.
    """
    if isinstance(value, pd.Series):
        return value.map(_round_number_to_cents).astype("float64")
    return _round_number_to_cents(float(value))


# --- Loading ----------------------------------------------------------------


def load_transactions(source: str | Path | IO[Any]) -> ValidationResult:
    """Read a transaction CSV and validate it.

    Args:
        source: A file path, or a file-like object such as Streamlit's ``UploadedFile``.

    Returns:
        A ``ValidationResult``. Unreadable or malformed files produce errors,
        never exceptions.
    """
    try:
        all_rows = pd.read_csv(
            source,
            # Read the header line as ordinary data instead of letting pandas
            # name the columns. pandas would silently rename a duplicate header
            # ("amount", "amount" -> "amount", "amount.1"), which would hide the
            # problem. This also makes pandas reject any data row with more
            # fields than the header, rather than quietly shifting columns.
            header=None,
            # Read every cell as text so validation sees exactly what the user
            # typed: "2026-1-5" or "1,200" are not silently converted.
            dtype=str,
            # Keep blank cells as "" rather than NaN, so optional IDs stay simple strings.
            keep_default_na=False,
            # Keep blank lines for now so error row numbers match the file's
            # line numbers. They are removed during validation.
            skip_blank_lines=False,
            # "utf-8-sig" also accepts the invisible byte-order mark Excel adds.
            encoding="utf-8-sig",
        )
    except pd.errors.EmptyDataError:
        return ValidationResult(errors=["The file is empty. Expected a CSV with a header row."])
    except pd.errors.ParserError as exc:
        return ValidationResult(
            errors=[
                f"The file is not a well-formed CSV: {str(exc).strip().rstrip('.')}. "
                "Check for extra commas or a missing header column."
            ]
        )
    except UnicodeDecodeError:
        return ValidationResult(errors=["The file could not be read as UTF-8 text."])
    except FileNotFoundError:
        return ValidationResult(errors=[f"File not found: {source}"])
    except OSError as exc:
        return ValidationResult(errors=[f"The file could not be read: {exc}"])

    # The first line holds the column names exactly as written, duplicates
    # included. The remaining lines are the data, renumbered from 0 so that
    # _row_number() still matches the line numbers in the file.
    header_names = all_rows.iloc[0].tolist()
    raw_table = all_rows.iloc[1:].reset_index(drop=True)
    raw_table.columns = header_names

    return validate_transactions(raw_table)


def load_sample_data() -> ValidationResult:
    """Load and validate the bundled fictional sample dataset."""
    return load_transactions(SAMPLE_DATA_PATH)


# --- Validation -------------------------------------------------------------


def validate_transactions(raw_table: pd.DataFrame) -> ValidationResult:
    """Validate and normalize raw transaction rows read as text.

    Args:
        raw_table: Rows as read from the CSV, with every cell as a string.

    Returns:
        A ``ValidationResult``. On success, ``data`` holds the eight required
        columns in a fixed order: ``date`` as datetime, ``amount`` as a float
        rounded to cents, text fields trimmed, and ``category``, ``direction``
        and ``status`` lower-cased. Blank optional IDs are ``""``. Error
        messages use spreadsheet row numbers, where the header is row 1.
    """
    transactions = raw_table.copy()

    # Header names are matched loosely (" Amount " -> "amount") because
    # spreadsheet exports often add stray spaces or capitals.
    original_headers = [str(column) for column in transactions.columns]
    transactions.columns = [header.strip().lower() for header in original_headers]

    # Header problems make every row impossible to read reliably, so they are
    # reported together and checking stops here.
    header_errors = _find_duplicate_headers(original_headers)
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in transactions.columns]
    if missing_columns:
        header_errors.append(
            f"Missing required column(s): {', '.join(missing_columns)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        )
    if header_errors:
        return ValidationResult(errors=header_errors)

    # Extra columns are harmless, so they produce a warning, not an error.
    warnings: list[str] = []
    extra_columns = [c for c in transactions.columns if c not in REQUIRED_COLUMNS]
    if extra_columns:
        warnings.append(f"Ignored unrecognized column(s): {', '.join(extra_columns)}.")

    # Normalize text: rows with too few fields come back as missing values,
    # so fill them with "" first. Then trim whitespace and lower-case the
    # fields that must match a fixed list of allowed values.
    transactions = transactions[REQUIRED_COLUMNS].fillna("")
    transactions = transactions.apply(lambda column: column.astype(str).str.strip())
    for column in ("category", "direction", "status"):
        transactions[column] = transactions[column].str.lower()

    # Drop completely blank lines but keep the original index, so row numbers
    # in error messages still point at the right line in the file.
    transactions = transactions[(transactions != "").any(axis=1)]
    if transactions.empty:
        return ValidationResult(errors=["The file has a header row but no transactions."])

    # Check every row and collect all errors instead of stopping at the first,
    # so the user can fix the whole file in one pass.
    errors: list[str] = []
    amounts_by_index: dict[Any, float] = {}
    rounded_amount_count = 0
    for index, row in transactions.iterrows():
        row_number = _row_number(index)
        row_errors, amount = _validate_row(row, row_number)
        errors.extend(row_errors)
        if amount is not None:
            amounts_by_index[index] = amount
            if _has_more_than_two_decimals(row["amount"]):
                rounded_amount_count += 1

    errors.extend(_find_duplicate_ids(transactions))

    # Reject the whole file if anything is wrong (approved policy).
    if errors:
        return ValidationResult(errors=_cap_errors(errors), warnings=warnings)

    # Every value is valid, so convert text into analysis-ready types.
    transactions["amount"] = pd.Series(amounts_by_index, dtype="float64")
    transactions["date"] = pd.to_datetime(transactions["date"], format=DATE_FORMAT)

    if rounded_amount_count:
        warnings.append(
            f"{rounded_amount_count} amount(s) had more than two decimal places "
            "and were rounded to the nearest cent."
        )

    return ValidationResult(data=transactions.reset_index(drop=True), warnings=warnings)


def _find_duplicate_headers(original_headers: list[str]) -> list[str]:
    """Return one error per column name that appears more than once.

    Names are compared after the same clean-up used for matching
    (trimmed, lower-case), so "amount" and " Amount " count as duplicates.
    A file with two "amount" columns is ambiguous: we can't know which one the
    user meant, so the file is rejected rather than one column being picked.

    Args:
        original_headers: Header names exactly as written in the file.

    Returns:
        Error messages that give each duplicate's spellings and column positions (1-based).
    """
    positions_by_name: dict[str, list[int]] = {}
    for position, header in enumerate(original_headers, start=1):
        positions_by_name.setdefault(header.strip().lower(), []).append(position)

    errors = []
    for name, positions in positions_by_name.items():
        if len(positions) > 1:
            spellings = ", ".join(f"'{original_headers[p - 1]}'" for p in positions)
            column_numbers = ", ".join(str(p) for p in positions)
            label = f"'{name}'" if name else "(blank)"
            errors.append(
                f"Duplicate column header {label} appears {len(positions)} times "
                f"(columns {column_numbers}: {spellings}). Each column name must appear only once."
            )
    return errors


def _row_number(index: Any) -> int:
    """Convert a 0-based data index into the row number a spreadsheet user sees.

    Data index 0 is spreadsheet row 2: one row for the header, and one because
    spreadsheets count from 1.
    """
    return int(index) + 2


def _validate_row(row: pd.Series, row_number: int) -> tuple[list[str], float | None]:
    """Apply every per-row rule to one normalized row.

    Args:
        row: One row with trimmed text values.
        row_number: Spreadsheet row number, used in error messages.

    Returns:
        The row's error messages, and its amount rounded to cents (``None``
        if the amount is invalid).
    """
    errors: list[str] = []
    prefix = f"Row {row_number}"

    if not row["transaction_id"]:
        errors.append(f"{prefix}: transaction_id is required.")

    date_error = _check_date(row["date"])
    if date_error:
        errors.append(f"{prefix}: {date_error}")

    amount, amount_error = _parse_amount(row["amount"])
    if amount_error:
        errors.append(f"{prefix}: {amount_error}")

    category, direction, status = row["category"], row["direction"], row["status"]
    category_is_known = category in CATEGORY_DIRECTIONS
    direction_is_known = direction in VALID_DIRECTIONS
    if not category_is_known:
        errors.append(
            f"{prefix}: category '{category}' is not supported. "
            f"Use one of: {', '.join(CATEGORY_DIRECTIONS)}."
        )
    if not direction_is_known:
        errors.append(f"{prefix}: direction '{direction}' must be 'inflow' or 'outflow'.")

    # Only check the category/direction pairing when both values are known.
    # Otherwise one typo would produce two confusing errors.
    if category_is_known and direction_is_known and CATEGORY_DIRECTIONS[category] != direction:
        errors.append(
            f"{prefix}: category '{category}' must have direction "
            f"'{CATEGORY_DIRECTIONS[category]}', not '{direction}'."
        )

    if status not in VALID_STATUSES:
        errors.append(f"{prefix}: status '{status}' must be 'actual' or 'expected'.")

    if category in CUSTOMER_REQUIRED_CATEGORIES and not row["customer_id"]:
        errors.append(f"{prefix}: customer_id is required for '{category}' transactions.")

    return errors, amount


def _check_date(date_text: str) -> str | None:
    """Return an error message unless ``date_text`` is an exact, real YYYY-MM-DD date."""
    # Step 1: the exact text shape. This rejects "2026-1-5", "2026/01/05" and
    # "2026-01-05 00:00", which a lenient parser might accept.
    if not DATE_PATTERN.fullmatch(date_text):
        return f"date '{date_text}' must use the format YYYY-MM-DD (e.g. 2026-11-30)."
    # Step 2: a real calendar date. This rejects "2026-02-30" and "2026-13-01".
    try:
        pd.to_datetime(date_text, format=DATE_FORMAT)
    except (ValueError, OverflowError):
        return f"date '{date_text}' is not a real calendar date."
    return None


def _parse_amount(amount_text: str) -> tuple[float | None, str | None]:
    """Convert amount text into a positive number rounded to cents.

    Returns:
        ``(amount, None)`` when valid, or ``(None, error_message)`` when not.
    """
    if not amount_text:
        return None, "amount is required."
    try:
        value = float(amount_text)
    except ValueError:
        # This also catches "1,200" and "$50". Plain digits avoid guessing
        # whether a comma is a thousands separator or a decimal mark.
        return None, f"amount '{amount_text}' is not a number (use digits only, e.g. 1250.00)."
    # float() happily accepts "inf" and "nan", which are meaningless as money.
    if not math.isfinite(value):
        return None, f"amount '{amount_text}' must be a finite number."
    # Amounts are always positive. Whether money comes in or goes out is
    # recorded only in the direction column, so the sign can never be counted twice.
    if value <= 0:
        return None, f"amount '{amount_text}' must be greater than 0 (direction sets the sign)."
    # A tiny positive value such as 0.004 would round to 0.00 and become a zero
    # transaction, which "positive amount" rules out.
    amount = round_to_cents(value)
    if amount <= 0:
        return None, f"amount '{amount_text}' rounds to 0.00; it must be at least 0.01."
    return amount, None


def _has_more_than_two_decimals(amount_text: str) -> bool:
    """True if a numeric string has more than two digits after the decimal point."""
    try:
        exponent = Decimal(amount_text).as_tuple().exponent
    except ArithmeticError:
        return False
    # Decimal stores "12.345" with exponent -3, meaning three decimal places.
    return isinstance(exponent, int) and exponent < -2


def _find_duplicate_ids(transactions: pd.DataFrame) -> list[str]:
    """Return one error per transaction_id that appears more than once, listing its rows."""
    ids = transactions["transaction_id"]
    # Blank IDs are already reported per row, so they are left out here.
    duplicated_ids = ids[(ids != "") & ids.duplicated(keep=False)]
    errors = []
    for transaction_id, occurrences in duplicated_ids.groupby(duplicated_ids, sort=False):
        row_numbers = ", ".join(str(_row_number(i)) for i in occurrences.index)
        errors.append(
            f"transaction_id '{transaction_id}' is duplicated (rows {row_numbers}). "
            "Each transaction_id must be unique."
        )
    return errors


def _cap_errors(errors: list[str]) -> list[str]:
    """Keep the error report readable: show the first errors and say how many were left out."""
    if len(errors) <= MAX_REPORTED_ERRORS:
        return errors
    hidden_count = len(errors) - MAX_REPORTED_ERRORS
    return errors[:MAX_REPORTED_ERRORS] + [f"...and {hidden_count} more error(s) not shown."]
