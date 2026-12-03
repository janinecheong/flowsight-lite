# CLAUDE.md — FlowSight Lite

Guidance for AI coding assistants working in this repository.

## Project
FlowSight Lite is a customer operations and cash flow intelligence application designed to help
hardware and connected-device businesses monitor operational expenses, identify potential cash
shortages, and understand the financial impact of customer support decisions. It is a Streamlit app that reports operational KPIs, projects a 30-day
cash balance, flags shortages and runs a warranty-replacement what-if scenario.
**All business data is fictional and for demonstration purposes only. All amounts are in CAD.**

## Environment (Windows 11)
- Use the existing virtual environment. Do not recreate it and do not install new packages.
- Run tests: `.venv\Scripts\python -m pytest -q`
- Run the app: `.venv\Scripts\python -m streamlit run app.py`
- Dependencies are pinned in `requirements.txt` (pytest included).

## Architecture
- `src/data_loader.py`: CSV reading, validation and normalization. Errors are returned as data and never raised for bad user input.
- `src/analytics.py`: historical KPIs (actual transactions dated on or before the reporting date) and CAD formatting.
- `src/forecast.py`: 30-day projection, scenario expense and its three-batch payment schedule, overdue-expected summary and shortage detection.
- `app.py`: Streamlit UI only. No business calculations here.
- `src/` must never import Streamlit.

## Business rules (do not change without product-owner approval)
- Amounts are positive. The sign comes only from `direction` (`inflow` / `outflow`).
- Current balance = opening balance + actual net cash flow through the reporting date (inclusive).
- Projection: exactly 30 days, from reporting date + 1 to reporting date + 30, using `expected` rows only. Days with no transactions carry the previous balance forward.
- Expected rows dated on or before the reporting date are excluded and reported separately (count, inflows, outflows).
- Scenario expense = quantity × (replacement cost per unit + shipping cost per unit), paid in three batches on Days 7, 14 and 21 (reporting date + 7, + 14, + 21). Units are split as evenly as possible with any remainder in the earliest batches (40 → 14/13/13). Batches with 0 units are skipped. The last batch absorbs any rounding difference so the batches always sum to the total expense exactly.
- Default scenario: 40 units, CA$180 replacement cost and CA$25 shipping per unit (constants in `src/forecast.py`). The expected sample-data results are asserted in `tests/test_forecast.py::test_sample_data_story`.
- A shortage means a balance strictly below 0. A balance of 0.00 is not a shortage.
- Round all money to cents with the shared `round_to_cents` helper.
- Warranty cost per customer = actual warranty costs ÷ unique non-empty customer IDs in actual transactions through the reporting date. Return `None` when the denominator is 0.
- Validation: any error rejects the whole file. Dates must match the exact `YYYY-MM-DD` pattern and be real calendar dates.
- Transaction IDs are case-sensitive: `TX-001` and `tx-001` are different IDs. Surrounding whitespace is trimmed before the uniqueness check.
- Never mutate the baseline projection.

## Conventions
- Write simple, readable Python with type hints and docstrings. Avoid extra dependencies and ML.
- Every calculation change needs a pytest test. Use small inline fixtures, and use the sample CSV only for smoke and story tests.
- Never use real customer data, credentials or external APIs.
- Never cache user-uploaded data (`st.cache_data` is shared by all users of a deployed app). Only the bundled fictional sample data may be cached.

### Code documentation standards
Apply these to every Python file, including tests.
- Give each Python file a brief module-level docstring that explains its purpose.
- Give each function a concise docstring covering its purpose, inputs and outputs where applicable.
- Add brief, beginner-friendly comments above important logic: validation rules, financial calculations, data transformations and edge-case handling.
- Explain *why* a non-obvious decision was made, not just what the syntax does.
- Use descriptive variable and function names.
- Don't write comments that just repeat obvious code.
- In tests, briefly explain the behavior or business rule being verified.

## Workflow
- Work one phase at a time and stop for product-owner review after each phase.
- Do not commit, push or install anything unless explicitly asked.
