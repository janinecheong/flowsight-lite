# FlowSight Lite — Customer Operations & Cash Flow Intelligence

FlowSight Lite is a customer operations and cash flow intelligence application designed to help hardware and connected-device businesses monitor operational expenses, identify potential cash shortages, and understand the financial impact of customer support decisions.

**[View the live application](https://flowsight-lite.streamlit.app)** — runs in your browser with fictional sample data; no sign-in required.

**All business data used in this project is fictional and for demonstration purposes only.**

## The business problem

For a hardware or connected-device company, refunds, warranty replacements and shipping costs can quietly erode cash. A support decision such as replacing a batch of faulty devices can create a cash shortage weeks later. FlowSight Lite makes these costs visible and shows their effect on cash before decisions are made.

## Key features

- **Cash position:** inflows, outflows, net cash flow and current cash balance up to a chosen reporting date.
- **Operational costs:** refunds, warranty replacements and shipping, plus a cost-by-category chart and warranty cost per customer.
- **30-day cash projection:** a day-by-day balance with alerts when cash is projected to fall below zero.
- **Warranty replacement what-if:** the cash impact of additional replacements, compared side by side with the baseline.
- **CSV upload:** use the built-in sample data or upload your own file. Every row is validated before any figures are shown.

All amounts are in Canadian dollars (CAD).

## How the projection works

The 30-day projection adds up **scheduled transactions** (payments and receipts already expected on known dates). It uses no statistical forecasting or machine learning, so every change in the balance can be traced to a specific transaction.

The what-if scenario estimates the cost of additional warranty replacements: units × (replacement cost + shipping cost). Replacements are assumed to be paid in **three batches, one week apart** (Days 7, 14 and 21), rather than all at once. The scenario is hypothetical and never changes the baseline projection.

## Sample data

The app includes a fictional dataset for a company selling smart home devices. It contains three months of actual transactions and a month of scheduled ones. With the default settings, the baseline stays positive, while the what-if scenario leads to a projected cash shortage.

## Technology

Python 3.12 · Streamlit · pandas · Plotly · pytest

## Running locally

Developers who want to run the application or its tests locally can follow [SETUP.md](SETUP.md).

## CSV requirements

Required columns: `transaction_id`, `date`, `customer_id`, `batch_id`, `category`, `direction`, `amount`, `status`.

- Dates use the `YYYY-MM-DD` format, and amounts are positive numbers in CAD.
- `status` is `actual` (already happened) or `expected` (scheduled).
- `customer_id` is required for sales, refunds and warranty replacements.

If any row is invalid, the whole file is rejected and each error is listed with its row number.

Please upload fictional or anonymized data only. Uploaded files are processed in server memory during the session and are not saved.

## Testing

The project has **191 automated tests** covering data validation, financial calculations, the projection and scenario logic, and the dashboard. The application was also acceptance-tested manually in the browser with the sample data and a separately generated fictional dataset.

## Project structure

```
app.py         Streamlit dashboard (display only)
src/           Data validation, analytics and forecasting logic
data/          Fictional sample dataset
tests/         Automated tests
```

## Limitations

- This is a demonstration MVP, not an accounting system or a source of financial advice.
- The projection is only as accurate as the scheduled transactions in the data.
- The projection length (30 days) and the scenario payment timing are fixed.
- There is a single currency (CAD), and there are no user accounts or saved data.

## Project Origin

FlowSight Lite builds upon the original FlowSight concept developed collaboratively during a Prepr group project.

This independent implementation adapts the concept to the operational and financial challenges of hardware and connected-device businesses, with a particular focus on customer refunds, warranty replacements, shipping costs, and cash flow risk.

The project demonstrates my hands-on approach to AI-assisted software development, requirements engineering, modular application architecture, data validation, automated testing, and deployment.

## AI-Assisted Development

This project was developed with two AI assistants:

- **ChatGPT (OpenAI)** supported project planning, requirements engineering, architecture guidance, business logic discussions, structured prompting, technical learning and troubleshooting.
- **Claude Code (Anthropic)** assisted with code implementation, automated testing, debugging and documentation.

As project owner, I was responsible for defining the requirements, guiding the application architecture and data modeling, making the business logic decisions, directing development phase by phase, reviewing implementation decisions, validating the financial calculations and conducting manual acceptance testing.
