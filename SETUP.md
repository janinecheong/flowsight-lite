# FlowSight Lite — Local Setup

How to run FlowSight Lite and its automated tests on your own computer. For an overview of the project, see [README.md](README.md). To try the app without installing anything, use the [live application](https://flowsight-lite.streamlit.app).

## Requirements

- Python 3.12
- Git
- Commands below are for Windows PowerShell.

## Get the code

```powershell
git clone https://github.com/janinecheong/flowsight-lite.git
cd flowsight-lite
```

## Install

Create a virtual environment and install the pinned dependencies from `requirements.txt`:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run the application

```powershell
.venv\Scripts\python -m streamlit run app.py
```

The dashboard opens in your browser (usually at http://localhost:8501). In the sidebar, choose the fictional sample data or upload a CSV file, then set the reporting date and opening balance.

## Run the automated tests

```powershell
.venv\Scripts\python -m pytest -q
```

All 191 tests should pass.

## On macOS or Linux

Use the same steps with `python3.12 -m venv .venv` to create the environment, and `.venv/bin/python` in place of `.venv\Scripts\python`.
