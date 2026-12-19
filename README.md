# Swiggy Care Copilot

## Overview
This project uses synthetic orders to predict refund requests, sort support tickets and answer policy questions.

## Setup
Create a virtual environment and run python -m pip install -r requirements.txt inside it.

## How to reproduce
Run these from the project folder, in this order:

1. python src/generate_data.py
2. python -m src.data (writes data/processed/orders_clean.csv)
3. python -m src.features (writes data/processed/orders_features.csv)
4. python -m src.eda (writes docs/eda_findings.md)
5. python -m src.reports (writes docs/data_audit.md)

## Repository layout
src holds the code. data/raw holds the generated files. docs holds the reports.

## Versions used
Python 3.13.5, NumPy 2.3.5, pandas 2.2.3.
