# AI-Driven Retail Demand Forecasting & Lakehouse Pipeline

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Prophet & XGBoost](https://img.shields.io/badge/ML-Prophet%20%2B%20XGBoost-FF6F00?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![DuckDB + dbt](https://img.shields.io/badge/Lakehouse-DuckDB%20%2B%20dbt-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![FastAPI + Streamlit](https://img.shields.io/badge/App-FastAPI%20%2B%20Streamlit%20BI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

An end-to-end **Retail Demand Forecasting & Medallion Lakehouse** platform combining **automated data quality gates (Great Expectations)**, **SQL/dbt Bronze-Silver-Gold transformations (DuckDB / Snowflake-ready)**, **Dagster / Airflow / Azure Data Factory orchestration**, **Facebook Prophet + XGBoost champion-challenger forecasting (MAPE / RMSE)**, a **FastAPI REST API**, and a **Power BI–style interactive Streamlit + Plotly dashboard**.

---

## Architecture

```text
POS & Inventory Data (24 Months, 3 Stores × 6 SKUs)
        │
        ▼
Great Expectations Quality Gate (src/quality.py)
  ├─ Schema, Non-Null, Composite Key Uniqueness, Range & Domain Checks
        │
        ▼
Medallion Lakehouse (src/warehouse.py & dbt_project/)
  ├─ bronze.raw_retail_sales
  ├─ silver.stg_retail_sales (calendar & price normalization)
  └─ gold.mart_sku_daily_features (lag_1d, lag_7d, rolling_7d/28d, days_of_supply)
        │
        ▼
Forecasting & Replenishment Engine (src/forecasting.py)
  ├─ Facebook Prophet (yearly/weekly seasonality + promo/holiday regressors)
  ├─ XGBoost Regressor (lag, rolling, promo, discount, price features)
  └─ Champion Selection (MAPE / RMSE) + Stockout & Excess Inventory Risk
        │
        ├──▶ FastAPI REST Service (src/api.py): /health, /kpis, /quality, /inventory-risk, /forecast
        └──▶ Interactive BI Dashboard (app.py): Executive KPIs, Forecast Explorer, Quality Audit
```

---

## Skill Coverage

| Area | Implemented Components |
|---|---|
| **Machine Learning** | Facebook Prophet, XGBoost, Scikit-learn (`MAPE`, `RMSE`, Ridge Fourier fallback) |
| **Data Engineering & Orchestration** | `orchestration/dagster_defs.py`, `orchestration/airflow_dag.py`, `orchestration/adf_pipeline.json` |
| **SQL & Warehousing** | DuckDB Medallion Lakehouse + `dbt_project/` (`stg_retail_sales.sql`, `mart_sku_daily_features.sql`, Snowflake prod profile) |
| **Data Quality** | Great Expectations-style contract suite (`src/quality.py`) with JSON audit output |
| **BI & API Serving** | FastAPI REST API (`src/api.py`) + Streamlit & Plotly Executive BI (`app.py`) |

---

## Quickstart (Local)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run end-to-end ELT, quality gate, lakehouse SQL marts, and risk scoring
python -m src.pipeline

# 2. Run automated test suite
pytest -v

# 3. Launch FastAPI REST service
uvicorn src.api:app --reload --port 8000

# 4. Launch interactive BI Dashboard
streamlit run app.py
```
