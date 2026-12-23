# AI-Driven Retail Demand Forecasting & Lakehouse Platform

[![Live BI Dashboard](https://img.shields.io/badge/Live%20BI%20Dashboard-Render-00b894?style=for-the-badge&logo=streamlit&logoColor=white)](https://retail-demand-forecast-bi.onrender.com)
[![Live API Docs](https://img.shields.io/badge/Live%20Swagger%20API-Render-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://retail-demand-forecast-api.onrender.com/docs)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Prophet & XGBoost](https://img.shields.io/badge/ML-Prophet%20%2B%20XGBoost-FF6F00?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![DuckDB + dbt](https://img.shields.io/badge/Lakehouse-DuckDB%20%2B%20dbt-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)](https://duckdb.org/)

> **Public Live Demos (Render):**
> - **Interactive BI Dashboard (Streamlit + Plotly):** [https://retail-demand-forecast-bi.onrender.com](https://retail-demand-forecast-bi.onrender.com)
> - **Forecasting REST API (FastAPI Swagger):** [https://retail-demand-forecast-api.onrender.com/docs](https://retail-demand-forecast-api.onrender.com/docs)
> - **API Health Check:** [https://retail-demand-forecast-api.onrender.com/health](https://retail-demand-forecast-api.onrender.com/health)
>
> *(Note: Hosted on Render free tier — first request after inactivity may take ~30–45s to wake up.)*

---

## Overview

An end-to-end **Retail Demand Forecasting & Medallion Lakehouse** platform designed to prevent SKU stockouts and reduce excess inventory across multi-store retail operations. It unifies:

1. **Automated Data Quality Contracts** (Great Expectations–style validation suite with JSON audit logs)
2. **Medallion SQL Lakehouse** (`Bronze → Silver → Gold` in DuckDB, paired with `dbt` SQL models and a Snowflake production profile)
3. **Multi-Tool Orchestration Specs** (Dagster assets, Apache Airflow DAG, and Azure Data Factory pipeline JSON)
4. **Champion–Challenger ML Forecasting** (Facebook Prophet + XGBoost Regressor evaluated via 28-day holdout **MAPE** and **RMSE**)
5. **Production Serving** (FastAPI REST endpoints + Power BI–style interactive executive BI dashboard)

---

## Architecture

```text
POS & Inventory Data (24 Months / 730 Days, 3 Stores × 6 SKUs = 13,140 Rows)
        │
        ▼
Great Expectations Quality Gate (src/quality.py)
  ├─ Row-count, Schema Completeness, Zero-Nulls, Composite Key Uniqueness, Range & Domain Checks
        │
        ▼
Medallion Lakehouse (src/warehouse.py & dbt_project/)
  ├─ bronze.raw_retail_sales          (Raw ingested POS + inventory feed)
  ├─ silver.stg_retail_sales          (Typed, trimmed, calendar-enriched staging view)
  └─ gold.mart_sku_daily_features     (lag_1d, lag_7d, rolling_7d/28d, days_of_supply)
        │
        ▼
Forecasting & Replenishment Engine (src/forecasting.py)
  ├─ Facebook Prophet  (Yearly + weekly seasonality + promo/holiday regressors + 90% CI)
  ├─ XGBoost Regressor (Lag, rolling averages, promo, discount, price, calendar features)
  └─ Champion Selection (Lowest holdout MAPE) + Stockout / Excess Inventory Risk & Reorder Qty
        │
        ├──▶ FastAPI REST Service (src/api.py)  ──▶ https://retail-demand-forecast-api.onrender.com/docs
        └──▶ Interactive BI Dashboard (app.py)  ──▶ https://retail-demand-forecast-bi.onrender.com
```

---

## Skill Coverage

| Skill Domain | Implementation in This Repository |
|---|---|
| **Machine Learning** | `src/forecasting.py` — **Facebook Prophet**, **XGBoost**, **Scikit-learn** (`MAPE`, `RMSE`, Ridge Fourier fallback) |
| **Data Engineering & Orchestration** | `orchestration/dagster_defs.py` (**Dagster**), `orchestration/airflow_dag.py` (**Apache Airflow**), `orchestration/adf_pipeline.json` (**Azure Data Factory**) |
| **SQL & Cloud Warehousing** | `src/warehouse.py` (**DuckDB** Medallion SQL) + `dbt_project/` (**dbt** `stg_retail_sales.sql`, `mart_sku_daily_features.sql`, **Snowflake** prod profile) |
| **Data Quality** | `src/quality.py` — **Great Expectations**–style contract suite exporting structured JSON audit reports |
| **BI & API Serving** | `app.py` (**Streamlit + Plotly** Power BI–style executive dashboard) & `src/api.py` (**FastAPI** REST API) |

---

## REST API Endpoints

Base URL: `https://retail-demand-forecast-api.onrender.com`

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health check |
| `GET` | `/kpis` | Gold executive KPIs across all 18 store-SKU pairs |
| `GET` | `/quality` | Great Expectations data quality audit report |
| `GET` | `/inventory-risk` | Stockout, reorder-now, and excess inventory risk matrix |
| `POST` | `/forecast` | Generate Prophet vs. XGBoost forecast (`store_id`, `sku_id`, `horizon_days`) |

Example request:

```bash
curl -X POST "https://retail-demand-forecast-api.onrender.com/forecast" \
  -H "Content-Type: application/json" \
  -d '{"store_id": "STR-HOU-01", "sku_id": "SKU-101", "horizon_days": 14}'
```

---

## Project Structure

```text
retail-demand-forecast-lakehouse/
├── app.py                              # Interactive Streamlit + Plotly BI Dashboard
├── Dockerfile                          # Container image for Streamlit BI
├── render.yaml                         # Render Blueprint (BI + API web services)
├── pyproject.toml                      # Project & pytest configuration
├── requirements.txt                    # Python dependencies
├── dbt_project/
│   ├── dbt_project.yml                 # dbt project config
│   ├── profiles.yml                    # DuckDB dev & Snowflake prod profiles
│   └── models/
│       ├── staging/stg_retail_sales.sql
│       └── marts/mart_sku_daily_features.sql
├── orchestration/
│   ├── adf_pipeline.json               # Azure Data Factory ELT pipeline definition
│   ├── airflow_dag.py                  # Apache Airflow daily DAG
│   └── dagster_defs.py                 # Dagster asset graph & job
├── src/
│   ├── api.py                          # FastAPI REST service
│   ├── data_generator.py               # Reproducible 24-month retail dataset generator
│   ├── forecasting.py                  # Prophet + XGBoost + Inventory Risk engine
│   ├── pipeline.py                     # End-to-end ELT + ML pipeline runner
│   ├── quality.py                      # Great Expectations–style quality gate
│   └── warehouse.py                    # DuckDB Bronze/Silver/Gold SQL materializer
└── tests/
    ├── test_api.py
    ├── test_forecasting.py
    ├── test_quality.py
    └── test_warehouse.py
```

---

## Local Quickstart

```bash
git clone https://github.com/LeoLakshman/retail-demand-forecast-lakehouse.git
cd retail-demand-forecast-lakehouse

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run end-to-end ELT, quality gate, DuckDB SQL marts, and risk scoring
python -m src.pipeline

# 2. Run automated test suite
pytest -v

# 3. Launch FastAPI REST service (http://127.0.0.1:8000/docs)
uvicorn src.api:app --reload --port 8000

# 4. Launch interactive BI Dashboard (http://127.0.0.1:8501)
streamlit run app.py
```

---

---

---

<!-- repo-gardener:start -->
<sub>Automated hygiene check by **repo-gardener** · Last verified: 2026-12-23 06:26 UTC · Markdown docs audited: 1 · Checks passed: 5/5</sub>
<!-- repo-gardener:end -->
