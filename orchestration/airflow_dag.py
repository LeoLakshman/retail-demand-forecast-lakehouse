"""Apache Airflow DAG for daily Retail Demand Forecasting & Lakehouse ELT."""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator

from src.pipeline import run_full_pipeline

default_args = {
    "owner": "data-engineering",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="retail_demand_forecast_lakehouse_daily",
    default_args=default_args,
    description="Ingest POS sales, validate with Great Expectations, transform via DuckDB/dbt, and score Prophet/XGBoost",
    schedule="0 5 * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["retail", "forecasting", "lakehouse", "prophet", "xgboost"],
) as dag:
    run_lakehouse_and_forecast = PythonOperator(
        task_id="run_lakehouse_elt_and_forecast",
        python_callable=run_full_pipeline,
    )
