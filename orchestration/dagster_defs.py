"""Dagster asset definitions for the Retail Demand Forecasting Lakehouse."""

from dagster import asset, define_asset_job, Definitions
from src.data_generator import generate_retail_dataset
from src.pipeline import RAW_CSV_PATH, DB_PATH, QUALITY_REPORT_PATH, run_full_pipeline
from src.quality import run_data_quality_suite
from src.warehouse import build_lakehouse


@asset
def raw_retail_sales():
    df = generate_retail_dataset(output_path=RAW_CSV_PATH)
    return {"rows": len(df), "path": str(RAW_CSV_PATH)}


@asset(deps=[raw_retail_sales])
def bronze_quality_gate():
    import pandas as pd
    df = pd.read_csv(RAW_CSV_PATH)
    report = run_data_quality_suite(df, report_path=QUALITY_REPORT_PATH)
    if not report.success:
        raise ValueError(f"Quality gate failed: {report.failed_count} expectations failed")
    return report.to_dict()


@asset(deps=[bronze_quality_gate])
def gold_lakehouse_marts():
    return build_lakehouse(RAW_CSV_PATH, DB_PATH)


@asset(deps=[gold_lakehouse_marts])
def sku_demand_forecasts():
    return run_full_pipeline(force_regenerate=False)


retail_forecast_job = define_asset_job("retail_forecast_daily_job", selection="*")
defs = Definitions(
    assets=[raw_retail_sales, bronze_quality_gate, gold_lakehouse_marts, sku_demand_forecasts],
    jobs=[retail_forecast_job],
)
