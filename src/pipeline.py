"""End-to-end ELT + Data Quality + Forecasting pipeline runner."""

from __future__ import annotations

import json
from pathlib import Path
from src.data_generator import generate_retail_dataset
from src.forecasting import forecast_sku_demand
from src.quality import run_data_quality_suite
from src.warehouse import build_lakehouse, query_gold_features

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = BASE_DIR / "data" / "raw" / "retail_sales.csv"
DB_PATH = BASE_DIR / "data" / "warehouse" / "retail_lakehouse.duckdb"
QUALITY_REPORT_PATH = BASE_DIR / "data" / "reports" / "quality_report.json"
RISK_SUMMARY_PATH = BASE_DIR / "data" / "reports" / "inventory_risk_summary.json"


def run_full_pipeline(force_regenerate: bool = False) -> dict[str, object]:
    """Execute Bronze generation, Great Expectations gate, DuckDB marts, and risk scoring."""
    if force_regenerate or not RAW_CSV_PATH.exists():
        df = generate_retail_dataset(output_path=RAW_CSV_PATH)
    else:
        import pandas as pd
        df = pd.read_csv(RAW_CSV_PATH)

    quality_report = run_data_quality_suite(df, report_path=QUALITY_REPORT_PATH)
    if not quality_report.success:
        raise RuntimeError(f"Data quality gate failed: {quality_report.failed_count} expectations failed.")

    warehouse_counts = build_lakehouse(RAW_CSV_PATH, DB_PATH)

    gold_df = query_gold_features(DB_PATH)
    pairs = gold_df[["store_id", "sku_id"]].drop_duplicates().to_dict(orient="records")
    risk_rows: list[dict[str, object]] = []
    for pair in pairs:
        res = forecast_sku_demand(gold_df, store_id=pair["store_id"], sku_id=pair["sku_id"], horizon_days=14)
        risk_rows.append(
            {
                **res.inventory_risk.__dict__,
                "champion_model": res.evaluation.champion_model,
                "champion_mape": res.evaluation.champion_mape,
                "prophet_mape": res.evaluation.prophet_mape,
                "xgboost_mape": res.evaluation.xgboost_mape,
            }
        )

    RISK_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    RISK_SUMMARY_PATH.write_text(json.dumps(risk_rows, indent=2), encoding="utf-8")

    return {
        "quality_success": quality_report.success,
        "quality_passed": quality_report.passed_count,
        "warehouse": warehouse_counts,
        "scored_sku_store_pairs": len(risk_rows),
    }


if __name__ == "__main__":
    summary = run_full_pipeline(force_regenerate=True)
    print(json.dumps(summary, indent=2))
