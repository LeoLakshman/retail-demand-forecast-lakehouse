"""Tests for Prophet + XGBoost demand forecasting and inventory risk."""

from src.data_generator import generate_retail_dataset
from src.forecasting import forecast_sku_demand
from src.warehouse import build_lakehouse, query_gold_features


def test_forecast_sku_demand_returns_champion_and_risk(tmp_path):
    csv_path = tmp_path / "raw.csv"
    db_path = tmp_path / "lakehouse.duckdb"
    generate_retail_dataset(output_path=csv_path, days=180)
    build_lakehouse(csv_path, db_path)

    gold = query_gold_features(db_path, store_id="STR-HOU-01", sku_id="SKU-101")
    result = forecast_sku_demand(gold, store_id="STR-HOU-01", sku_id="SKU-101", horizon_days=14)

    assert result.evaluation.champion_model in {"Prophet", "XGBoost"}
    assert result.evaluation.champion_mape >= 0
    assert len(result.forecast) == 14
    assert result.inventory_risk.risk_status in {
        "CRITICAL_STOCKOUT_RISK",
        "REORDER_NOW",
        "EXCESS_INVENTORY",
        "HEALTHY",
    }
