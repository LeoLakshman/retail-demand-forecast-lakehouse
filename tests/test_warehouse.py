"""Tests for DuckDB Medallion Lakehouse transformations."""

from src.data_generator import generate_retail_dataset
from src.warehouse import build_lakehouse, query_executive_kpis, query_gold_features


def test_build_lakehouse_creates_bronze_silver_gold(tmp_path):
    csv_path = tmp_path / "raw.csv"
    db_path = tmp_path / "lakehouse.duckdb"
    df = generate_retail_dataset(output_path=csv_path, days=60)

    counts = build_lakehouse(csv_path, db_path)
    assert counts["bronze_rows"] == len(df)
    assert counts["silver_rows"] == len(df)
    assert counts["gold_rows"] == len(df)

    gold = query_gold_features(db_path, store_id="STR-HOU-01", sku_id="SKU-101")
    assert len(gold) == 60
    assert "rolling_7d_avg_units" in gold.columns
    assert "days_of_supply" in gold.columns

    kpis = query_executive_kpis(db_path)
    assert len(kpis) == 18  # 3 stores * 6 SKUs
