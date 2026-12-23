"""DuckDB Medallion Lakehouse (Bronze -> Silver -> Gold SQL marts).

Simulates Snowflake / BigQuery / Redshift SQL transformations locally via DuckDB
using the same SQL grain and feature engineering logic defined in dbt_project/.
"""

from __future__ import annotations

from pathlib import Path
import duckdb
import pandas as pd


def build_lakehouse(
    raw_csv_path: Path | str,
    db_path: Path | str,
) -> dict[str, int]:
    """Load raw CSV into Bronze and materialize Silver & Gold SQL tables."""
    raw_csv = Path(raw_csv_path)
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(db_file))
    try:
        con.execute("CREATE SCHEMA IF NOT EXISTS bronze;")
        con.execute("CREATE SCHEMA IF NOT EXISTS silver;")
        con.execute("CREATE SCHEMA IF NOT EXISTS gold;")

        # Bronze: exact raw ingestion
        con.execute(
            """
            CREATE OR REPLACE TABLE bronze.raw_retail_sales AS
            SELECT * FROM read_csv_auto(?, header=True);
            """,
            [str(raw_csv)],
        )

        # Silver: typed, cleaned, calendar-enriched staging table (mirrors stg_retail_sales.sql)
        con.execute(
            """
            CREATE OR REPLACE TABLE silver.stg_retail_sales AS
            SELECT
                CAST(date AS DATE) AS sale_date,
                TRIM(store_id) AS store_id,
                TRIM(region) AS region,
                TRIM(city) AS city,
                TRIM(sku_id) AS sku_id,
                TRIM(sku_name) AS sku_name,
                TRIM(category) AS category,
                CAST(units_sold AS INTEGER) AS units_sold,
                CAST(unit_price AS DOUBLE) AS unit_price,
                CAST(revenue AS DOUBLE) AS revenue,
                CAST(on_hand_inventory AS INTEGER) AS on_hand_inventory,
                CAST(lead_time_days AS INTEGER) AS lead_time_days,
                CAST(safety_stock_days AS INTEGER) AS safety_stock_days,
                CAST(is_promo AS INTEGER) AS is_promo,
                CAST(discount_pct AS INTEGER) AS discount_pct,
                CAST(is_holiday AS INTEGER) AS is_holiday,
                EXTRACT(DOW FROM CAST(date AS DATE)) AS day_of_week,
                EXTRACT(MONTH FROM CAST(date AS DATE)) AS month_num,
                CASE WHEN EXTRACT(DOW FROM CAST(date AS DATE)) IN (0, 6) THEN 1 ELSE 0 END AS is_weekend
            FROM bronze.raw_retail_sales
            WHERE units_sold >= 0 AND unit_price > 0;
            """
        )

        # Gold: lag, rolling window, and days-of-cover features (mirrors mart_sku_daily_features.sql)
        con.execute(
            """
            CREATE OR REPLACE TABLE gold.mart_sku_daily_features AS
            WITH base AS (
                SELECT
                    *,
                    LAG(units_sold, 1) OVER (PARTITION BY store_id, sku_id ORDER BY sale_date) AS lag_1d_units,
                    LAG(units_sold, 7) OVER (PARTITION BY store_id, sku_id ORDER BY sale_date) AS lag_7d_units,
                    AVG(units_sold) OVER (
                        PARTITION BY store_id, sku_id
                        ORDER BY sale_date
                        ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
                    ) AS rolling_7d_avg_units,
                    AVG(units_sold) OVER (
                        PARTITION BY store_id, sku_id
                        ORDER BY sale_date
                        ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING
                    ) AS rolling_28d_avg_units
                FROM silver.stg_retail_sales
            )
            SELECT
                *,
                COALESCE(rolling_7d_avg_units, units_sold) AS clean_rolling_7d_avg,
                CASE
                    WHEN COALESCE(rolling_7d_avg_units, units_sold) > 0
                    THEN ROUND(on_hand_inventory / COALESCE(rolling_7d_avg_units, units_sold), 2)
                    ELSE 99.0
                END AS days_of_supply
            FROM base;
            """
        )

        # Gold: executive store/category summary view
        con.execute(
            """
            CREATE OR REPLACE TABLE gold.mart_executive_kpis AS
            SELECT
                store_id,
                region,
                city,
                category,
                sku_id,
                sku_name,
                COUNT(*) AS active_days,
                SUM(units_sold) AS total_units_sold,
                ROUND(SUM(revenue), 2) AS total_revenue,
                ROUND(AVG(units_sold), 2) AS avg_daily_units,
                ROUND(AVG(days_of_supply), 2) AS avg_days_of_supply,
                SUM(CASE WHEN on_hand_inventory = 0 THEN 1 ELSE 0 END) AS stockout_days
            FROM gold.mart_sku_daily_features
            GROUP BY 1, 2, 3, 4, 5, 6;
            """
        )

        bronze_cnt = con.execute("SELECT COUNT(*) FROM bronze.raw_retail_sales;").fetchone()[0]
        silver_cnt = con.execute("SELECT COUNT(*) FROM silver.stg_retail_sales;").fetchone()[0]
        gold_cnt = con.execute("SELECT COUNT(*) FROM gold.mart_sku_daily_features;").fetchone()[0]
        return {
            "bronze_rows": int(bronze_cnt),
            "silver_rows": int(silver_cnt),
            "gold_rows": int(gold_cnt),
        }
    finally:
        con.close()


def query_gold_features(db_path: Path | str, store_id: str | None = None, sku_id: str | None = None) -> pd.DataFrame:
    """Query Gold feature mart with optional store/SKU filters."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        clauses: list[str] = []
        params: list[object] = []
        if store_id:
            clauses.append("store_id = ?")
            params.append(store_id)
        if sku_id:
            clauses.append("sku_id = ?")
            params.append(sku_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT *
            FROM gold.mart_sku_daily_features
            {where_sql}
            ORDER BY sale_date, store_id, sku_id;
        """
        return con.execute(query, params).fetchdf()
    finally:
        con.close()


def query_executive_kpis(db_path: Path | str) -> pd.DataFrame:
    """Return Gold executive KPI summary table."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        return con.execute("SELECT * FROM gold.mart_executive_kpis ORDER BY total_revenue DESC;").fetchdf()
    finally:
        con.close()
