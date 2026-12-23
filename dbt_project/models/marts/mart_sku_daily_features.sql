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
    FROM {{ ref('stg_retail_sales') }}
)
SELECT
    *,
    COALESCE(rolling_7d_avg_units, units_sold) AS clean_rolling_7d_avg,
    CASE
        WHEN COALESCE(rolling_7d_avg_units, units_sold) > 0
        THEN ROUND(on_hand_inventory / COALESCE(rolling_7d_avg_units, units_sold), 2)
        ELSE 99.0
    END AS days_of_supply
FROM base
