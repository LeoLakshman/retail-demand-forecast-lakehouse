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
FROM {{ source('bronze', 'raw_retail_sales') }}
WHERE units_sold >= 0 AND unit_price > 0
