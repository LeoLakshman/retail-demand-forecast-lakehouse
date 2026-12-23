"""Deterministic multi-store retail SKU dataset generator.

Generates 24 months of daily SKU-level sales, promotions, holiday flags,
unit prices, lead times, and on-hand inventory across multiple stores and
categories for lakehouse ingestion and demand forecasting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SkuSpec:
    sku_id: str
    sku_name: str
    category: str
    base_demand: float
    unit_price: float
    lead_time_days: int
    safety_stock_days: int


SKU_CATALOG: tuple[SkuSpec, ...] = (
    SkuSpec("SKU-101", "Organic Whole Milk 1G", "Dairy", 85.0, 5.49, 2, 3),
    SkuSpec("SKU-102", "Artisan Sourdough Loaf", "Bakery", 62.0, 4.99, 1, 2),
    SkuSpec("SKU-103", "Cold Brew Coffee 32oz", "Beverages", 74.0, 6.99, 3, 4),
    SkuSpec("SKU-104", "Extra Virgin Olive Oil 1L", "Pantry", 38.0, 14.99, 5, 5),
    SkuSpec("SKU-105", "Wireless Earbuds Pro", "Electronics", 24.0, 79.99, 7, 6),
    SkuSpec("SKU-106", "All-Season Floor Mat Set", "Automotive", 19.0, 49.99, 6, 5),
)

STORES: tuple[dict[str, str | float], ...] = (
    {"store_id": "STR-HOU-01", "region": "Gulf Coast", "city": "Houston, TX", "scale": 1.15},
    {"store_id": "STR-DAL-02", "region": "North Texas", "city": "Dallas, TX", "scale": 1.05},
    {"store_id": "STR-AUS-03", "region": "Central Texas", "city": "Austin, TX", "scale": 0.95},
)


def generate_retail_dataset(
    output_path: Path | str | None = None,
    days: int = 730,
    end_date: str = "2026-12-15",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a reproducible daily SKU-store demand dataset."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp(end_date), periods=days, freq="D")

    day_idx = np.arange(days)
    day_of_week = dates.dayofweek.to_numpy()
    day_of_year = dates.dayofyear.to_numpy()
    is_weekend = (day_of_week >= 5).astype(int)

    # US retail peak windows (Thanksgiving/Black Friday, late Dec, July 4th, Memorial Day)
    is_holiday = (
        ((dates.month == 11) & (dates.day.isin([24, 25, 26, 27, 28])))
        | ((dates.month == 12) & (dates.day.isin([20, 21, 22, 23, 24])))
        | ((dates.month == 7) & (dates.day.isin([3, 4])))
        | ((dates.month == 5) & (dates.day.isin([25, 26])))
    ).astype(int)

    records: list[dict[str, object]] = []
    for store in STORES:
        store_scale = float(store["scale"])
        for sku in SKU_CATALOG:
            # Seasonal + weekly + trend + promo + noise
            yearly_season = 1.0 + 0.18 * np.sin(2.0 * np.pi * (day_of_year - 30) / 365.25)
            weekly_boost = np.where(is_weekend == 1, 1.22, 0.94)
            trend = 1.0 + 0.00025 * day_idx
            is_promo = (rng.random(days) < 0.14).astype(int)
            promo_lift = np.where(is_promo == 1, 1.32, 1.0)
            holiday_lift = np.where(is_holiday == 1, 1.40, 1.0)

            expected_units = (
                sku.base_demand
                * store_scale
                * yearly_season
                * weekly_boost
                * trend
                * promo_lift
                * holiday_lift
            )
            noise = rng.normal(loc=1.0, scale=0.08, size=days)
            units_sold = np.maximum(0, np.round(expected_units * noise)).astype(int)

            # Simulate realistic on-hand inventory with periodic replenishment
            target_stock = int(round(sku.base_demand * store_scale * (sku.lead_time_days + sku.safety_stock_days + 4)))
            reorder_point = int(round(sku.base_demand * store_scale * (sku.lead_time_days + sku.safety_stock_days)))
            on_hand = target_stock
            inventory_series = np.zeros(days, dtype=int)
            for i in range(days):
                sold = int(units_sold[i])
                on_hand = max(0, on_hand - sold)
                inventory_series[i] = on_hand
                if on_hand <= reorder_point and i % max(2, sku.lead_time_days) == 0:
                    on_hand += int(round(target_stock * 0.85))

            discount_pct = np.where(is_promo == 1, rng.choice([10, 15, 20], size=days), 0)
            effective_price = np.round(sku.unit_price * (1.0 - discount_pct / 100.0), 2)

            for i in range(days):
                records.append(
                    {
                        "date": dates[i].strftime("%Y-%m-%d"),
                        "store_id": store["store_id"],
                        "region": store["region"],
                        "city": store["city"],
                        "sku_id": sku.sku_id,
                        "sku_name": sku.sku_name,
                        "category": sku.category,
                        "units_sold": int(units_sold[i]),
                        "unit_price": float(effective_price[i]),
                        "revenue": round(float(units_sold[i]) * float(effective_price[i]), 2),
                        "on_hand_inventory": int(inventory_series[i]),
                        "lead_time_days": sku.lead_time_days,
                        "safety_stock_days": sku.safety_stock_days,
                        "is_promo": int(is_promo[i]),
                        "discount_pct": int(discount_pct[i]),
                        "is_holiday": int(is_holiday[i]),
                    }
                )

    df = pd.DataFrame.from_records(records)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    return df
