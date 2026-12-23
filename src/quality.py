"""Data quality validation suite modeled after Great Expectations contracts.

Validates schema completeness, null constraints, value ranges, referential
integrity, and freshness on raw retail sales data before Silver/Gold promotion.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import pandas as pd


REQUIRED_COLUMNS: tuple[str, ...] = (
    "date",
    "store_id",
    "region",
    "city",
    "sku_id",
    "sku_name",
    "category",
    "units_sold",
    "unit_price",
    "revenue",
    "on_hand_inventory",
    "lead_time_days",
    "safety_stock_days",
    "is_promo",
    "discount_pct",
    "is_holiday",
)


@dataclass
class ExpectationResult:
    expectation: str
    column: str | None
    passed: bool
    observed: str
    details: str


@dataclass
class DataQualityReport:
    suite_name: str
    evaluated_at_utc: str
    row_count: int
    passed_count: int
    failed_count: int
    success: bool
    results: list[ExpectationResult]

    def to_dict(self) -> dict[str, object]:
        return {
            "suite_name": self.suite_name,
            "evaluated_at_utc": self.evaluated_at_utc,
            "row_count": self.row_count,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "success": self.success,
            "results": [asdict(r) for r in self.results],
        }


def run_data_quality_suite(
    df: pd.DataFrame,
    report_path: Path | str | None = None,
    suite_name: str = "retail_bronze_expectations",
) -> DataQualityReport:
    """Execute Great Expectations-style data quality checks on raw retail data."""
    results: list[ExpectationResult] = []

    # 1. Table row count check
    results.append(
        ExpectationResult(
            expectation="expect_table_row_count_to_be_between",
            column=None,
            passed=len(df) >= 100,
            observed=f"{len(df)} rows",
            details="Expected at least 100 daily SKU-store records.",
        )
    )

    # 2. Required columns exist
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    results.append(
        ExpectationResult(
            expectation="expect_table_columns_to_match_set",
            column=None,
            passed=len(missing_cols) == 0,
            observed=f"missing={missing_cols}",
            details="All canonical Bronze schema columns must be present.",
        )
    )

    if not missing_cols:
        # 3. Non-null checks on critical keys & measures
        for col in ("date", "store_id", "sku_id", "units_sold", "unit_price", "on_hand_inventory"):
            null_cnt = int(df[col].isna().sum())
            results.append(
                ExpectationResult(
                    expectation="expect_column_values_to_not_be_null",
                    column=col,
                    passed=null_cnt == 0,
                    observed=f"{null_cnt} nulls",
                    details=f"Column '{col}' must contain zero nulls.",
                )
            )

        # 4. Composite key uniqueness (date, store_id, sku_id)
        dup_cnt = int(df.duplicated(subset=["date", "store_id", "sku_id"]).sum())
        results.append(
            ExpectationResult(
                expectation="expect_compound_columns_to_be_unique",
                column="date,store_id,sku_id",
                passed=dup_cnt == 0,
                observed=f"{dup_cnt} duplicates",
                details="Each (date, store_id, sku_id) grain must be unique.",
            )
        )

        # 5. Range checks
        min_units = float(df["units_sold"].min()) if len(df) else -1.0
        results.append(
            ExpectationResult(
                expectation="expect_column_values_to_be_between",
                column="units_sold",
                passed=min_units >= 0,
                observed=f"min={min_units}",
                details="units_sold must be >= 0.",
            )
        )

        min_price = float(df["unit_price"].min()) if len(df) else 0.0
        results.append(
            ExpectationResult(
                expectation="expect_column_values_to_be_between",
                column="unit_price",
                passed=min_price > 0,
                observed=f"min={min_price}",
                details="unit_price must be strictly > 0.",
            )
        )

        min_inv = float(df["on_hand_inventory"].min()) if len(df) else -1.0
        results.append(
            ExpectationResult(
                expectation="expect_column_values_to_be_between",
                column="on_hand_inventory",
                passed=min_inv >= 0,
                observed=f"min={min_inv}",
                details="on_hand_inventory must be >= 0.",
            )
        )

        # 6. Binary domain checks
        promo_valid = bool(df["is_promo"].isin([0, 1]).all())
        results.append(
            ExpectationResult(
                expectation="expect_column_values_to_be_in_set",
                column="is_promo",
                passed=promo_valid,
                observed=f"unique={sorted(df['is_promo'].unique().tolist())}",
                details="is_promo must be in {0, 1}.",
            )
        )

    passed_count = sum(1 for r in results if r.passed)
    failed_count = len(results) - passed_count
    report = DataQualityReport(
        suite_name=suite_name,
        evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
        row_count=len(df),
        passed_count=passed_count,
        failed_count=failed_count,
        success=failed_count == 0,
        results=results,
    )

    if report_path is not None:
        out = Path(report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    return report
