"""Tests for Great Expectations-style data quality validation."""

from src.data_generator import generate_retail_dataset
from src.quality import run_data_quality_suite


def test_quality_suite_passes_on_valid_data():
    df = generate_retail_dataset(days=90)
    report = run_data_quality_suite(df)
    assert report.success is True
    assert report.failed_count == 0
    assert report.row_count == len(df)


def test_quality_suite_catches_negative_units():
    df = generate_retail_dataset(days=90)
    df.loc[0, "units_sold"] = -5
    report = run_data_quality_suite(df)
    assert report.success is False
    assert report.failed_count >= 1
