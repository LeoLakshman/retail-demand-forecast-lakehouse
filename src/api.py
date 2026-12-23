"""FastAPI REST service for SKU demand forecasting, KPIs, and data quality."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.forecasting import forecast_sku_demand
from src.pipeline import (
    DB_PATH,
    QUALITY_REPORT_PATH,
    RISK_SUMMARY_PATH,
    run_full_pipeline,
)
from src.warehouse import query_executive_kpis, query_gold_features


def _ensure_artifacts() -> None:
    if not DB_PATH.exists() or not QUALITY_REPORT_PATH.exists() or not RISK_SUMMARY_PATH.exists():
        run_full_pipeline(force_regenerate=False)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _ensure_artifacts()
    yield


app = FastAPI(
    title="Retail Demand Forecasting & Lakehouse API",
    version="1.0.0",
    description="REST API serving Prophet & XGBoost SKU forecasts, DuckDB Gold KPIs, and Great Expectations quality reports.",
    lifespan=lifespan,
)


class ForecastRequest(BaseModel):
    store_id: str = Field(default="STR-HOU-01", examples=["STR-HOU-01"])
    sku_id: str = Field(default="SKU-101", examples=["SKU-101"])
    horizon_days: int = Field(default=14, ge=1, le=60)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "retail-demand-forecast-api"}


@app.get("/kpis")
def get_kpis() -> dict[str, object]:
    _ensure_artifacts()
    df = query_executive_kpis(DB_PATH)
    return {"count": len(df), "kpis": df.to_dict(orient="records")}


@app.get("/quality")
def get_quality_report() -> dict[str, object]:
    _ensure_artifacts()
    return json.loads(QUALITY_REPORT_PATH.read_text(encoding="utf-8"))


@app.get("/inventory-risk")
def get_inventory_risk() -> dict[str, object]:
    _ensure_artifacts()
    rows = json.loads(RISK_SUMMARY_PATH.read_text(encoding="utf-8"))
    return {"count": len(rows), "items": rows}


@app.post("/forecast")
def create_forecast(req: ForecastRequest) -> dict[str, object]:
    _ensure_artifacts()
    gold_df = query_gold_features(DB_PATH, store_id=req.store_id, sku_id=req.sku_id)
    if gold_df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No lakehouse records found for store_id={req.store_id}, sku_id={req.sku_id}",
        )
    result = forecast_sku_demand(
        gold_df,
        store_id=req.store_id,
        sku_id=req.sku_id,
        horizon_days=req.horizon_days,
    )
    return result.to_dict()
