"""Tests for FastAPI Retail Demand Forecasting endpoints."""

from fastapi.testclient import TestClient
from src.api import app


def test_api_endpoints():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        quality = client.get("/quality")
        assert quality.status_code == 200
        assert quality.json()["success"] is True

        kpis = client.get("/kpis")
        assert kpis.status_code == 200
        assert kpis.json()["count"] == 18

        risk = client.get("/inventory-risk")
        assert risk.status_code == 200
        assert risk.json()["count"] == 18

        fc = client.post("/forecast", json={"store_id": "STR-HOU-01", "sku_id": "SKU-101", "horizon_days": 7})
        assert fc.status_code == 200
        body = fc.json()
        assert len(body["forecast"]) == 7
        assert body["evaluation"]["champion_model"] in {"Prophet", "XGBoost"}
