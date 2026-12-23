"""Power BI / Tableau-style Retail Demand Forecasting & Lakehouse BI Dashboard."""

from __future__ import annotations

import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.forecasting import forecast_sku_demand
from src.pipeline import (
    DB_PATH,
    QUALITY_REPORT_PATH,
    RISK_SUMMARY_PATH,
    run_full_pipeline,
)
from src.warehouse import query_executive_kpis, query_gold_features

st.set_page_config(
    page_title="Retail Demand Forecasting & Lakehouse BI",
    page_icon="📦",
    layout="wide",
)


@st.cache_resource
def bootstrap_lakehouse() -> None:
    if not DB_PATH.exists() or not QUALITY_REPORT_PATH.exists() or not RISK_SUMMARY_PATH.exists():
        run_full_pipeline(force_regenerate=False)


bootstrap_lakehouse()

st.title("AI-Driven Retail Demand Forecasting & Lakehouse BI")
st.caption(
    "Medallion Lakehouse (DuckDB / dbt / Snowflake-ready) · Great Expectations Quality Gate · "
    "Facebook Prophet + XGBoost Champion Forecasting"
)

kpis_df = query_executive_kpis(DB_PATH)
risk_rows = json.loads(RISK_SUMMARY_PATH.read_text(encoding="utf-8"))
risk_df = pd.DataFrame(risk_rows)
quality_report = json.loads(QUALITY_REPORT_PATH.read_text(encoding="utf-8"))

# Top KPI Strip
total_rev = float(kpis_df["total_revenue"].sum())
total_units = int(kpis_df["total_units_sold"].sum())
avg_mape = float(risk_df["champion_mape"].mean()) if not risk_df.empty else 0.0
at_risk_count = int(risk_df["risk_status"].isin(["CRITICAL_STOCKOUT_RISK", "REORDER_NOW"]).sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("24-Month Retail Revenue", f"${total_rev:,.0f}")
c2.metric("Total Units Sold", f"{total_units:,}")
c3.metric("Avg Champion MAPE", f"{avg_mape:.2f}%")
c4.metric("SKUs Needing Reorder", f"{at_risk_count} / {len(risk_df)}")

tab1, tab2, tab3 = st.tabs(
    [
        "Executive BI & Inventory Risk",
        "Prophet vs. XGBoost Forecast",
        "Lakehouse & Data Quality",
    ]
)

with tab1:
    col_left, col_right = st.columns(2)
    with col_left:
        cat_rev = kpis_df.groupby("category", as_index=False)["total_revenue"].sum().sort_values("total_revenue", ascending=True)
        fig_cat = px.bar(
            cat_rev,
            x="total_revenue",
            y="category",
            orientation="h",
            title="Revenue by Product Category",
            color="total_revenue",
            color_continuous_scale="Tealgrn",
        )
        fig_cat.update_layout(height=360, showlegend=False)
        st.plotly_chart(fig_cat, use_container_width=True)

    with col_right:
        store_rev = kpis_df.groupby(["store_id", "city"], as_index=False)["total_units_sold"].sum()
        fig_store = px.bar(
            store_rev,
            x="city",
            y="total_units_sold",
            color="store_id",
            title="Total Units Sold by Store Location",
        )
        fig_store.update_layout(height=360)
        st.plotly_chart(fig_store, use_container_width=True)

    st.subheader("SKU-Store Replenishment & Stockout Risk Matrix")
    st.dataframe(
        risk_df[
            [
                "store_id",
                "sku_id",
                "sku_name",
                "category",
                "current_on_hand",
                "days_of_cover",
                "reorder_point_units",
                "risk_status",
                "recommended_order_qty",
                "champion_model",
                "champion_mape",
            ]
        ].sort_values(["risk_status", "days_of_cover"]),
        use_container_width=True,
        hide_index=True,
    )

with tab2:
    stores = sorted(kpis_df["store_id"].unique().tolist())
    skus = sorted(kpis_df["sku_id"].unique().tolist())

    f1, f2, f3 = st.columns([1, 1, 1])
    selected_store = f1.selectbox("Store", stores, index=0)
    selected_sku = f2.selectbox("SKU", skus, index=0)
    horizon_days = f3.slider("Forecast Horizon (Days)", min_value=7, max_value=30, value=14)

    gold_subset = query_gold_features(DB_PATH, store_id=selected_store, sku_id=selected_sku)
    res = forecast_sku_demand(gold_subset, store_id=selected_store, sku_id=selected_sku, horizon_days=horizon_days)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Champion Model", res.evaluation.champion_model)
    m2.metric("Prophet MAPE / RMSE", f"{res.evaluation.prophet_mape}% / {res.evaluation.prophet_rmse}")
    m3.metric("XGBoost MAPE / RMSE", f"{res.evaluation.xgboost_mape}% / {res.evaluation.xgboost_rmse}")
    m4.metric(
        "Recommended Reorder",
        f"{res.inventory_risk.recommended_order_qty} units",
        delta=res.inventory_risk.risk_status,
    )

    hist_df = pd.DataFrame(res.history)
    fut_df = pd.DataFrame([p.__dict__ for p in res.forecast])

    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(
            x=hist_df["sale_date"],
            y=hist_df["units_sold"],
            mode="lines",
            name="Historical Actuals",
            line=dict(color="#1f77b4", width=2),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=fut_df["date"],
            y=fut_df["upper_ci"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=fut_df["date"],
            y=fut_df["lower_ci"],
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(0, 184, 148, 0.15)",
            line=dict(width=0),
            name="90% Confidence Band",
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=fut_df["date"],
            y=fut_df["predicted_units_prophet"],
            mode="lines+markers",
            name="Prophet Forecast",
            line=dict(color="#00b894", dash="dash"),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=fut_df["date"],
            y=fut_df["predicted_units_xgboost"],
            mode="lines+markers",
            name="XGBoost Forecast",
            line=dict(color="#e17055", width=2.5),
        )
    )
    fig_fc.update_layout(
        title=f"{selected_store} · {res.evaluation.sku_name} ({selected_sku}) — Demand Forecast",
        xaxis_title="Date",
        yaxis_title="Units Sold",
        height=430,
    )
    st.plotly_chart(fig_fc, use_container_width=True)

with tab3:
    q1, q2, q3 = st.columns(3)
    q1.metric("Quality Suite Status", "PASSED" if quality_report["success"] else "FAILED")
    q2.metric("Expectations Passed", f"{quality_report['passed_count']} / {quality_report['passed_count'] + quality_report['failed_count']}")
    q3.metric("Validated Records", f"{quality_report['row_count']:,}")

    st.subheader("Great Expectations Contract Results")
    st.dataframe(pd.DataFrame(quality_report["results"]), use_container_width=True, hide_index=True)

    st.subheader("Gold Feature Mart Sample (`gold.mart_sku_daily_features`)")
    sample_gold = query_gold_features(DB_PATH).tail(25)
    st.dataframe(sample_gold, use_container_width=True, hide_index=True)
