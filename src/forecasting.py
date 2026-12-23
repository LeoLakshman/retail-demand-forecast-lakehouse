"""Retail demand forecasting engine: Facebook Prophet + XGBoost + Scikit-learn.

Evaluates holdout accuracy (MAPE, RMSE, WAPE), selects the champion model per
(store_id, sku_id), projects future demand, and flags stockout/excess risk.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error
from xgboost import XGBRegressor

logger = logging.getLogger(__name__)

FEATURE_COLUMNS: tuple[str, ...] = (
    "day_of_week",
    "month_num",
    "is_weekend",
    "is_promo",
    "discount_pct",
    "is_holiday",
    "unit_price",
    "lag_1d_units",
    "lag_7d_units",
    "rolling_7d_avg_units",
    "rolling_28d_avg_units",
)


@dataclass
class ModelEvaluation:
    store_id: str
    sku_id: str
    sku_name: str
    category: str
    prophet_mape: float
    prophet_rmse: float
    xgboost_mape: float
    xgboost_rmse: float
    champion_model: str
    champion_mape: float
    prophet_backend: str


@dataclass
class ForecastPoint:
    date: str
    predicted_units_prophet: float
    predicted_units_xgboost: float
    champion_forecast: float
    lower_ci: float
    upper_ci: float


@dataclass
class InventoryRiskAssessment:
    store_id: str
    sku_id: str
    sku_name: str
    category: str
    current_on_hand: int
    lead_time_days: int
    safety_stock_days: int
    avg_forecast_daily_units: float
    projected_horizon_demand: float
    reorder_point_units: float
    days_of_cover: float
    risk_status: str
    recommended_order_qty: int


@dataclass
class SkuForecastResult:
    evaluation: ModelEvaluation
    inventory_risk: InventoryRiskAssessment
    history: list[dict[str, object]]
    forecast: list[ForecastPoint]

    def to_dict(self) -> dict[str, object]:
        return {
            "evaluation": asdict(self.evaluation),
            "inventory_risk": asdict(self.inventory_risk),
            "history": self.history,
            "forecast": [asdict(p) for p in self.forecast],
        }


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    clipped_true = np.maximum(y_true.astype(float), 1.0)
    return round(float(mean_absolute_percentage_error(clipped_true, np.maximum(0.0, y_pred)) * 100.0), 2)


def _safe_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return round(float(root_mean_squared_error(y_true.astype(float), np.maximum(0.0, y_pred))), 2)


def _fit_predict_prophet(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    future_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Fit Prophet with promo/holiday regressors; fallback to Fourier Ridge if needed."""
    try:
        from prophet import Prophet

        p_train = pd.DataFrame(
            {
                "ds": pd.to_datetime(train_df["sale_date"]),
                "y": train_df["units_sold"].astype(float),
                "is_promo": train_df["is_promo"].astype(float),
                "is_holiday": train_df["is_holiday"].astype(float),
            }
        )
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            interval_width=0.90,
        )
        model.add_regressor("is_promo")
        model.add_regressor("is_holiday")
        model.fit(p_train)

        p_test = pd.DataFrame(
            {
                "ds": pd.to_datetime(test_df["sale_date"]),
                "is_promo": test_df["is_promo"].astype(float),
                "is_holiday": test_df["is_holiday"].astype(float),
            }
        )
        test_pred = np.maximum(0.0, model.predict(p_test)["yhat"].to_numpy())

        p_future = pd.DataFrame(
            {
                "ds": pd.to_datetime(future_df["sale_date"]),
                "is_promo": future_df["is_promo"].astype(float),
                "is_holiday": future_df["is_holiday"].astype(float),
            }
        )
        fut_out = model.predict(p_future)
        return (
            test_pred,
            np.maximum(0.0, fut_out["yhat"].to_numpy()),
            np.maximum(0.0, fut_out["yhat_lower"].to_numpy()),
            np.maximum(0.0, fut_out["yhat_upper"].to_numpy()),
            "prophet",
        )
    except Exception as exc:
        logger.warning("Prophet unavailable (%s); using Ridge Fourier seasonality fallback.", exc)
        return _fit_predict_ridge_fourier(train_df, test_df, future_df)


def _fourier_features(df: pd.DataFrame) -> np.ndarray:
    dates = pd.to_datetime(df["sale_date"])
    doy = dates.dt.dayofyear.to_numpy()
    dow = dates.dt.dayofweek.to_numpy()
    t = np.arange(len(dates), dtype=float)
    return np.column_stack(
        [
            t,
            np.sin(2 * np.pi * doy / 365.25),
            np.cos(2 * np.pi * doy / 365.25),
            np.sin(2 * np.pi * dow / 7.0),
            np.cos(2 * np.pi * dow / 7.0),
            df["is_promo"].to_numpy(dtype=float),
            df["is_holiday"].to_numpy(dtype=float),
        ]
    )


def _fit_predict_ridge_fourier(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    future_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    x_train = _fourier_features(train_df)
    y_train = train_df["units_sold"].to_numpy(dtype=float)
    reg = Ridge(alpha=1.0).fit(x_train, y_train)

    test_pred = np.maximum(0.0, reg.predict(_fourier_features(test_df)))
    fut_pred = np.maximum(0.0, reg.predict(_fourier_features(future_df)))
    residual_std = float(np.std(y_train - reg.predict(x_train))) if len(y_train) > 5 else 5.0
    return (
        test_pred,
        fut_pred,
        np.maximum(0.0, fut_pred - 1.64 * residual_std),
        np.maximum(0.0, fut_pred + 1.64 * residual_std),
        "ridge_fourier_fallback",
    )


def _build_future_calendar(sku_df: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    last_date = pd.to_datetime(sku_df["sale_date"]).max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")
    median_price = float(sku_df["unit_price"].median())
    return pd.DataFrame(
        {
            "sale_date": future_dates,
            "day_of_week": future_dates.dayofweek,
            "month_num": future_dates.month,
            "is_weekend": (future_dates.dayofweek >= 5).astype(int),
            "is_promo": np.where(future_dates.dayofweek == 5, 1, 0),
            "discount_pct": np.where(future_dates.dayofweek == 5, 10, 0),
            "is_holiday": np.where(
                (future_dates.month == 12) & (future_dates.day.isin([20, 21, 22, 23, 24])), 1, 0
            ),
            "unit_price": median_price,
        }
    )


def _fit_predict_xgboost(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    future_df: pd.DataFrame,
    full_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    clean_train = train_df.dropna(subset=list(FEATURE_COLUMNS)).copy()
    clean_test = test_df.bfill().fillna(0.0)

    model = XGBRegressor(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=2,
    )
    model.fit(clean_train[list(FEATURE_COLUMNS)], clean_train["units_sold"].astype(float))
    test_pred = np.maximum(0.0, model.predict(clean_test[list(FEATURE_COLUMNS)]))

    # Recursive multi-step forecast using rolling buffer of recent actuals
    recent_units = full_df["units_sold"].astype(float).tolist()[-35:]
    fut_preds: list[float] = []
    for _, row in future_df.iterrows():
        lag_1 = recent_units[-1]
        lag_7 = recent_units[-7] if len(recent_units) >= 7 else recent_units[0]
        roll_7 = float(np.mean(recent_units[-7:]))
        roll_28 = float(np.mean(recent_units[-28:]))
        x_row = pd.DataFrame(
            [
                {
                    "day_of_week": int(row["day_of_week"]),
                    "month_num": int(row["month_num"]),
                    "is_weekend": int(row["is_weekend"]),
                    "is_promo": int(row["is_promo"]),
                    "discount_pct": int(row["discount_pct"]),
                    "is_holiday": int(row["is_holiday"]),
                    "unit_price": float(row["unit_price"]),
                    "lag_1d_units": lag_1,
                    "lag_7d_units": lag_7,
                    "rolling_7d_avg_units": roll_7,
                    "rolling_28d_avg_units": roll_28,
                }
            ]
        )
        pred = max(0.0, float(model.predict(x_row)[0]))
        fut_preds.append(pred)
        recent_units.append(pred)

    return test_pred, np.array(fut_preds, dtype=float)


def forecast_sku_demand(
    gold_df: pd.DataFrame,
    store_id: str,
    sku_id: str,
    horizon_days: int = 14,
    holdout_days: int = 28,
) -> SkuForecastResult:
    """Train Prophet & XGBoost for a single (store_id, sku_id), evaluate, and forecast."""
    subset = gold_df[(gold_df["store_id"] == store_id) & (gold_df["sku_id"] == sku_id)].copy()
    if subset.empty:
        raise ValueError(f"No records found for store_id={store_id}, sku_id={sku_id}")

    subset["sale_date"] = pd.to_datetime(subset["sale_date"])
    subset = subset.sort_values("sale_date").reset_index(drop=True)

    if len(subset) <= holdout_days + 30:
        raise ValueError(f"Insufficient history ({len(subset)} rows) for forecasting.")

    train_df = subset.iloc[:-holdout_days].copy()
    test_df = subset.iloc[-holdout_days:].copy()
    future_df = _build_future_calendar(subset, horizon_days=horizon_days)

    p_test, p_fut, p_low, p_high, p_backend = _fit_predict_prophet(train_df, test_df, future_df)
    x_test, x_fut = _fit_predict_xgboost(train_df, test_df, future_df, subset)

    y_true = test_df["units_sold"].to_numpy(dtype=float)
    p_mape = _safe_mape(y_true, p_test)
    p_rmse = _safe_rmse(y_true, p_test)
    x_mape = _safe_mape(y_true, x_test)
    x_rmse = _safe_rmse(y_true, x_test)

    if x_mape <= p_mape:
        champion_model = "XGBoost"
        champion_mape = x_mape
        champion_fut = x_fut
    else:
        champion_model = "Prophet"
        champion_mape = p_mape
        champion_fut = p_fut

    latest = subset.iloc[-1]
    avg_fut_daily = float(np.mean(champion_fut))
    lead_time = int(latest["lead_time_days"])
    safety_days = int(latest["safety_stock_days"])
    on_hand = int(latest["on_hand_inventory"])
    reorder_point = round(avg_fut_daily * (lead_time + safety_days), 1)
    days_of_cover = round(on_hand / avg_fut_daily, 1) if avg_fut_daily > 0 else 99.0

    if days_of_cover < lead_time:
        risk_status = "CRITICAL_STOCKOUT_RISK"
    elif on_hand <= reorder_point:
        risk_status = "REORDER_NOW"
    elif days_of_cover > (lead_time + safety_days + 14):
        risk_status = "EXCESS_INVENTORY"
    else:
        risk_status = "HEALTHY"

    target_cover_units = avg_fut_daily * (lead_time + safety_days + 7)
    recommended_order = max(0, int(round(target_cover_units - on_hand))) if risk_status in {"CRITICAL_STOCKOUT_RISK", "REORDER_NOW"} else 0

    evaluation = ModelEvaluation(
        store_id=store_id,
        sku_id=sku_id,
        sku_name=str(latest["sku_name"]),
        category=str(latest["category"]),
        prophet_mape=p_mape,
        prophet_rmse=p_rmse,
        xgboost_mape=x_mape,
        xgboost_rmse=x_rmse,
        champion_model=champion_model,
        champion_mape=champion_mape,
        prophet_backend=p_backend,
    )

    risk = InventoryRiskAssessment(
        store_id=store_id,
        sku_id=sku_id,
        sku_name=str(latest["sku_name"]),
        category=str(latest["category"]),
        current_on_hand=on_hand,
        lead_time_days=lead_time,
        safety_stock_days=safety_days,
        avg_forecast_daily_units=round(avg_fut_daily, 2),
        projected_horizon_demand=round(float(np.sum(champion_fut)), 1),
        reorder_point_units=reorder_point,
        days_of_cover=days_of_cover,
        risk_status=risk_status,
        recommended_order_qty=recommended_order,
    )

    history_tail = subset.tail(60)[["sale_date", "units_sold", "on_hand_inventory", "is_promo"]].copy()
    history_tail["sale_date"] = history_tail["sale_date"].dt.strftime("%Y-%m-%d")
    history_records = history_tail.to_dict(orient="records")

    forecast_points = [
        ForecastPoint(
            date=pd.Timestamp(future_df.iloc[i]["sale_date"]).strftime("%Y-%m-%d"),
            predicted_units_prophet=round(float(p_fut[i]), 1),
            predicted_units_xgboost=round(float(x_fut[i]), 1),
            champion_forecast=round(float(champion_fut[i]), 1),
            lower_ci=round(float(p_low[i]), 1),
            upper_ci=round(float(p_high[i]), 1),
        )
        for i in range(len(future_df))
    ]

    return SkuForecastResult(
        evaluation=evaluation,
        inventory_risk=risk,
        history=history_records,
        forecast=forecast_points,
    )
