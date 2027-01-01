"""
DemandCast FastAPI Inference & Monitoring Microservice
Endpoints:
  - GET  /health       : Service status and loaded model diagnostics
  - POST /forecast     : Multi-horizon P10/P50/P90 quantile forecast + inventory action
  - POST /drift-check  : Rolling forecast error drift monitor vs. benchmark baseline
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.data_loader import DEFAULT_FULL_DATASET_PATH, SAMPLE_BATCH_PATH, load_dataset
from src.model import (
    HOLDOUT_PREDS_PATH,
    METRICS_PATH,
    XGB_BUNDLE_PATH,
    compute_inventory_recommendations,
    forecast_sku_horizon,
    wmape,
)

app = FastAPI(
    title="DemandCast API",
    description="Production Multi-Horizon Probabilistic Demand Forecasting & Inventory Intelligence API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AppState:
    xgb_bundle = None
    history_df: Optional[pd.DataFrame] = None
    holdout_df: Optional[pd.DataFrame] = None
    metrics: dict = {}

    def ensure_loaded(self) -> None:
        if self.xgb_bundle is None and XGB_BUNDLE_PATH.exists():
            self.xgb_bundle = joblib.load(XGB_BUNDLE_PATH)
        if self.history_df is None:
            if DEFAULT_FULL_DATASET_PATH.exists():
                self.history_df = load_dataset(DEFAULT_FULL_DATASET_PATH)
            elif SAMPLE_BATCH_PATH.exists():
                self.history_df = load_dataset(SAMPLE_BATCH_PATH)
        if self.holdout_df is None and HOLDOUT_PREDS_PATH.exists():
            self.holdout_df = pd.read_parquet(HOLDOUT_PREDS_PATH)
        if not self.metrics and METRICS_PATH.exists():
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                self.metrics = json.load(f)


state = AppState()


@app.on_event("startup")
def startup_event() -> None:
    state.ensure_loaded()


class ForecastRequest(BaseModel):
    sku_id: str = Field(default="SKU_001", description="SKU identifier (e.g. SKU_001)")
    store_id: str = Field(default="WH_NORTH", description="Warehouse/store identifier (e.g. WH_NORTH)")
    horizon_days: int = Field(default=14, ge=1, le=30, description="Forecast horizon in days (7, 14, or 30)")
    current_inventory: Optional[float] = Field(default=None, ge=0, description="Override on-hand inventory units")
    lead_time_days: int = Field(default=7, ge=1, le=30, description="Supplier replenishment lead time in days")
    service_level_z: float = Field(default=1.65, ge=0.5, le=3.0, description="Safety-stock z-factor (1.65 ~ 95% service)")
    promo_override: Optional[bool] = Field(default=None, description="Force promo on/off for what-if simulation")
    price_multiplier: float = Field(default=1.0, ge=0.5, le=2.0, description="Price multiplier for elasticity simulation")


class DriftObservation(BaseModel):
    actual_sales: float = Field(..., ge=0)
    predicted_p50: float = Field(..., ge=0)


class DriftCheckRequest(BaseModel):
    observations: Optional[List[DriftObservation]] = Field(
        default=None,
        description="Optional list of recent (actual_sales, predicted_p50) pairs. Defaults to holdout window tail.",
    )
    window_days: int = Field(default=14, ge=7, le=60, description="Recent window length for drift evaluation")
    warning_threshold_pct: float = Field(default=15.0, ge=1.0, description="Relative WMAPE increase (%) for warning")
    critical_threshold_pct: float = Field(default=30.0, ge=1.0, description="Relative WMAPE increase (%) for drift alert")


@app.get("/health")
def health_check() -> dict:
    state.ensure_loaded()
    model_ready = state.xgb_bundle is not None
    sku_count = int(state.history_df["sku_id"].nunique()) if state.history_df is not None else 0
    store_count = int(state.history_df["store_id"].nunique()) if state.history_df is not None else 0
    return {
        "status": "healthy" if model_ready else "degraded",
        "model_loaded": model_ready,
        "available_skus": sku_count,
        "available_warehouses": store_count,
        "artifact_total_mb": state.metrics.get("artifacts", {}).get("total_mb"),
        "benchmark_wmape_pct": state.metrics.get("models", {}).get("xgboost_quantile", {}).get("wmape"),
    }


@app.post("/forecast")
def generate_forecast(req: ForecastRequest) -> dict:
    t0 = time.perf_counter()
    state.ensure_loaded()
    if state.xgb_bundle is None or state.history_df is None:
        raise HTTPException(status_code=503, detail="Model artifacts or history dataset not loaded. Run `python -m src.model`.")

    try:
        fc_df = forecast_sku_horizon(
            history_df=state.history_df,
            sku_id=req.sku_id,
            store_id=req.store_id,
            horizon_days=req.horizon_days,
            xgb_bundle=state.xgb_bundle,
            promo_override=req.promo_override,
            price_multiplier=req.price_multiplier,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    pair_hist = state.history_df[
        (state.history_df["sku_id"] == req.sku_id) & (state.history_df["store_id"] == req.store_id)
    ].sort_values("date")
    last_row = pair_hist.iloc[-1]
    on_hand = float(req.current_inventory) if req.current_inventory is not None else float(last_row["inventory_level"])
    unit_price = float(last_row["price"]) * req.price_multiplier
    unit_cost = float(last_row["unit_cost"]) if "unit_cost" in pair_hist.columns else unit_price * 0.58

    inv_rec = compute_inventory_recommendations(
        p50_daily=fc_df["p50"].to_numpy(),
        p90_daily=fc_df["p90"].to_numpy(),
        current_inventory=on_hand,
        unit_price=unit_price,
        unit_cost=unit_cost,
        lead_time_days=req.lead_time_days,
        service_level_z=req.service_level_z,
    )

    fc_records = fc_df.copy()
    fc_records["date"] = fc_records["date"].dt.strftime("%Y-%m-%d")
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "sku_id": req.sku_id,
        "store_id": req.store_id,
        "horizon_days": req.horizon_days,
        "latency_ms": latency_ms,
        "forecast": fc_records.to_dict(orient="records"),
        "inventory_recommendation": inv_rec,
    }


@app.post("/drift-check")
def drift_check(req: DriftCheckRequest) -> dict:
    t0 = time.perf_counter()
    state.ensure_loaded()
    baseline_wmape = state.metrics.get("models", {}).get("xgboost_quantile", {}).get("wmape")

    if req.observations and len(req.observations) > 0:
        actuals = np.array([o.actual_sales for o in req.observations], dtype=np.float64)
        preds = np.array([o.predicted_p50 for o in req.observations], dtype=np.float64)
        recent_wmape = round(wmape(actuals, preds), 2)
        if baseline_wmape is None:
            baseline_wmape = recent_wmape
        source = "custom_observations"
        sample_count = len(actuals)
    else:
        if state.holdout_df is None or baseline_wmape is None:
            raise HTTPException(status_code=503, detail="Holdout predictions not found. Run `python -m src.model`.")
        hd = state.holdout_df.copy()
        hd["date"] = pd.to_datetime(hd["date"])
        max_date = hd["date"].max()
        cutoff = max_date - pd.Timedelta(days=req.window_days - 1)
        recent = hd[hd["date"] >= cutoff]
        recent_wmape = round(wmape(recent["sales"].to_numpy(), recent["xgb_p50"].to_numpy()), 2)
        source = f"holdout_last_{req.window_days}d"
        sample_count = int(len(recent))

    rel_change_pct = round(
        100.0 * (recent_wmape - baseline_wmape) / max(baseline_wmape, 1e-6),
        2,
    )
    if rel_change_pct >= req.critical_threshold_pct:
        status = "DRIFT_DETECTED"
        action = "Trigger model retraining pipeline and inspect promo/pricing shifts."
    elif rel_change_pct >= req.warning_threshold_pct:
        status = "WARNING"
        action = "Monitor rolling forecast bias closely over the next 7 days."
    else:
        status = "HEALTHY"
        action = "No retraining required; error remains within expected SLA band."

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "status": status,
        "source": source,
        "sample_count": sample_count,
        "baseline_wmape_pct": round(float(baseline_wmape), 2),
        "recent_wmape_pct": recent_wmape,
        "relative_error_change_pct": rel_change_pct,
        "recommended_action": action,
        "latency_ms": latency_ms,
    }
