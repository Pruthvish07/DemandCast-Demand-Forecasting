"""
DemandCast Multi-Horizon Probabilistic Forecasting Engine
Trains and evaluates:
  1. Statistical Baselines (Seasonal Naive 7d, Moving Average 28d)
  2. XGBoost Quantile Forecaster (P10 / P50 / P90)
  3. Lightweight PyTorch LSTM Quantile Forecaster (Pinball Loss, P10 / P50 / P90)

Also computes inventory safety-stock recommendations (reorder point,
stockout risk, excess working capital) and exports compact artifacts to models/.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.data_loader import (
    CATEGORIES,
    FEATURE_COLUMNS,
    STORES,
    engineer_features,
    export_sample_demand_batch,
    generate_synthetic_demand_data,
    load_dataset,
    DEFAULT_FULL_DATASET_PATH,
    SAMPLE_BATCH_PATH,
)

MODELS_DIR = Path("models")
METRICS_PATH = MODELS_DIR / "benchmark_metrics.json"
XGB_BUNDLE_PATH = MODELS_DIR / "xgb_quantile_bundle.joblib"
LSTM_WEIGHTS_PATH = MODELS_DIR / "lstm_quantile.pt"
META_PATH = MODELS_DIR / "model_metadata.joblib"
HOLDOUT_PREDS_PATH = MODELS_DIR / "holdout_predictions.parquet"

QUANTILES = (0.10, 0.50, 0.90)
LSTM_FEATURES = [
    "sales",
    "price_ratio",
    "is_promo",
    "is_holiday",
    "web_search_trend",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
]


def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Mean Absolute Percentage Error (returns percentage, e.g. 12.5)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    denom = np.sum(np.abs(y_true))
    if denom < 1e-8:
        return 0.0
    return float(100.0 * np.sum(np.abs(y_true - y_pred)) / denom)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def pinball_loss_np(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    err = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "wmape": round(wmape(y_true, y_pred), 2),
        "mae": round(mae(y_true, y_pred), 2),
        "rmse": round(rmse(y_true, y_pred), 2),
    }


class QuantileLSTM(nn.Module):
    """Lightweight PyTorch LSTM outputting P10, P50, and P90 forecasts."""

    def __init__(self, input_size: int, hidden_size: int = 48, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 3),  # P10, P50, P90
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        preds = self.head(last)
        return preds


def _pinball_loss_torch(preds: torch.Tensor, target: torch.Tensor, quantiles=(0.10, 0.50, 0.90)) -> torch.Tensor:
    loss = 0.0
    for idx, q in enumerate(quantiles):
        err = target - preds[:, idx]
        loss = loss + torch.mean(torch.maximum(q * err, (q - 1.0) * err))
    return loss / len(quantiles)


def _train_xgb_quantiles(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> Dict[str, XGBRegressor]:
    """Train P10, P50, and P90 XGBoost quantile regressors."""
    models: Dict[str, XGBRegressor] = {}
    for q, label in zip(QUANTILES, ("p10", "p50", "p90")):
        model = XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=q,
            n_estimators=260,
            max_depth=6,
            learning_rate=0.055,
            subsample=0.82,
            colsample_bytree=0.82,
            min_child_weight=5,
            reg_alpha=0.2,
            reg_lambda=1.5,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        models[label] = model
    return models


def _build_lstm_sequences(
    df_feat: pd.DataFrame,
    seq_len: int = 21,
    cutoff_date: pd.Timestamp | None = None,
    max_train_samples: int = 18000,
    max_test_samples: int = 6000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler, float, float]:
    """Build sliding-window sequences per (sku_id, store_id) for LSTM training."""
    rng = np.random.default_rng(seed)
    df_sorted = df_feat.sort_values(["sku_id", "store_id", "date"]).reset_index(drop=True)

    # Fit scaler on training portion only
    train_mask = df_sorted["date"] < cutoff_date if cutoff_date is not None else np.ones(len(df_sorted), dtype=bool)
    scaler = StandardScaler()
    scaler.fit(df_sorted.loc[train_mask, LSTM_FEATURES].to_numpy(dtype=np.float32))
    y_mean = float(df_sorted.loc[train_mask, "sales"].mean())
    y_std = float(df_sorted.loc[train_mask, "sales"].std() + 1e-6)

    X_tr, y_tr, X_te, y_te = [], [], [], []
    for _, grp in df_sorted.groupby(["sku_id", "store_id"], sort=False):
        feats = scaler.transform(grp[LSTM_FEATURES].to_numpy(dtype=np.float32))
        y_vals = grp["sales"].to_numpy(dtype=np.float32)
        d_vals = grp["date"].to_numpy()
        n = len(grp)
        if n <= seq_len:
            continue
        for i in range(seq_len, n):
            seq = feats[i - seq_len : i]
            # Inject target-day known exogenous drivers (promo, holiday, price_ratio, calendar)
            # into the final step's driver slots via copying shifted signals for realism
            step_x = seq.copy()
            step_x[-1, 1:] = feats[i, 1:]
            if cutoff_date is not None and pd.Timestamp(d_vals[i]) >= cutoff_date:
                X_te.append(step_x)
                y_te.append(y_vals[i])
            else:
                X_tr.append(step_x)
                y_tr.append(y_vals[i])

    X_tr_arr = np.asarray(X_tr, dtype=np.float32)
    y_tr_arr = np.asarray(y_tr, dtype=np.float32)
    X_te_arr = np.asarray(X_te, dtype=np.float32)
    y_te_arr = np.asarray(y_te, dtype=np.float32)

    if len(X_tr_arr) > max_train_samples:
        idx = rng.choice(len(X_tr_arr), size=max_train_samples, replace=False)
        X_tr_arr, y_tr_arr = X_tr_arr[idx], y_tr_arr[idx]
    if len(X_te_arr) > max_test_samples:
        idx = rng.choice(len(X_te_arr), size=max_test_samples, replace=False)
        X_te_arr, y_te_arr = X_te_arr[idx], y_te_arr[idx]

    return X_tr_arr, y_tr_arr, X_te_arr, y_te_arr, scaler, y_mean, y_std


def _train_lstm_quantile(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_mean: float,
    y_std: float,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 2.5e-3,
) -> Tuple[QuantileLSTM, np.ndarray]:
    """Train compact PyTorch LSTM quantile forecaster on CPU."""
    torch.manual_seed(42)
    device = torch.device("cpu")
    model = QuantileLSTM(input_size=X_train.shape[2], hidden_size=48, num_layers=2, dropout=0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    y_tr_scaled = (y_train - y_mean) / y_std
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_tr_scaled))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            preds = model(bx)
            loss = _pinball_loss_torch(preds, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        raw_preds = model(torch.from_numpy(X_test)).numpy()
    preds_unscaled = np.maximum(0.0, raw_preds * y_std + y_mean)
    preds_unscaled = np.sort(preds_unscaled, axis=1)  # enforce P10 <= P50 <= P90
    return model, preds_unscaled


def compute_inventory_recommendations(
    p50_daily: np.ndarray,
    p90_daily: np.ndarray,
    current_inventory: float,
    unit_price: float,
    unit_cost: float,
    lead_time_days: int = 7,
    service_level_z: float = 1.65,
    holding_cost_rate_annual: float = 0.22,
) -> Dict[str, Any]:
    """
    Compute probabilistic safety stock, reorder point, stockout risk,
    and excess working capital over the forecast horizon.
    """
    horizon = len(p50_daily)
    p50_daily = np.asarray(p50_daily, dtype=np.float64)
    p90_daily = np.asarray(p90_daily, dtype=np.float64)

    # Approximate daily forecast std from (P90 - P50) / 1.2816
    daily_std = np.maximum((p90_daily - p50_daily) / 1.2816, 1.0)
    lt = min(lead_time_days, horizon)
    lt_demand = float(np.sum(p50_daily[:lt]))
    lt_std = float(np.sqrt(np.sum(daily_std[:lt] ** 2)))

    safety_stock = float(service_level_z * lt_std)
    reorder_point = float(lt_demand + safety_stock)
    horizon_demand = float(np.sum(p50_daily))

    # Probability of stockout during lead time assuming normal forecast error
    z_current = (current_inventory - lt_demand) / max(lt_std, 1e-6)
    stockout_prob = 0.5 * math.erfc(z_current / math.sqrt(2.0))
    stockout_prob_pct = round(float(np.clip(stockout_prob * 100.0, 0.1, 99.9)), 1)

    shortfall_units = max(0.0, reorder_point - current_inventory)
    excess_units = max(0.0, current_inventory - (horizon_demand + safety_stock))
    recommended_order = max(0.0, (horizon_demand + safety_stock) - current_inventory) if current_inventory < reorder_point else 0.0

    # Financial impact estimates
    margin = max(unit_price - unit_cost, unit_price * 0.25)
    expected_stockout_cost = shortfall_units * margin * (stockout_prob)
    excess_working_capital = excess_units * unit_cost
    holding_cost_horizon = excess_working_capital * holding_cost_rate_annual * (horizon / 365.0)

    if current_inventory < lt_demand:
        status = "CRITICAL — Reorder Immediately"
    elif current_inventory < reorder_point:
        status = "LOW — Schedule Replenishment"
    elif excess_units > horizon_demand * 0.25:
        status = "OVERSTOCK — Defer Orders"
    else:
        status = "HEALTHY — Within Target Band"

    return {
        "lead_time_days": lead_time_days,
        "service_level_z": round(service_level_z, 2),
        "current_inventory": round(float(current_inventory), 1),
        "lead_time_demand": round(lt_demand, 1),
        "horizon_demand_p50": round(horizon_demand, 1),
        "safety_stock": round(safety_stock, 1),
        "reorder_point": round(reorder_point, 1),
        "recommended_order_qty": round(recommended_order, 1),
        "stockout_risk_pct": stockout_prob_pct,
        "excess_units": round(excess_units, 1),
        "excess_working_capital": round(excess_working_capital, 2),
        "expected_stockout_cost": round(expected_stockout_cost, 2),
        "holding_cost_horizon": round(holding_cost_horizon, 2),
        "status": status,
    }


def forecast_sku_horizon(
    history_df: pd.DataFrame,
    sku_id: str,
    store_id: str,
    horizon_days: int = 14,
    xgb_bundle: Dict[str, XGBRegressor] | None = None,
    promo_override: bool | None = None,
    price_multiplier: float = 1.0,
) -> pd.DataFrame:
    """
    Generate recursive multi-horizon P10/P50/P90 forecasts for a given
    (sku_id, store_id) and horizon (7, 14, or 30 days).
    """
    if xgb_bundle is None:
        xgb_bundle = joblib.load(XGB_BUNDLE_PATH)

    sub = history_df[
        (history_df["sku_id"] == sku_id) & (history_df["store_id"] == store_id)
    ].copy()
    if sub.empty:
        raise ValueError(f"No history found for sku_id={sku_id}, store_id={store_id}")

    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub.sort_values("date").reset_index(drop=True)

    last_row = sub.iloc[-1]
    last_date = pd.Timestamp(last_row["date"])
    base_price = float(last_row["price"]) * price_multiplier
    comp_price = float(last_row["competitor_price"])
    cat_name = str(last_row["category"])
    cat_code = [c[0] for c in CATEGORIES].index(cat_name) if cat_name in [c[0] for c in CATEGORIES] else 0
    store_code = STORES.index(store_id) if store_id in STORES else 0
    sku_base = float(sub["sales"].mean())
    base_buzz = float(sub["web_search_trend"].tail(7).mean())
    base_inv = float(last_row["inventory_level"])

    sales_buffer = list(sub["sales"].astype(float).to_numpy())
    future_rows = []
    holidays = {
        (1, 1), (1, 2), (2, 14), (4, 14), (5, 1), (7, 4),
        (8, 15), (10, 31), (11, 24), (11, 25), (11, 26),
        (12, 23), (12, 24), (12, 25), (12, 26), (12, 31),
    }

    for step in range(1, horizon_days + 1):
        f_date = last_date + pd.Timedelta(days=step)
        dow = f_date.dayofweek
        month = f_date.month
        doy = f_date.dayofyear
        is_hol = 1 if (month, f_date.day) in holidays else 0
        if promo_override is not None:
            is_pr = 1 if promo_override else 0
        else:
            is_pr = 1 if (step % 14 in (4, 5, 6)) else 0

        eff_price = base_price * (0.86 if is_pr and promo_override is None else 1.0)
        price_ratio = eff_price / max(comp_price, 0.01)
        buzz = min(100.0, max(5.0, base_buzz + (14.0 if is_pr else 0.0) + (18.0 if is_hol else 0.0)))

        lag_7 = sales_buffer[-7] if len(sales_buffer) >= 7 else sku_base
        lag_14 = sales_buffer[-14] if len(sales_buffer) >= 14 else sku_base
        lag_28 = sales_buffer[-28] if len(sales_buffer) >= 28 else sku_base

        r7 = sales_buffer[-7:] if len(sales_buffer) >= 7 else sales_buffer
        r14 = sales_buffer[-14:] if len(sales_buffer) >= 14 else sales_buffer
        r28 = sales_buffer[-28:] if len(sales_buffer) >= 28 else sales_buffer

        feat_dict = {
            "price": eff_price,
            "competitor_price": comp_price,
            "price_ratio": price_ratio,
            "is_promo": is_pr,
            "is_holiday": is_hol,
            "web_search_trend": buzz,
            "inventory_level": max(0.0, base_inv),
            "lag_7": lag_7,
            "lag_14": lag_14,
            "lag_28": lag_28,
            "rolling_mean_7": float(np.mean(r7)),
            "rolling_std_7": float(np.std(r7)) if len(r7) > 1 else 0.0,
            "rolling_mean_14": float(np.mean(r14)),
            "rolling_std_14": float(np.std(r14)) if len(r14) > 1 else 0.0,
            "rolling_mean_28": float(np.mean(r28)),
            "rolling_std_28": float(np.std(r28)) if len(r28) > 1 else 0.0,
            "dow_sin": float(np.sin(2 * np.pi * dow / 7.0)),
            "dow_cos": float(np.cos(2 * np.pi * dow / 7.0)),
            "month_sin": float(np.sin(2 * np.pi * month / 12.0)),
            "month_cos": float(np.cos(2 * np.pi * month / 12.0)),
            "doy_sin": float(np.sin(2 * np.pi * doy / 365.25)),
            "doy_cos": float(np.cos(2 * np.pi * doy / 365.25)),
            "is_weekend": int(dow >= 5),
            "category_code": cat_code,
            "store_code": store_code,
            "sku_base_demand": sku_base,
        }
        X_step = pd.DataFrame([feat_dict])[FEATURE_COLUMNS]
        p10 = float(max(0.0, xgb_bundle["p10"].predict(X_step)[0]))
        p50 = float(max(0.0, xgb_bundle["p50"].predict(X_step)[0]))
        p90 = float(max(0.0, xgb_bundle["p90"].predict(X_step)[0]))

        # Enforce monotonicity and slight horizon uncertainty widening
        horizon_scale = 1.0 + 0.012 * (step - 1)
        p10, p50, p90 = sorted([p10, p50, p90])
        spread_lo = (p50 - p10) * horizon_scale
        spread_hi = (p90 - p50) * horizon_scale
        p10 = max(0.0, p50 - spread_lo)
        p90 = p50 + spread_hi

        sales_buffer.append(p50)
        base_inv = max(0.0, base_inv - p50)
        future_rows.append(
            {
                "date": f_date,
                "horizon_day": step,
                "p10": round(p10, 1),
                "p50": round(p50, 1),
                "p90": round(p90, 1),
                "is_promo": is_pr,
                "is_holiday": is_hol,
                "price": round(eff_price, 2),
                "competitor_price": round(comp_price, 2),
            }
        )

    return pd.DataFrame(future_rows)


def train_and_evaluate(
    data_path: str | Path = DEFAULT_FULL_DATASET_PATH,
    holdout_days: int = 60,
) -> Dict[str, Any]:
    """Full end-to-end training, evaluation, and artifact export pipeline."""
    t0 = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load or generate data
    if not Path(data_path).exists():
        raw_df = generate_synthetic_demand_data(save_path=data_path)
    else:
        raw_df = load_dataset(data_path)
    export_sample_demand_batch(raw_df, save_path=SAMPLE_BATCH_PATH)

    # 2. Feature engineering
    feat_df = engineer_features(raw_df, drop_na=True)
    max_date = feat_df["date"].max()
    cutoff_date = max_date - pd.Timedelta(days=holdout_days - 1)

    train_df = feat_df[feat_df["date"] < cutoff_date].copy()
    test_df = feat_df[feat_df["date"] >= cutoff_date].copy()

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["sales"].to_numpy(dtype=np.float32)
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["sales"].to_numpy(dtype=np.float32)

    # 3. Statistical Baselines
    sn_preds = test_df["lag_7"].to_numpy(dtype=np.float32)
    ma_preds = test_df["rolling_mean_28"].to_numpy(dtype=np.float32)
    sn_metrics = compute_metrics(y_test, sn_preds)
    ma_metrics = compute_metrics(y_test, ma_preds)

    # 4. XGBoost Quantile Models
    xgb_models = _train_xgb_quantiles(X_train, y_train, X_test, y_test)
    xgb_p10 = np.maximum(0.0, xgb_models["p10"].predict(X_test))
    xgb_p50 = np.maximum(0.0, xgb_models["p50"].predict(X_test))
    xgb_p90 = np.maximum(0.0, xgb_models["p90"].predict(X_test))
    xgb_sorted = np.sort(np.vstack([xgb_p10, xgb_p50, xgb_p90]).T, axis=1)
    xgb_p10, xgb_p50, xgb_p90 = xgb_sorted[:, 0], xgb_sorted[:, 1], xgb_sorted[:, 2]
    xgb_metrics = compute_metrics(y_test, xgb_p50)
    xgb_coverage = round(float(np.mean((y_test >= xgb_p10) & (y_test <= xgb_p90)) * 100.0), 1)

    # 5. PyTorch LSTM Quantile Model
    X_tr_seq, y_tr_seq, X_te_seq, y_te_seq, lstm_scaler, y_mean, y_std = _build_lstm_sequences(
        feat_df, seq_len=21, cutoff_date=cutoff_date
    )
    lstm_model, lstm_preds = _train_lstm_quantile(
        X_tr_seq, y_tr_seq, X_te_seq, y_te_seq, y_mean=y_mean, y_std=y_std, epochs=12
    )
    lstm_p10, lstm_p50, lstm_p90 = lstm_preds[:, 0], lstm_preds[:, 1], lstm_preds[:, 2]
    lstm_metrics = compute_metrics(y_te_seq, lstm_p50)
    lstm_coverage = round(float(np.mean((y_te_seq >= lstm_p10) & (y_te_seq <= lstm_p90)) * 100.0), 1)

    # 6. Multi-horizon breakdown (7d, 14d, 30d) using holdout window slices
    horizon_breakdown = {}
    for h in (7, 14, 30):
        h_end = cutoff_date + pd.Timedelta(days=h - 1)
        h_mask = (test_df["date"] >= cutoff_date) & (test_df["date"] <= h_end)
        yt = y_test[h_mask]
        horizon_breakdown[f"{h}d"] = {
            "seasonal_naive": compute_metrics(yt, sn_preds[h_mask]),
            "moving_average_28d": compute_metrics(yt, ma_preds[h_mask]),
            "xgboost_p50": compute_metrics(yt, xgb_p50[h_mask]),
            "wmape_reduction_vs_seasonal_naive_pct": round(
                100.0 * (wmape(yt, sn_preds[h_mask]) - wmape(yt, xgb_p50[h_mask])) / max(wmape(yt, sn_preds[h_mask]), 1e-6),
                2,
            ),
        }

    # Best baseline & verified WMAPE reduction
    baseline_wmape = min(sn_metrics["wmape"], ma_metrics["wmape"])
    best_baseline_name = "Moving Average (28d)" if ma_metrics["wmape"] <= sn_metrics["wmape"] else "Seasonal Naive (7d)"
    xgb_reduction_vs_sn = round(100.0 * (sn_metrics["wmape"] - xgb_metrics["wmape"]) / max(sn_metrics["wmape"], 1e-6), 2)
    xgb_reduction_vs_best = round(100.0 * (baseline_wmape - xgb_metrics["wmape"]) / max(baseline_wmape, 1e-6), 2)
    lstm_reduction_vs_sn = round(100.0 * (sn_metrics["wmape"] - lstm_metrics["wmape"]) / max(sn_metrics["wmape"], 1e-6), 2)

    # 7. Save compact artifacts
    joblib.dump(xgb_models, XGB_BUNDLE_PATH, compress=3)
    torch.save(
        {
            "state_dict": lstm_model.state_dict(),
            "input_size": int(X_tr_seq.shape[2]),
            "hidden_size": 48,
            "num_layers": 2,
            "seq_len": 21,
            "lstm_features": LSTM_FEATURES,
            "scaler_mean": lstm_scaler.mean_.astype(np.float32),
            "scaler_scale": lstm_scaler.scale_.astype(np.float32),
            "y_mean": y_mean,
            "y_std": y_std,
        },
        LSTM_WEIGHTS_PATH,
    )

    # Save compact holdout predictions for dashboard charts & drift monitor
    holdout_df = test_df[["date", "sku_id", "store_id", "category", "sales", "price", "competitor_price", "unit_cost", "is_promo", "is_holiday", "inventory_level"]].copy()
    holdout_df["pred_seasonal_naive"] = np.round(sn_preds, 2)
    holdout_df["pred_ma28"] = np.round(ma_preds, 2)
    holdout_df["xgb_p10"] = np.round(xgb_p10, 2)
    holdout_df["xgb_p50"] = np.round(xgb_p50, 2)
    holdout_df["xgb_p90"] = np.round(xgb_p90, 2)
    holdout_df.to_parquet(HOLDOUT_PREDS_PATH, index=False)

    # Compute artifact sizes
    artifact_sizes_mb = {}
    total_mb = 0.0
    for p in (XGB_BUNDLE_PATH, LSTM_WEIGHTS_PATH, HOLDOUT_PREDS_PATH):
        sz = p.stat().st_size / (1024 * 1024)
        artifact_sizes_mb[p.name] = round(sz, 3)
        total_mb += sz

    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "categories": [c[0] for c in CATEGORIES],
        "stores": STORES,
        "sku_count": int(raw_df["sku_id"].nunique()),
        "series_count": int(raw_df.groupby(["sku_id", "store_id"]).ngroups),
        "n_rows": int(len(raw_df)),
        "date_range": [str(raw_df["date"].min().date()), str(raw_df["date"].max().date())],
        "holdout_cutoff": str(cutoff_date.date()),
        "holdout_days": holdout_days,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "feature_means": {col: round(float(train_df[col].mean()), 4) for col in FEATURE_COLUMNS},
        "feature_stds": {col: round(float(train_df[col].std() + 1e-6), 4) for col in FEATURE_COLUMNS},
    }
    joblib.dump(metadata, META_PATH, compress=3)

    # 8. Build benchmark metrics JSON
    elapsed = round(time.perf_counter() - t0, 2)
    benchmark = {
        "dataset": {
            "rows": metadata["n_rows"],
            "skus": metadata["sku_count"],
            "warehouses": len(STORES),
            "sku_store_series": metadata["series_count"],
            "date_range": metadata["date_range"],
            "holdout_cutoff": metadata["holdout_cutoff"],
            "holdout_days": holdout_days,
        },
        "models": {
            "seasonal_naive_7d": sn_metrics,
            "moving_average_28d": ma_metrics,
            "xgboost_quantile": {
                **xgb_metrics,
                "p10_p90_coverage_pct": xgb_coverage,
                "pinball_p10": round(pinball_loss_np(y_test, xgb_p10, 0.10), 2),
                "pinball_p50": round(pinball_loss_np(y_test, xgb_p50, 0.50), 2),
                "pinball_p90": round(pinball_loss_np(y_test, xgb_p90, 0.90), 2),
            },
            "pytorch_lstm_quantile": {
                **lstm_metrics,
                "p10_p90_coverage_pct": lstm_coverage,
                "pinball_p10": round(pinball_loss_np(y_te_seq, lstm_p10, 0.10), 2),
                "pinball_p50": round(pinball_loss_np(y_te_seq, lstm_p50, 0.50), 2),
                "pinball_p90": round(pinball_loss_np(y_te_seq, lstm_p90, 0.90), 2),
            },
        },
        "improvements": {
            "best_baseline": best_baseline_name,
            "xgboost_wmape_reduction_vs_seasonal_naive_pct": xgb_reduction_vs_sn,
            "xgboost_wmape_reduction_vs_best_baseline_pct": xgb_reduction_vs_best,
            "lstm_wmape_reduction_vs_seasonal_naive_pct": lstm_reduction_vs_sn,
        },
        "horizons": horizon_breakdown,
        "artifacts": {
            "files_mb": artifact_sizes_mb,
            "total_mb": round(total_mb, 3),
        },
        "training_time_sec": elapsed,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2)

    return benchmark


if __name__ == "__main__":
    results = train_and_evaluate()
    print(json.dumps(results, indent=2))
