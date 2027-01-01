"""
DemandCast Data Pipeline
Generates or loads multi-SKU, multi-warehouse retail/FMCG daily demand data,
engineers lag/rolling/cyclical features, and exports a compact sample batch.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple, List

import numpy as np
import pandas as pd

DATA_DIR = Path("data")
DEFAULT_FULL_DATASET_PATH = DATA_DIR / "demand_history.csv"
SAMPLE_BATCH_PATH = DATA_DIR / "sample_demand_batch.csv"

CATEGORIES = [
    ("Beverages", 4.5, 1.8),
    ("Snacks", 3.8, 1.5),
    ("Dairy & Chilled", 5.2, 2.2),
    ("Personal Care", 9.5, 4.0),
    ("Household", 11.0, 4.8),
    ("Staples & Pantry", 6.4, 2.5),
]

STORES = ["WH_NORTH", "WH_SOUTH", "WH_EAST", "WH_WEST"]

FEATURE_COLUMNS: List[str] = [
    "price",
    "competitor_price",
    "price_ratio",
    "is_promo",
    "is_holiday",
    "web_search_trend",
    "inventory_level",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_14",
    "rolling_std_14",
    "rolling_mean_28",
    "rolling_std_28",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "category_code",
    "store_code",
    "sku_base_demand",
]


def _build_holiday_calendar(dates: pd.DatetimeIndex) -> np.ndarray:
    """Create a realistic retail holiday indicator array."""
    md = [(d.month, d.day) for d in dates]
    fixed_holidays = {
        (1, 1), (1, 2), (2, 14), (4, 14), (5, 1), (7, 4),
        (8, 15), (10, 31), (11, 24), (11, 25), (11, 26),
        (12, 23), (12, 24), (12, 25), (12, 26), (12, 31),
    }
    is_holiday = np.array([1 if pair in fixed_holidays else 0 for pair in md], dtype=np.int8)
    # Include Black Friday / festive week surges
    for i, d in enumerate(dates):
        if d.month == 11 and d.weekday() == 4 and 22 <= d.day <= 28:
            is_holiday[i] = 1
        elif d.month == 12 and 20 <= d.day <= 26:
            is_holiday[i] = 1
    return is_holiday


def generate_synthetic_demand_data(
    n_skus: int = 100,
    n_days: int = 450,
    start_date: str = "2025-09-01",
    seed: int = 42,
    save_path: str | Path | None = DEFAULT_FULL_DATASET_PATH,
) -> pd.DataFrame:
    """
    Generate a realistic multi-SKU, multi-warehouse FMCG daily sales dataset.
    Includes 100 distinct SKUs across 4 warehouses (10 flagship SKUs stocked
    across all 4 warehouses + 90 regional SKUs => 130 SKU-store series).
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")
    t = np.arange(n_days, dtype=np.float32)
    dow = dates.dayofweek.to_numpy()
    doy = dates.dayofyear.to_numpy()
    is_holiday = _build_holiday_calendar(dates)

    # Global seasonal & macro signals
    weekly_wave = np.where(dow >= 5, 1.18, np.where(dow == 4, 1.10, 0.96)).astype(np.float32)
    annual_wave = (1.0 + 0.14 * np.sin(2.0 * np.pi * (doy - 80) / 365.25)).astype(np.float32)

    # Build SKU catalog
    sku_catalog = []
    for i in range(1, n_skus + 1):
        cat_name, base_price, unit_cost = CATEGORIES[(i - 1) % len(CATEGORIES)]
        sku_price = float(np.round(base_price * rng.uniform(0.75, 1.35), 2))
        sku_cost = float(np.round(sku_price * rng.uniform(0.48, 0.68), 2))
        base_demand = float(rng.uniform(22, 130))
        promo_lift = float(rng.uniform(0.45, 0.95))
        holiday_lift = float(rng.uniform(0.40, 1.05))
        price_elasticity = float(rng.uniform(-1.9, -0.9))
        trend_slope = float(rng.uniform(-0.00025, 0.00055))
        sku_catalog.append(
            {
                "sku_id": f"SKU_{i:03d}",
                "category": cat_name,
                "base_price": sku_price,
                "unit_cost": sku_cost,
                "base_demand": base_demand,
                "promo_lift": promo_lift,
                "holiday_lift": holiday_lift,
                "price_elasticity": price_elasticity,
                "trend_slope": trend_slope,
            }
        )

    # Assign warehouses: first 10 SKUs stocked in all 4 warehouses (flagships),
    # remaining 90 SKUs distributed round-robin across 4 warehouses.
    pairs: List[Tuple[dict, str, float]] = []
    for idx, sku in enumerate(sku_catalog):
        if idx < 10:
            for s_idx, store in enumerate(STORES):
                store_mult = [1.18, 1.02, 0.92, 0.88][s_idx]
                pairs.append((sku, store, store_mult))
        else:
            s_idx = idx % len(STORES)
            store_mult = [1.12, 1.00, 0.94, 0.90][s_idx]
            pairs.append((sku, STORES[s_idx], store_mult))

    frames = []
    for sku, store_id, store_mult in pairs:
        base = sku["base_demand"] * store_mult
        bp = sku["base_price"]

        # Promotions: irregular ~12% probability, clustered in 3-5 day promo bursts
        is_promo = np.zeros(n_days, dtype=np.int8)
        d = 0
        while d < n_days:
            if rng.random() < 0.032:
                dur = int(rng.integers(3, 6))
                is_promo[d : min(d + dur, n_days)] = 1
                d += dur + int(rng.integers(5, 14))
            else:
                d += 1

        # Pricing & competitor pricing
        price_noise = rng.normal(0.0, 0.025, size=n_days)
        price = bp * (1.0 + price_noise - 0.16 * is_promo)
        price = np.round(np.clip(price, bp * 0.68, bp * 1.25), 2)

        comp_drift = np.cumsum(rng.normal(0.0, 0.004, size=n_days))
        comp_drift = np.clip(comp_drift, -0.10, 0.12)
        comp_promo = (rng.random(n_days) < 0.08).astype(np.float32)
        competitor_price = bp * (1.01 + comp_drift - 0.11 * comp_promo)
        competitor_price = np.round(np.clip(competitor_price, bp * 0.72, bp * 1.30), 2)

        # Web search trend (0-100 index) reflecting seasonality, promo buzz & random demand waves
        latent_buzz = np.zeros(n_days, dtype=np.float32)
        eps = rng.normal(0, 1, size=n_days).astype(np.float32)
        for day in range(1, n_days):
            latent_buzz[day] = 0.72 * latent_buzz[day - 1] + 0.28 * eps[day]
        web_search_trend = (
            48.0
            + 12.0 * (annual_wave - 1.0) * 5.0
            + 18.0 * is_promo
            + 22.0 * is_holiday
            + 10.0 * latent_buzz
            + rng.normal(0, 2.5, size=n_days)
        )
        web_search_trend = np.round(np.clip(web_search_trend, 5.0, 100.0), 1)

        # Demand formula with interpretable causal drivers
        price_ratio = price / np.maximum(competitor_price, 0.01)
        price_effect = np.power(price_ratio, sku["price_elasticity"])
        promo_effect = 1.0 + sku["promo_lift"] * is_promo
        holiday_effect = 1.0 + sku["holiday_lift"] * is_holiday
        trend_effect = 1.0 + sku["trend_slope"] * t
        buzz_effect = 1.0 + 0.008 * (web_search_trend - 50.0)

        expected_sales = (
            base
            * weekly_wave
            * annual_wave
            * trend_effect
            * price_effect
            * promo_effect
            * holiday_effect
            * buzz_effect
        )
        # Mild heteroskedastic noise (~10% CV)
        noise = rng.normal(1.0, 0.095, size=n_days)
        sales = np.maximum(0, np.round(expected_sales * noise)).astype(np.int32)

        # Realistic inventory level with periodic replenishment cycles
        inv = np.zeros(n_days, dtype=np.int32)
        current_inv = int(base * rng.uniform(10, 16))
        reorder_pt = int(base * 7.5)
        order_qty = int(base * 14.0)
        for day in range(n_days):
            inv[day] = current_inv
            current_inv = max(0, current_inv - int(sales[day]))
            if current_inv <= reorder_pt:
                current_inv += int(order_qty * rng.uniform(0.85, 1.15))

        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "sku_id": sku["sku_id"],
                    "store_id": store_id,
                    "category": sku["category"],
                    "sales": sales,
                    "price": price,
                    "competitor_price": competitor_price,
                    "unit_cost": sku["unit_cost"],
                    "is_promo": is_promo,
                    "is_holiday": is_holiday,
                    "web_search_trend": web_search_trend,
                    "inventory_level": inv,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["sku_id", "store_id", "date"]).reset_index(drop=True)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df


def engineer_features(df: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    """
    Engineer lag features (7, 14, 28), rolling means/stds (7, 14, 28),
    price ratio, and cyclical calendar encodings per (sku_id, store_id).
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["sku_id", "store_id", "date"]).reset_index(drop=True)

    # Price ratio
    out["price_ratio"] = (out["price"] / out["competitor_price"].clip(lower=0.01)).astype(np.float32)

    grp = out.groupby(["sku_id", "store_id"], sort=False)["sales"]
    for lag in (7, 14, 28):
        out[f"lag_{lag}"] = grp.shift(lag).astype(np.float32)

    # Shifted by 1 to prevent target leakage
    shifted = grp.shift(1)
    for win in (7, 14, 28):
        out[f"rolling_mean_{win}"] = (
            shifted.groupby([out["sku_id"], out["store_id"]], sort=False)
            .rolling(win, min_periods=max(2, win // 2))
            .mean()
            .reset_index(level=[0, 1], drop=True)
            .astype(np.float32)
        )
        out[f"rolling_std_{win}"] = (
            shifted.groupby([out["sku_id"], out["store_id"]], sort=False)
            .rolling(win, min_periods=max(2, win // 2))
            .std()
            .fillna(0.0)
            .reset_index(level=[0, 1], drop=True)
            .astype(np.float32)
        )

    # Cyclical calendar encodings
    dow = out["date"].dt.dayofweek.to_numpy(dtype=np.float32)
    month = out["date"].dt.month.to_numpy(dtype=np.float32)
    doy = out["date"].dt.dayofyear.to_numpy(dtype=np.float32)

    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0).astype(np.float32)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0).astype(np.float32)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0).astype(np.float32)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0).astype(np.float32)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25).astype(np.float32)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25).astype(np.float32)
    out["is_weekend"] = (dow >= 5).astype(np.int8)

    # Stable categorical codes
    cat_names = [c[0] for c in CATEGORIES]
    cat_map = {name: idx for idx, name in enumerate(cat_names)}
    store_map = {name: idx for idx, name in enumerate(STORES)}
    out["category_code"] = out["category"].map(cat_map).fillna(0).astype(np.int8)
    out["store_code"] = out["store_id"].map(store_map).fillna(0).astype(np.int8)

    # SKU-store baseline demand (computed on first 75% or available rolling mean to avoid future leakage)
    sku_base = (
        out.groupby(["sku_id", "store_id"], sort=False)["sales"]
        .transform(lambda s: s.iloc[: max(30, int(len(s) * 0.75))].mean())
        .astype(np.float32)
    )
    out["sku_base_demand"] = sku_base

    if drop_na:
        out = out.dropna(subset=["lag_28", "rolling_mean_28"]).reset_index(drop=True)

    return out


def export_sample_demand_batch(
    df: pd.DataFrame,
    n_series: int = 12,
    tail_days: int = 120,
    save_path: str | Path = SAMPLE_BATCH_PATH,
) -> pd.DataFrame:
    """
    Export a compact, ready-to-test CSV batch (retained in git) for the live
    Streamlit dashboard and FastAPI demo endpoints.
    """
    # Select flagship SKUs across all 4 warehouses plus varied categories
    flagship = df[df["sku_id"].isin(["SKU_001", "SKU_002", "SKU_003", "SKU_004", "SKU_005"])]
    unique_pairs = (
        flagship[["sku_id", "store_id"]].drop_duplicates().head(n_series)
    )
    if len(unique_pairs) < n_series:
        extra = df[["sku_id", "store_id"]].drop_duplicates().head(n_series)
        unique_pairs = pd.concat([unique_pairs, extra]).drop_duplicates().head(n_series)

    batch = df.merge(unique_pairs, on=["sku_id", "store_id"], how="inner")
    max_date = pd.to_datetime(batch["date"]).max()
    cutoff = max_date - pd.Timedelta(days=tail_days - 1)
    batch = batch[pd.to_datetime(batch["date"]) >= cutoff].copy()
    batch = batch.sort_values(["sku_id", "store_id", "date"]).reset_index(drop=True)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(save_path, index=False)
    return batch


def load_dataset(filepath: str | Path = DEFAULT_FULL_DATASET_PATH) -> pd.DataFrame:
    """Load an existing CSV dataset or auto-generate the default synthetic dataset."""
    path = Path(filepath)
    if not path.exists():
        if path == DEFAULT_FULL_DATASET_PATH:
            return generate_synthetic_demand_data(save_path=path)
        raise FileNotFoundError(f"Dataset not found at: {path}")
    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


if __name__ == "__main__":
    raw = generate_synthetic_demand_data()
    sample = export_sample_demand_batch(raw)
    print(f"Generated full dataset: {raw.shape} ({raw['sku_id'].nunique()} SKUs, {raw['store_id'].nunique()} warehouses)")
    print(f"Exported sample batch: {sample.shape} -> {SAMPLE_BATCH_PATH}")
