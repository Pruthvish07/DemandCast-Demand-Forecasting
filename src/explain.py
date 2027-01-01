"""
DemandCast Explainability & Diagnostic Visualizations
Computes SHAP (TreeExplainer) global and local explanations for the XGBoost P50
forecaster and exports crisp Light-Theme charts to assets/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.data_loader import (
    DEFAULT_FULL_DATASET_PATH,
    FEATURE_COLUMNS,
    engineer_features,
    load_dataset,
)
from src.model import (
    HOLDOUT_PREDS_PATH,
    METRICS_PATH,
    XGB_BUNDLE_PATH,
    compute_inventory_recommendations,
)

ASSETS_DIR = Path("assets")
NAVY = "#1E3A8A"
BLUE = "#2563EB"
SKY = "#60A5FA"
SLATE = "#475569"
MUTED = "#94A3B8"
GREEN = "#059669"
AMBER = "#D97706"
RED = "#DC2626"
BG = "#FFFFFF"
CANVAS = "#F8FAFC"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.8, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=9)


def generate_shap_values(model, X_sample: pd.DataFrame) -> Tuple[shap.TreeExplainer, shap.Explanation]:
    """Compute SHAP values for the XGBoost demand forecaster."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)
    return explainer, shap_values


def export_all_diagnostics(sample_size: int = 800) -> list[str]:
    """Generate and save all diagnostic charts into assets/."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    saved_files: list[str] = []

    xgb_bundle = joblib.load(XGB_BUNDLE_PATH)
    p50_model = xgb_bundle["p50"]

    raw_df = load_dataset(DEFAULT_FULL_DATASET_PATH)
    feat_df = engineer_features(raw_df, drop_na=True)
    holdout_df = pd.read_parquet(HOLDOUT_PREDS_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    # Sample holdout rows for fast, representative SHAP explanations
    cutoff = pd.Timestamp(metrics["dataset"]["holdout_cutoff"])
    test_feat = feat_df[feat_df["date"] >= cutoff]
    if len(test_feat) > sample_size:
        X_sample = test_feat[FEATURE_COLUMNS].sample(n=sample_size, random_state=42)
    else:
        X_sample = test_feat[FEATURE_COLUMNS].copy()

    explainer, shap_exp = generate_shap_values(p50_model, X_sample)

    # 1. SHAP Global Feature Importance Bar Chart
    mean_abs_shap = np.abs(shap_exp.values).mean(axis=0)
    imp_df = (
        pd.DataFrame({"feature": FEATURE_COLUMNS, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=True)
        .tail(14)
    )
    fig, ax = plt.subplots(figsize=(9, 5.2), facecolor=CANVAS)
    _style_ax(ax)
    ax.barh(imp_df["feature"], imp_df["mean_abs_shap"], color=NAVY, edgecolor="none", height=0.68)
    ax.set_title("Global Forecast Drivers — Mean |SHAP| Impact (Units/Day)", fontsize=12, fontweight="bold", color="#0F172A", pad=12)
    ax.set_xlabel("Mean Absolute SHAP Value (Impact on Predicted Units)", color="#334155", fontsize=9.5)
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    out1 = ASSETS_DIR / "shap_global_importance.png"
    fig.tight_layout()
    fig.savefig(out1, dpi=160, facecolor=CANVAS)
    plt.close(fig)
    saved_files.append(str(out1))

    # 2. SHAP Beeswarm Summary Plot
    fig = plt.figure(figsize=(9.2, 5.5), facecolor=CANVAS)
    shap.plots.beeswarm(shap_exp, max_display=12, show=False)
    plt.title("SHAP Summary — Direction & Magnitude of Forecast Drivers", fontsize=12, fontweight="bold", color="#0F172A", pad=12)
    out2 = ASSETS_DIR / "shap_beeswarm_summary.png"
    plt.tight_layout()
    plt.savefig(out2, dpi=160, facecolor=CANVAS)
    plt.close("all")
    saved_files.append(str(out2))

    # 3. Multi-Horizon Forecast vs Actual Fan Chart (P10/P50/P90)
    sku_sample = holdout_df[(holdout_df["sku_id"] == "SKU_001") & (holdout_df["store_id"] == "WH_NORTH")].sort_values("date").tail(45)
    fig, ax = plt.subplots(figsize=(10, 4.8), facecolor=CANVAS)
    _style_ax(ax)
    ax.fill_between(sku_sample["date"], sku_sample["xgb_p10"], sku_sample["xgb_p90"], color=SKY, alpha=0.28, label="P10–P90 Prediction Interval")
    ax.plot(sku_sample["date"], sku_sample["sales"], color="#0F172A", linewidth=2.0, marker="o", markersize=3.2, label="Actual Sales")
    ax.plot(sku_sample["date"], sku_sample["xgb_p50"], color=NAVY, linewidth=2.0, linestyle="--", label="XGBoost P50 Forecast")
    ax.plot(sku_sample["date"], sku_sample["pred_seasonal_naive"], color=MUTED, linewidth=1.3, linestyle=":", label="Seasonal Naive (7d)")
    ax.set_title("SKU_001 (WH_NORTH) — Probabilistic Forecast vs. Actuals (P10 / P50 / P90)", fontsize=12, fontweight="bold", color="#0F172A", pad=12)
    ax.set_ylabel("Units Sold / Day", color="#334155", fontsize=9.5)
    ax.legend(frameon=True, facecolor=BG, edgecolor="#E2E8F0", fontsize=8.5, loc="upper left")
    fig.autofmt_xdate(rotation=25)
    out3 = ASSETS_DIR / "forecast_fan_chart.png"
    fig.tight_layout()
    fig.savefig(out3, dpi=160, facecolor=CANVAS)
    plt.close(fig)
    saved_files.append(str(out3))

    # 4. WMAPE Baseline Comparison Chart
    m = metrics["models"]
    labels = ["Seasonal Naive\n(7d Lag)", "Moving Average\n(28d)", "PyTorch LSTM\n(Quantile P50)", "XGBoost\n(Quantile P50)"]
    wmapes = [
        m["seasonal_naive_7d"]["wmape"],
        m["moving_average_28d"]["wmape"],
        m["pytorch_lstm_quantile"]["wmape"],
        m["xgboost_quantile"]["wmape"],
    ]
    colors = [MUTED, "#64748B", BLUE, NAVY]
    fig, ax = plt.subplots(figsize=(8.6, 4.6), facecolor=CANVAS)
    _style_ax(ax)
    bars = ax.bar(labels, wmapes, color=colors, width=0.56, edgecolor="none")
    for bar, val in zip(bars, wmapes):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.45, f"{val:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0F172A")
    red_pct = metrics["improvements"]["xgboost_wmape_reduction_vs_best_baseline_pct"]
    ax.set_title(f"Holdout WMAPE Comparison — {red_pct:.1f}% Reduction vs. Best Baseline", fontsize=12, fontweight="bold", color="#0F172A", pad=12)
    ax.set_ylabel("WMAPE (%) — Lower is Better", color="#334155", fontsize=9.5)
    ax.set_ylim(0, max(wmapes) * 1.22)
    out4 = ASSETS_DIR / "wmape_baseline_comparison.png"
    fig.tight_layout()
    fig.savefig(out4, dpi=160, facecolor=CANVAS)
    plt.close(fig)
    saved_files.append(str(out4))

    # 5. Inventory Risk Visualization across Sample Portfolio
    last_snapshot = (
        holdout_df.sort_values("date")
        .groupby(["sku_id", "store_id"], as_index=False)
        .tail(14)
    )
    risk_rows = []
    for (sku, store), g in last_snapshot.groupby(["sku_id", "store_id"]):
        rec = compute_inventory_recommendations(
            p50_daily=g["xgb_p50"].to_numpy(),
            p90_daily=g["xgb_p90"].to_numpy(),
            current_inventory=float(g["inventory_level"].iloc[-1]),
            unit_price=float(g["price"].mean()),
            unit_cost=float(g["unit_cost"].mean()),
            lead_time_days=7,
        )
        risk_rows.append({"pair": f"{sku} ({store})", **rec})
    risk_df = pd.DataFrame(risk_rows).sort_values("stockout_risk_pct", ascending=False).head(12)

    fig, ax = plt.subplots(figsize=(9.5, 4.8), facecolor=CANVAS)
    _style_ax(ax)
    bar_colors = [RED if r >= 50 else AMBER if r >= 20 else GREEN for r in risk_df["stockout_risk_pct"]]
    ax.barh(risk_df["pair"][::-1], risk_df["stockout_risk_pct"][::-1], color=bar_colors[::-1], height=0.68)
    ax.axvline(20, color=AMBER, linestyle="--", linewidth=1.2, label="Warning Threshold (20%)")
    ax.axvline(50, color=RED, linestyle="--", linewidth=1.2, label="Critical Threshold (50%)")
    ax.set_title("Top 12 At-Risk SKU-Warehouse Pairs — Lead-Time Stockout Probability", fontsize=12, fontweight="bold", color="#0F172A", pad=12)
    ax.set_xlabel("Stockout Risk (%)", color="#334155", fontsize=9.5)
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=True, facecolor=BG, edgecolor="#E2E8F0", fontsize=8.5, loc="lower right")
    out5 = ASSETS_DIR / "inventory_risk_chart.png"
    fig.tight_layout()
    fig.savefig(out5, dpi=160, facecolor=CANVAS)
    plt.close(fig)
    saved_files.append(str(out5))

    return saved_files


if __name__ == "__main__":
    files = export_all_diagnostics()
    print("Exported diagnostic charts:")
    for f in files:
        print(f" - {f}")
