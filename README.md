# DemandCast — Multi-Horizon Demand Forecasting & Inventory Intelligence Platform

[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-1E3A8A?style=flat-square&logo=streamlit)](app.py)
[![FastAPI](https://img.shields.io/badge/FastAPI-Inference_API-059669?style=flat-square&logo=fastapi)](api.py)
[![Python](https://img.shields.io/badge/Python-3.11+-2563EB?style=flat-square&logo=python)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=flat-square)]()

**DemandCast** is a production-grade retail/FMCG demand forecasting and inventory optimization platform. It combines probabilistic **XGBoost Quantile Regressors (P10/P50/P90)** and a lightweight **PyTorch LSTM Quantile Forecaster** with **SHAP (TreeExplainer)** explainability, a **FastAPI** inference & drift-monitoring microservice, and a minimalist light/dark **Streamlit SaaS Dashboard**.

## System Architecture

```mermaid
flowchart LR
    A["Multi-SKU FMCG Data\n(100 SKUs · 4 Warehouses · 450 Days)"] --> B["Feature Engineering\n(Lags 7/14/28 · Rolling Stats · Cyclical Encodings)"]
    B --> C["XGBoost Quantile\n(P10 / P50 / P90)"]
    B --> D["PyTorch LSTM Quantile\n(Pinball Loss)"]
    B --> E["Statistical Baselines\n(Seasonal Naive · MA-28)"]
    C --> F["Inventory Intelligence\n(Safety Stock · ROP · Stockout Risk)"]
    C --> G["SHAP TreeExplainer\n(Global & Local Drivers)"]
    C --> H["FastAPI Microservice\n(/health · /forecast · /drift-check)"]
    F --> I["Streamlit SaaS Dashboard\n(Light / Dark Theme · 4 Tabs)"]
    G --> I
    D --> J["Benchmark Metrics\n(models/benchmark_metrics.json)"]
    E --> J
```

## Verified Holdout KPIs (60-Day Chronological Split)

Dataset: **58,500 rows** · **100 distinct SKUs** · **4 warehouses (`WH_NORTH`, `WH_SOUTH`, `WH_EAST`, `WH_WEST`)** · **130 SKU-store series** · **2025-09-01 to 2026-11-24**.

| Model | WMAPE (%) | MAE | RMSE | P10–P90 Coverage (%) | Reduction vs. Seasonal Naive |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Seasonal Naive (7d Lag) | 38.37% | 33.12 | 65.75 | — | Baseline |
| Moving Average (28d) | 31.86% | 27.50 | 46.96 | — | −16.97% |
| **PyTorch LSTM Quantile** | **8.83%** | **7.65** | **12.89** | **81.8%** | **−76.99%** |
| **XGBoost Quantile (P50)** | **9.98%** | **8.62** | **14.73** | **85.2%** | **−73.99%** |

> **Target Check:** Achieved **−68.68% WMAPE reduction vs. the best statistical baseline (Moving Average 28d)** and **−73.99% vs. Seasonal Naive**, comfortably exceeding the 15–20% improvement target. Total serialized model artifacts: **1.67 MB** (well under 20 MB).

### Multi-Horizon Breakdown (XGBoost P50)

| Horizon | Seasonal Naive WMAPE | Moving Average WMAPE | XGBoost P50 WMAPE | Reduction vs. Seasonal Naive |
| :---: | :---: | :---: | :---: | :---: |
| **7 Days** | 35.67% | 30.63% | **9.17%** | −74.29% |
| **14 Days** | 36.70% | 30.91% | **9.48%** | −74.16% |
| **30 Days** | 35.91% | 30.17% | **9.66%** | −73.11% |

## Diagnostic Visuals

Generated via `python -m src.explain` into `assets/`:
- `assets/forecast_fan_chart.png` — P10/P50/P90 probabilistic forecast vs. actual sales
- `assets/wmape_baseline_comparison.png` — Holdout WMAPE benchmark comparison
- `assets/shap_global_importance.png` — Global mean |SHAP| feature importance
- `assets/shap_beeswarm_summary.png` — SHAP direction & magnitude beeswarm plot
- `assets/inventory_risk_chart.png` — Lead-time stockout probability across top at-risk SKUs

## Quick Start (Local)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate dataset, train models, export benchmarks (<30s on CPU)
python -m src.model

# 3. Generate SHAP & diagnostic charts in assets/
python -m src.explain

# 4. Launch Streamlit SaaS Dashboard
streamlit run app.py

# 5. Launch FastAPI Microservice (separate terminal)
uvicorn api:app --host 0.0.0.0 --port 8000
```

## FastAPI Usage

### Health Check
```bash
curl http://localhost:8000/health
```

### Multi-Horizon Probabilistic Forecast
```bash
curl -X POST http://localhost:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{
    "sku_id": "SKU_001",
    "store_id": "WH_NORTH",
    "horizon_days": 14,
    "lead_time_days": 7,
    "service_level_z": 1.65
  }'
```

### Rolling Forecast Error Drift Check
```bash
curl -X POST http://localhost:8000/drift-check \
  -H "Content-Type: application/json" \
  -d '{"window_days": 14, "warning_threshold_pct": 15.0, "critical_threshold_pct": 30.0}'
```

## Docker Deployment

```bash
docker build -t demandcast:latest .
docker run -p 8501:8501 -p 8000:8000 demandcast:latest
```

To run the FastAPI microservice as the container entrypoint:
```bash
docker run -p 8000:8000 demandcast:latest uvicorn api:app --host 0.0.0.0 --port 8000
```

## Repository Structure

```text
DemandCast-Demand-Forecasting/
├── .streamlit/config.toml        # Crisp light-theme default configuration
├── assets/                       # Exported SHAP, fan, WMAPE & risk charts
├── data/
│   └── sample_demand_batch.csv   # Compact demo batch retained in git
├── models/
│   ├── benchmark_metrics.json    # Verified multi-horizon KPI report
│   ├── xgb_quantile_bundle.joblib
│   ├── lstm_quantile.pt
│   ├── holdout_predictions.parquet
│   └── model_metadata.joblib
├── notebooks/
│   └── demandcast_exploration.ipynb
├── src/
│   ├── data_loader.py            # Dataset generation & feature engineering
│   ├── model.py                  # Baselines, XGBoost, PyTorch LSTM & inventory math
│   └── explain.py                # SHAP TreeExplainer & matplotlib diagnostics
├── api.py                        # FastAPI inference & drift-monitoring service
├── app.py                        # 4-tab Streamlit SaaS dashboard (Light/Dark)
├── Dockerfile                    # Production container definition
├── requirements.txt              # Complete dependency manifest
└── README.md
```
