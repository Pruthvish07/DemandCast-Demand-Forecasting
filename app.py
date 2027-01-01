"""
DemandCast — Multi-Horizon Demand Forecasting & Inventory Intelligence Platform
Minimalist Light-Theme SaaS Dashboard with working Dark Mode toggle and 4
session-state-persisted tabs.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from src.data_loader import (
    DEFAULT_FULL_DATASET_PATH,
    FEATURE_COLUMNS,
    SAMPLE_BATCH_PATH,
    engineer_features,
    load_dataset,
)
from src.model import (
    HOLDOUT_PREDS_PATH,
    METRICS_PATH,
    XGB_BUNDLE_PATH,
    compute_inventory_recommendations,
    forecast_sku_horizon,
    wmape,
)

# ---------------------------------------------------------------------------
# 1. Page Configuration & Session State
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DemandCast | Demand Forecasting Platform",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = False
if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = "Forecast Console"
if "demo_batch_loaded" not in st.session_state:
    st.session_state["demo_batch_loaded"] = True

TAB_OPTIONS = [
    "Forecast Console",
    "Inventory Simulator",
    "Explainability (SHAP)",
    "KPI Benchmarks & Drift",
]


# ---------------------------------------------------------------------------
# 2. Cached Resource Loading
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    if not XGB_BUNDLE_PATH.exists():
        return None
    return joblib.load(XGB_BUNDLE_PATH)


@st.cache_data
def load_benchmark_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_default_history() -> pd.DataFrame:
    if DEFAULT_FULL_DATASET_PATH.exists():
        return load_dataset(DEFAULT_FULL_DATASET_PATH)
    if SAMPLE_BATCH_PATH.exists():
        return load_dataset(SAMPLE_BATCH_PATH)
    return pd.DataFrame()


@st.cache_data
def load_sample_batch() -> pd.DataFrame:
    if SAMPLE_BATCH_PATH.exists():
        return load_dataset(SAMPLE_BATCH_PATH)
    return pd.DataFrame()


@st.cache_data
def load_holdout_predictions() -> pd.DataFrame:
    if HOLDOUT_PREDS_PATH.exists():
        df = pd.read_parquet(HOLDOUT_PREDS_PATH)
        df["date"] = pd.to_datetime(df["date"])
        return df
    return pd.DataFrame()


@st.cache_data
def compute_global_shap_importance(sample_size: int = 400) -> pd.DataFrame:
    xgb_bundle = load_models()
    raw_df = load_default_history()
    if xgb_bundle is None or raw_df.empty:
        return pd.DataFrame()
    feat = engineer_features(raw_df, drop_na=True)
    if len(feat) > sample_size:
        feat = feat.sample(n=sample_size, random_state=42)
    X_sample = feat[FEATURE_COLUMNS]
    explainer = shap.TreeExplainer(xgb_bundle["p50"])
    sv = explainer(X_sample)
    imp = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "mean_abs_shap": np.abs(sv.values).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    return imp


# ---------------------------------------------------------------------------
# 3. Sidebar Controls & Theme Toggle
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### DemandCast")
    st.caption("Multi-Horizon Forecasting & Inventory Intelligence")
    st.divider()

    dark_toggle = st.toggle("Dark Mode", value=st.session_state["dark_mode"], key="dark_mode_widget")
    st.session_state["dark_mode"] = dark_toggle

    st.divider()
    st.markdown("**Data Source**")
    if st.button("Load Demo Batch CSV", use_container_width=True):
        st.session_state["demo_batch_loaded"] = True
        st.session_state["uploaded_df"] = None
        st.toast("Loaded data/sample_demand_batch.csv", icon="✅")

    uploaded_file = st.file_uploader("Or upload custom CSV", type=["csv"], label_visibility="collapsed")
    if uploaded_file is not None:
        try:
            udf = pd.read_csv(uploaded_file)
            required_cols = {"date", "sku_id", "store_id", "sales"}
            if not required_cols.issubset(set(udf.columns)):
                st.error(f"CSV must include columns: {sorted(required_cols)}")
            else:
                udf["date"] = pd.to_datetime(udf["date"])
                st.session_state["uploaded_df"] = udf
                st.session_state["demo_batch_loaded"] = False
                st.success(f"Loaded {len(udf):,} rows")
        except Exception as exc:
            st.error(f"Failed to parse CSV: {exc}")

    st.divider()
    metrics = load_benchmark_metrics()
    if metrics:
        xgb_w = metrics["models"]["xgboost_quantile"]["wmape"]
        red = metrics["improvements"]["xgboost_wmape_reduction_vs_best_baseline_pct"]
        size_mb = metrics["artifacts"]["total_mb"]
        st.caption(f"XGBoost Holdout WMAPE: **{xgb_w:.2f}%** (-{red:.1f}% vs. baseline)")
        st.caption(f"Model Artifacts: **{size_mb:.2f} MB** | SKUs: **{metrics['dataset']['skus']}**")
    st.caption("API Service: `uvicorn api:app --port 8000`")


# ---------------------------------------------------------------------------
# 4. Dynamic Theme Palette & CSS (Zero Hardcoded Contrast Bugs)
# ---------------------------------------------------------------------------
DARK = st.session_state["dark_mode"]

if DARK:
    PALETTE = {
        "canvas": "#0B1120",
        "surface": "#111827",
        "surface_alt": "#1E293B",
        "border": "#334155",
        "text": "#F1F5F9",
        "text_muted": "#94A3B8",
        "accent": "#60A5FA",
        "accent_bg": "#1E3A8A",
        "accent_soft": "rgba(96, 165, 250, 0.14)",
        "success": "#34D399",
        "warning": "#FBBF24",
        "danger": "#F87171",
        "grid": "#1E293B",
        "plot_bg": "#111827",
        "paper_bg": "#0B1120",
        "fan_fill": "rgba(96, 165, 250, 0.22)",
        "actual_line": "#F8FAFC",
    }
else:
    PALETTE = {
        "canvas": "#F8FAFC",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "border": "#E2E8F0",
        "text": "#0F172A",
        "text_muted": "#475569",
        "accent": "#1E3A8A",
        "accent_bg": "#1E3A8A",
        "accent_soft": "rgba(30, 58, 138, 0.08)",
        "success": "#059669",
        "warning": "#D97706",
        "danger": "#DC2626",
        "grid": "#E2E8F0",
        "plot_bg": "#FFFFFF",
        "paper_bg": "#F8FAFC",
        "fan_fill": "rgba(37, 99, 235, 0.16)",
        "actual_line": "#0F172A",
    }

dark_widget_css = ""
if DARK:
    dark_widget_css = """
        [data-testid="stHeader"] {
            background-color: #0B1120 !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: #1E293B !important;
            border: 1px dashed #334155 !important;
            color: #F8FAFC !important;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            background-color: #334155 !important;
            border-color: #60A5FA !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            border: 1px solid #334155 !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover {
            background-color: #334155 !important;
            border-color: #60A5FA !important;
            color: #F8FAFC !important;
        }
        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderDropzone"] small {
            color: #F8FAFC !important;
        }
        [data-testid="stFileUploaderDropzone"] svg {
            fill: #94A3B8 !important;
            color: #94A3B8 !important;
        }
        [data-testid="stFileUploaderFileName"],
        [data-testid="stFileUploaderDeleteBtn"],
        [data-testid="stFileUploaderDeleteBtn"] button {
            color: #F8FAFC !important;
            background-color: transparent !important;
        }
        [data-testid="stFileUploaderDeleteBtn"] button:hover {
            background-color: #334155 !important;
        }
        [data-testid="stBaseButton-secondary"],
        button[kind="secondary"],
        .stDownloadButton > button {
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            border: 1px solid #334155 !important;
        }
        [data-testid="stBaseButton-secondary"]:hover,
        button[kind="secondary"]:hover,
        .stDownloadButton > button:hover {
            background-color: #334155 !important;
            color: #F8FAFC !important;
            border-color: #475569 !important;
        }
        [data-testid="stBaseButton-secondary"] *,
        button[kind="secondary"] *,
        .stDownloadButton > button * {
            color: #F8FAFC !important;
        }
        [data-baseweb="select"] > div,
        [data-baseweb="select"] > div > div,
        [data-baseweb="select"] [role="combobox"],
        [data-baseweb="select"] div[class*="control"],
        [data-baseweb="select"] div[class*="indicator"],
        [data-baseweb="input"] > div,
        input,
        textarea {
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            border-color: #334155 !important;
        }
        [data-baseweb="select"] div,
        [data-baseweb="select"] span,
        [data-baseweb="select"] svg,
        [data-baseweb="select"] button,
        [data-baseweb="select"] [data-baseweb="icon"] {
            color: #F8FAFC !important;
            fill: #F8FAFC !important;
            background-color: transparent !important;
        }
        [data-baseweb="select"] > div:hover,
        [data-baseweb="input"] > div:hover {
            background-color: #334155 !important;
            border-color: #475569 !important;
        }
        [data-baseweb="popover"],
        [data-baseweb="popover"] > div,
        [data-baseweb="popover"] div,
        [data-baseweb="menu"],
        [data-testid="stSelectboxVirtualDropdown"],
        ul[role="listbox"],
        ul[role="listbox"] > div,
        li[role="option"] {
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            border-color: #334155 !important;
        }
        li[role="option"] * {
            color: #F8FAFC !important;
            background-color: transparent !important;
        }
        li[role="option"]:hover,
        li[role="option"][aria-selected="true"],
        li[role="option"][aria-selected="true"] > div {
            background-color: #334155 !important;
            color: #F8FAFC !important;
        }
        code, pre {
            background-color: #1E293B !important;
            color: #93C5FD !important;
            border: 1px solid #334155 !important;
            border-radius: 4px !important;
            padding: 0.1rem 0.35rem !important;
        }
        [data-testid="stDataFrame"] {
            filter: invert(0.91) hue-rotate(180deg);
            border-radius: 8px;
            overflow: hidden;
        }
        [data-testid="stExpander"] details,
        [data-testid="stExpander"] summary {
            background-color: #111827 !important;
            border-color: #334155 !important;
            color: #F8FAFC !important;
        }
        [data-testid="stExpander"] summary:hover {
            background-color: #1E293B !important;
        }
    """

st.markdown(
    f"""
    <style>
        .stApp {{
            background-color: {PALETTE["canvas"]};
            color: {PALETTE["text"]};
        }}
        [data-testid="stSidebar"] {{
            background-color: {PALETTE["surface"]};
            border-right: 1px solid {PALETTE["border"]};
        }}
        [data-testid="stSidebar"] * {{
            color: {PALETTE["text"]};
        }}
        h1, h2, h3, h4, p, span, label, div {{
            color: {PALETTE["text"]};
        }}
        .dc-card {{
            background-color: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 0.75rem;
        }}
        .dc-card-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {PALETTE["text_muted"]};
            margin-bottom: 0.25rem;
        }}
        .dc-card-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {PALETTE["text"]};
            line-height: 1.2;
        }}
        .dc-card-sub {{
            font-size: 0.82rem;
            color: {PALETTE["text_muted"]};
            margin-top: 0.25rem;
        }}
        .dc-badge {{
            display: inline-block;
            padding: 0.25rem 0.72rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            white-space: nowrap;
            background-color: {PALETTE["accent_soft"]};
            color: {PALETTE["accent"]};
            border: 1px solid {PALETTE["border"]};
        }}
        .dc-status-ok {{ color: {PALETTE["success"]}; font-weight: 700; }}
        .dc-status-warn {{ color: {PALETTE["warning"]}; font-weight: 700; }}
        .dc-status-crit {{ color: {PALETTE["danger"]}; font-weight: 700; }}
        div[data-testid="stRadio"] > div {{
            flex-direction: row;
            gap: 0.5rem;
        }}
        div[data-testid="stMetric"] {{
            background-color: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
        }}
        div[data-testid="stMetricValue"], div[data-testid="stMetricLabel"] {{
            color: {PALETTE["text"]} !important;
        }}
        .stButton > button {{
            border-radius: 8px;
            border: 1px solid {PALETTE["border"]};
            background-color: {PALETTE["surface"]};
            color: {PALETTE["text"]};
            font-weight: 600;
        }}
        .stButton > button[kind="primary"] {{
            background-color: {PALETTE["accent_bg"]};
            color: #FFFFFF !important;
            border-color: {PALETTE["accent_bg"]};
        }}
        .stButton > button[kind="primary"] * {{
            color: #FFFFFF !important;
        }}
        {dark_widget_css}
    </style>
    """,
    unsafe_allow_html=True,
)


def apply_plotly_theme(fig: go.Figure, height: int = 410) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor=PALETTE["paper_bg"],
        plot_bgcolor=PALETTE["plot_bg"],
        font=dict(color=PALETTE["text"], family="Inter, sans-serif", size=12),
        title=dict(font=dict(color=PALETTE["text"], size=14), x=0.02, xanchor="left"),
        xaxis=dict(
            gridcolor=PALETTE["grid"],
            linecolor=PALETTE["border"],
            zerolinecolor=PALETTE["grid"],
            title_font=dict(color=PALETTE["text_muted"]),
            tickfont=dict(color=PALETTE["text"]),
        ),
        yaxis=dict(
            gridcolor=PALETTE["grid"],
            linecolor=PALETTE["border"],
            zerolinecolor=PALETTE["grid"],
            title_font=dict(color=PALETTE["text_muted"]),
            tickfont=dict(color=PALETTE["text"]),
        ),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=PALETTE["text"])),
        margin=dict(l=20, r=20, t=54, b=24),
    )
    return fig


def metric_card(label: str, value: str, sub: str = "", value_class: str = "") -> None:
    cls = f"dc-card-value {value_class}".strip()
    st.markdown(
        f"""
        <div class="dc-card">
            <div class="dc-card-label">{label}</div>
            <div class="{cls}">{value}</div>
            <div class="dc-card-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 5. Load Active Data & Models
# ---------------------------------------------------------------------------
xgb_bundle = load_models()
if st.session_state.get("uploaded_df") is not None:
    active_df = st.session_state["uploaded_df"]
    data_source_label = "Uploaded Custom CSV"
else:
    active_df = load_default_history()
    data_source_label = "Full Portfolio Dataset (Demo Batch Ready)"

holdout_df = load_holdout_predictions()

if xgb_bundle is None or active_df.empty:
    st.error("Model artifacts or dataset missing. Run `python -m src.model` and `python -m src.explain` first.")
    st.stop()


# ---------------------------------------------------------------------------
# 6. Header & Session-State Persisted Navigation Bar
# ---------------------------------------------------------------------------
head_l, head_r = st.columns([3, 1])
with head_l:
    st.markdown("## DemandCast — Multi-Horizon Demand Forecasting")
    st.caption(f"Probabilistic P10 / P50 / P90 forecasts, safety-stock optimization, SHAP explainability, and drift monitoring  ·  Source: {data_source_label}")
with head_r:
    if metrics:
        red = metrics["improvements"]["xgboost_wmape_reduction_vs_best_baseline_pct"]
        st.markdown(
            f'<div style="text-align:right;padding-top:0.85rem;"><span class="dc-badge">Verified −{red:.1f}% WMAPE vs Baseline</span></div>',
            unsafe_allow_html=True,
        )

nav_cols = st.columns(len(TAB_OPTIONS))
for idx, name in enumerate(TAB_OPTIONS):
    is_active = st.session_state["active_tab"] == name
    with nav_cols[idx]:
        if st.button(
            name,
            key=f"nav_btn_{idx}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_tab"] = name
            st.rerun()

st.markdown("<hr style='margin:0.5rem 0 1.1rem 0;border:0;border-top:1px solid " + PALETTE["border"] + ";'>", unsafe_allow_html=True)

active_tab = st.session_state["active_tab"]

# Global SKU/Store selector defaults (persisted across tabs)
available_skus = sorted(active_df["sku_id"].unique().tolist())
if "selected_sku" not in st.session_state or st.session_state["selected_sku"] not in available_skus:
    st.session_state["selected_sku"] = available_skus[0]

# ===========================================================================
# TAB 1 — Multi-Horizon Forecast Console
# ===========================================================================
if active_tab == "Forecast Console":
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.2, 1.4])
    with c1:
        sel_sku = st.selectbox(
            "SKU",
            available_skus,
            index=available_skus.index(st.session_state["selected_sku"]),
            key="t1_sku",
        )
        st.session_state["selected_sku"] = sel_sku
    stores_for_sku = sorted(active_df[active_df["sku_id"] == sel_sku]["store_id"].unique().tolist())
    if "selected_store" not in st.session_state or st.session_state["selected_store"] not in stores_for_sku:
        st.session_state["selected_store"] = stores_for_sku[0]
    with c2:
        sel_store = st.selectbox(
            "Warehouse",
            stores_for_sku,
            index=stores_for_sku.index(st.session_state["selected_store"]),
            key="t1_store",
        )
        st.session_state["selected_store"] = sel_store
    with c3:
        horizon_days = st.select_slider("Forecast Horizon (days)", options=[7, 14, 30], value=14, key="t1_horizon")
    with c4:
        promo_mode = st.selectbox("Promo Scenario", ["Planned Calendar", "Force Promo ON", "No Promo"], key="t1_promo")
        promo_override = None if promo_mode == "Planned Calendar" else (promo_mode == "Force Promo ON")

    fc_df = forecast_sku_horizon(
        history_df=active_df,
        sku_id=sel_sku,
        store_id=sel_store,
        horizon_days=horizon_days,
        xgb_bundle=xgb_bundle,
        promo_override=promo_override,
    )
    pair_hist = active_df[(active_df["sku_id"] == sel_sku) & (active_df["store_id"] == sel_store)].sort_values("date")
    last_row = pair_hist.iloc[-1]
    on_hand = float(last_row["inventory_level"])
    u_price = float(last_row["price"])
    u_cost = float(last_row["unit_cost"]) if "unit_cost" in pair_hist.columns else u_price * 0.58

    inv_rec = compute_inventory_recommendations(
        p50_daily=fc_df["p50"].to_numpy(),
        p90_daily=fc_df["p90"].to_numpy(),
        current_inventory=on_hand,
        unit_price=u_price,
        unit_cost=u_cost,
        lead_time_days=7,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        metric_card(f"{horizon_days}-Day P50 Demand", f"{inv_rec['horizon_demand_p50']:,.0f} units", f"P90 upper bound: {fc_df['p90'].sum():,.0f} units")
    with k2:
        metric_card("On-Hand Inventory", f"{on_hand:,.0f} units", f"Reorder point: {inv_rec['reorder_point']:,.0f} units")
    with k3:
        risk = inv_rec["stockout_risk_pct"]
        r_cls = "dc-status-crit" if risk >= 50 else "dc-status-warn" if risk >= 20 else "dc-status-ok"
        metric_card("Lead-Time Stockout Risk", f"{risk:.1f}%", f"Safety stock: {inv_rec['safety_stock']:,.0f} units", value_class=r_cls)
    with k4:
        metric_card("Recommended Order Qty", f"{inv_rec['recommended_order_qty']:,.0f} units", inv_rec["status"])

    # P10 / P50 / P90 Fan Chart
    recent_hist = pair_hist.tail(45)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recent_hist["date"],
            y=recent_hist["sales"],
            mode="lines+markers",
            name="Historical Actuals",
            line=dict(color=PALETTE["actual_line"], width=2.0),
            marker=dict(size=4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc_df["date"], fc_df["date"][::-1]]),
            y=pd.concat([fc_df["p90"], fc_df["p10"][::-1]]),
            fill="toself",
            fillcolor=PALETTE["fan_fill"],
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="P10–P90 Uncertainty Band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_df["date"],
            y=fc_df["p50"],
            mode="lines+markers",
            name="P50 Forecast (Median)",
            line=dict(color=PALETTE["accent"], width=2.4, dash="dash"),
            marker=dict(size=5),
        )
    )
    fig.add_vline(x=recent_hist["date"].max(), line_width=1.2, line_dash="dot", line_color=PALETTE["text_muted"])
    fig.update_layout(title=f"{sel_sku} · {sel_store} — {horizon_days}-Day Probabilistic Forecast (P10 / P50 / P90)", xaxis_title="Date", yaxis_title="Units Sold / Day")
    st.plotly_chart(apply_plotly_theme(fig, height=420), use_container_width=True)

    with st.expander("View Forecast Table & Download CSV", expanded=False):
        show_df = fc_df.copy()
        show_df["date"] = show_df["date"].dt.strftime("%Y-%m-%d")
        st.dataframe(show_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Forecast CSV",
            data=show_df.to_csv(index=False).encode("utf-8"),
            file_name=f"demandcast_{sel_sku}_{sel_store}_{horizon_days}d.csv",
            mime="text/csv",
        )


# ===========================================================================
# TAB 2 — Inventory Intelligence & Stockout Simulator
# ===========================================================================
elif active_tab == "Inventory Simulator":
    sel_sku = st.session_state["selected_sku"]
    stores_for_sku = sorted(active_df[active_df["sku_id"] == sel_sku]["store_id"].unique().tolist())
    sel_store = st.session_state.get("selected_store", stores_for_sku[0])
    if sel_store not in stores_for_sku:
        sel_store = stores_for_sku[0]

    pair_hist = active_df[(active_df["sku_id"] == sel_sku) & (active_df["store_id"] == sel_store)].sort_values("date")
    last_row = pair_hist.iloc[-1]
    default_inv = int(last_row["inventory_level"])
    u_price = float(last_row["price"])
    u_cost = float(last_row["unit_cost"]) if "unit_cost" in pair_hist.columns else u_price * 0.58

    st.markdown(f"#### Interactive Safety-Stock & Dollar Impact Simulator — `{sel_sku}` · `{sel_store}`")
    s1, s2, s3 = st.columns(3)
    with s1:
        service_pct = st.slider("Target Service Level (%)", min_value=80, max_value=99, value=95, step=1, key="sim_sl")
        z_map = {80: 0.84, 85: 1.04, 90: 1.28, 95: 1.65, 98: 2.05, 99: 2.33}
        # linear interpolation for smooth z-score
        keys = sorted(z_map.keys())
        z_val = float(np.interp(service_pct, keys, [z_map[k] for k in keys]))
    with s2:
        lead_time = st.slider("Supplier Lead Time (days)", min_value=1, max_value=21, value=7, step=1, key="sim_lt")
    with s3:
        sim_inv = st.slider(
            "Simulated On-Hand Inventory (units)",
            min_value=0,
            max_value=max(2000, default_inv * 2),
            value=default_inv,
            step=10,
            key="sim_inv",
        )

    fc_30 = forecast_sku_horizon(active_df, sel_sku, sel_store, horizon_days=30, xgb_bundle=xgb_bundle)
    rec = compute_inventory_recommendations(
        p50_daily=fc_30["p50"].to_numpy(),
        p90_daily=fc_30["p90"].to_numpy(),
        current_inventory=float(sim_inv),
        unit_price=u_price,
        unit_cost=u_cost,
        lead_time_days=lead_time,
        service_level_z=z_val,
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric_card("Reorder Point", f"{rec['reorder_point']:,.0f} units", f"LT Demand {rec['lead_time_demand']:,.0f} + SS {rec['safety_stock']:,.0f}")
    with m2:
        metric_card("Expected Stockout Cost", f"${rec['expected_stockout_cost']:,.2f}", f"Stockout risk: {rec['stockout_risk_pct']:.1f}%")
    with m3:
        metric_card("Excess Working Capital", f"${rec['excess_working_capital']:,.2f}", f"Excess units: {rec['excess_units']:,.0f}")
    with m4:
        metric_card("30d Holding Cost", f"${rec['holding_cost_horizon']:,.2f}", f"Unit cost: ${u_cost:.2f} | Price: ${u_price:.2f}")

    # Trade-off curve across service levels
    sl_grid = [80, 85, 90, 92, 95, 97, 99]
    stockout_costs, holding_costs = [], []
    for sl in sl_grid:
        zv = float(np.interp(sl, keys, [z_map[k] for k in keys]))
        r = compute_inventory_recommendations(
            fc_30["p50"].to_numpy(),
            fc_30["p90"].to_numpy(),
            current_inventory=float(sim_inv),
            unit_price=u_price,
            unit_cost=u_cost,
            lead_time_days=lead_time,
            service_level_z=zv,
        )
        stockout_costs.append(r["expected_stockout_cost"])
        holding_costs.append(r["excess_working_capital"] * 0.22 * (30.0 / 365.0) + r["safety_stock"] * u_cost * 0.22 * (30.0 / 365.0))

    fig_trade = go.Figure()
    fig_trade.add_trace(go.Bar(x=[f"{s}%" for s in sl_grid], y=stockout_costs, name="Expected Stockout Cost ($)", marker_color=PALETTE["danger"]))
    fig_trade.add_trace(go.Bar(x=[f"{s}%" for s in sl_grid], y=holding_costs, name="Safety-Stock Holding Cost ($)", marker_color=PALETTE["accent"]))
    fig_trade.update_layout(barmode="group", title="Stockout Penalty vs. Inventory Holding Cost by Target Service Level", xaxis_title="Service Level Target", yaxis_title="30-Day Dollar Impact ($)")
    st.plotly_chart(apply_plotly_theme(fig_trade, height=370), use_container_width=True)

    # Portfolio snapshot table
    if not holdout_df.empty:
        st.markdown("#### Portfolio Risk Watchlist (Top 10 Highest Stockout Risk)")
        last_snap = holdout_df.sort_values("date").groupby(["sku_id", "store_id"], as_index=False).tail(14)
        rows = []
        for (sku, store), g in last_snap.groupby(["sku_id", "store_id"]):
            rr = compute_inventory_recommendations(
                g["xgb_p50"].to_numpy(),
                g["xgb_p90"].to_numpy(),
                current_inventory=float(g["inventory_level"].iloc[-1]),
                unit_price=float(g["price"].mean()),
                unit_cost=float(g["unit_cost"].mean()),
                lead_time_days=lead_time,
                service_level_z=z_val,
            )
            rows.append(
                {
                    "SKU": sku,
                    "Warehouse": store,
                    "On-Hand": int(rr["current_inventory"]),
                    "Reorder Point": int(rr["reorder_point"]),
                    "Stockout Risk %": rr["stockout_risk_pct"],
                    "Rec. Order Qty": int(rr["recommended_order_qty"]),
                    "Excess Capital ($)": round(rr["excess_working_capital"], 0),
                    "Status": rr["status"],
                }
            )
        watch_df = pd.DataFrame(rows).sort_values("Stockout Risk %", ascending=False).head(10)
        st.dataframe(watch_df, use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 3 — Forecast Explainability (SHAP)
# ===========================================================================
elif active_tab == "Explainability (SHAP)":
    st.markdown("#### Global & Local Forecast Drivers (SHAP TreeExplainer)")
    col_g, col_l = st.columns([1.05, 1.05])

    with col_g:
        imp_df = compute_global_shap_importance(sample_size=400).head(12).sort_values("mean_abs_shap", ascending=True)
        fig_g = go.Figure(
            go.Bar(
                x=imp_df["mean_abs_shap"],
                y=imp_df["feature"],
                orientation="h",
                marker_color=PALETTE["accent"],
            )
        )
        fig_g.update_layout(title="Global Mean |SHAP| Importance (Units / Day)", xaxis_title="Mean |SHAP Value|", yaxis_title="")
        st.plotly_chart(apply_plotly_theme(fig_g, height=430), use_container_width=True)

    with col_l:
        sel_sku = st.session_state["selected_sku"]
        stores_for_sku = sorted(active_df[active_df["sku_id"] == sel_sku]["store_id"].unique().tolist())
        sel_store = st.session_state.get("selected_store", stores_for_sku[0])
        if sel_store not in stores_for_sku:
            sel_store = stores_for_sku[0]

        pair_raw = active_df[(active_df["sku_id"] == sel_sku) & (active_df["store_id"] == sel_store)].sort_values("date")
        pair_feat = engineer_features(pair_raw, drop_na=True)
        if not pair_feat.empty:
            latest_x = pair_feat[FEATURE_COLUMNS].tail(1)
            explainer = shap.TreeExplainer(xgb_bundle["p50"])
            local_sv = explainer(latest_x)
            vals = local_sv.values[0]
            loc_df = (
                pd.DataFrame({"feature": FEATURE_COLUMNS, "shap_value": vals})
                .assign(abs_v=lambda d: d["shap_value"].abs())
                .sort_values("abs_v", ascending=False)
                .head(10)
                .sort_values("shap_value", ascending=True)
            )
            bar_cols = [PALETTE["success"] if v >= 0 else PALETTE["danger"] for v in loc_df["shap_value"]]
            fig_l = go.Figure(
                go.Bar(
                    x=loc_df["shap_value"],
                    y=loc_df["feature"],
                    orientation="h",
                    marker_color=bar_cols,
                )
            )
            last_d = pd.Timestamp(pair_feat["date"].iloc[-1]).strftime("%Y-%m-%d")
            fig_l.update_layout(
                title=f"Local Drivers — {sel_sku} ({sel_store}) · {last_d}",
                xaxis_title="SHAP Contribution (+ raises / − lowers forecast)",
                yaxis_title="",
            )
            st.plotly_chart(apply_plotly_theme(fig_l, height=430), use_container_width=True)
        else:
            st.info("Not enough history for local SHAP explanation on this SKU.")

    beeswarm_path = Path("assets/shap_beeswarm_summary.png")
    if beeswarm_path.exists():
        with st.expander("View Exported SHAP Beeswarm Summary Plot (assets/shap_beeswarm_summary.png)", expanded=False):
            st.image(str(beeswarm_path), use_container_width=True)


# ===========================================================================
# TAB 4 — KPI Benchmarks & Drift Monitor
# ===========================================================================
elif active_tab == "KPI Benchmarks & Drift":
    if not metrics:
        st.warning("No benchmark metrics found. Run `python -m src.model`.")
        st.stop()

    m = metrics["models"]
    red_best = metrics["improvements"]["xgboost_wmape_reduction_vs_best_baseline_pct"]
    red_sn = metrics["improvements"]["xgboost_wmape_reduction_vs_seasonal_naive_pct"]

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        metric_card("XGBoost WMAPE", f"{m['xgboost_quantile']['wmape']:.2f}%", f"−{red_best:.1f}% vs. best baseline", value_class="dc-status-ok")
    with b2:
        metric_card("PyTorch LSTM WMAPE", f"{m['pytorch_lstm_quantile']['wmape']:.2f}%", f"−{metrics['improvements']['lstm_wmape_reduction_vs_seasonal_naive_pct']:.1f}% vs. Seasonal Naive")
    with b3:
        metric_card("P10–P90 Interval Coverage", f"{m['xgboost_quantile']['p10_p90_coverage_pct']:.1f}%", "Target nominal coverage: 80.0%")
    with b4:
        metric_card("Seasonal Naive Reduction", f"−{red_sn:.1f}%", f"Serialized artifacts: {metrics['artifacts']['total_mb']:.2f} MB")

    # Comparison table
    comp_rows = [
        {"Model": "Seasonal Naive (7d Lag)", "WMAPE (%)": m["seasonal_naive_7d"]["wmape"], "MAE": m["seasonal_naive_7d"]["mae"], "RMSE": m["seasonal_naive_7d"]["rmse"], "P10–P90 Coverage (%)": "—"},
        {"Model": "Moving Average (28d)", "WMAPE (%)": m["moving_average_28d"]["wmape"], "MAE": m["moving_average_28d"]["mae"], "RMSE": m["moving_average_28d"]["rmse"], "P10–P90 Coverage (%)": "—"},
        {"Model": "PyTorch LSTM Quantile", "WMAPE (%)": m["pytorch_lstm_quantile"]["wmape"], "MAE": m["pytorch_lstm_quantile"]["mae"], "RMSE": m["pytorch_lstm_quantile"]["rmse"], "P10–P90 Coverage (%)": m["pytorch_lstm_quantile"]["p10_p90_coverage_pct"]},
        {"Model": "XGBoost Quantile (P50)", "WMAPE (%)": m["xgboost_quantile"]["wmape"], "MAE": m["xgboost_quantile"]["mae"], "RMSE": m["xgboost_quantile"]["rmse"], "P10–P90 Coverage (%)": m["xgboost_quantile"]["p10_p90_coverage_pct"]},
    ]
    st.markdown("#### Holdout Benchmark Comparison (Strict Chronological Split)")
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    # Multi-horizon breakdown & Rolling Drift Monitor side by side
    left_c, right_c = st.columns([1.05, 1.35])
    with left_c:
        h_rows = []
        for h_key, h_vals in metrics["horizons"].items():
            h_rows.append(
                {
                    "Horizon": h_key,
                    "Baseline (%)": h_vals["seasonal_naive"]["wmape"],
                    "XGBoost (%)": h_vals["xgboost_p50"]["wmape"],
                    "Delta": f"−{h_vals['wmape_reduction_vs_seasonal_naive_pct']:.1f}%",
                }
            )
        st.markdown("#### Multi-Horizon Breakdown")
        st.dataframe(pd.DataFrame(h_rows), use_container_width=True, hide_index=True)

    with right_c:
        st.markdown("#### Rolling Forecast Error Drift Monitor")
        if not holdout_df.empty:
            daily_err = (
                holdout_df.groupby("date")
                .apply(lambda g: wmape(g["sales"].to_numpy(), g["xgb_p50"].to_numpy()), include_groups=False)
                .reset_index(name="daily_wmape")
            )
            daily_err["rolling_7d_wmape"] = daily_err["daily_wmape"].rolling(7, min_periods=2).mean()
            base_w = m["xgboost_quantile"]["wmape"]
            warn_line = base_w * 1.15
            crit_line = base_w * 1.30

            fig_d = go.Figure()
            fig_d.add_trace(go.Scatter(x=daily_err["date"], y=daily_err["daily_wmape"], mode="lines", name="Daily WMAPE (%)", line=dict(color=PALETTE["text_muted"], width=1.1)))
            fig_d.add_trace(go.Scatter(x=daily_err["date"], y=daily_err["rolling_7d_wmape"], mode="lines+markers", name="7-Day Rolling WMAPE (%)", line=dict(color=PALETTE["accent"], width=2.4), marker=dict(size=4)))
            fig_d.add_hline(y=warn_line, line_dash="dash", line_color=PALETTE["warning"], annotation_text=f"Warning (+15%: {warn_line:.1f}%)")
            fig_d.add_hline(y=crit_line, line_dash="dash", line_color=PALETTE["danger"], annotation_text=f"Drift Alert (+30%: {crit_line:.1f}%)")
            fig_d.update_layout(
                xaxis_title="Date",
                yaxis_title="WMAPE (%)",
                title="7-Day Rolling WMAPE Drift",
                legend=dict(orientation="h", yanchor="top", y=-0.26, xanchor="left", x=0.0),
            )
            st.plotly_chart(apply_plotly_theme(fig_d, height=360), use_container_width=True)
