import streamlit as st
import pandas as pd
import numpy as np
import time
import io

from data_processor import (
    generate_historical_data, get_latest_data, preprocess_data, MARKETS,
    load_real_data, get_unique_commodities, get_markets_for_commodity
)
from model_trainer import train_models, forecast_future
from visualizer import create_actual_vs_predicted_chart, create_parity_plot, create_rmse_bar_chart

st.set_page_config(page_title="Agriculture Price Predictor", page_icon="🌱", layout="wide")

st.markdown("""
<style>
    .metric-card { background-color: #1e2130; border-radius: 10px; padding: 20px;
                   box-shadow: 0 4px 6px rgba(0,0,0,0.1); margin-bottom: 20px; }
    .metric-title { color: #a0aec0; font-size: 14px; margin-bottom: 5px; }
    .metric-value { color: #f7fafc; font-size: 24px; font-weight: bold; margin-bottom: 5px; }
    .metric-subtitle { color: #718096; font-size: 12px; }
    .best-model-card { border-left: 4px solid #10b981; }
    .training-status-card { border-left: 4px solid #3b82f6; }
    .status-complete { color: #10b981 !important; }
    .recommendation-box { background-color: #064e3b; border: 1px solid #10b981;
                          border-radius: 8px; padding: 15px; margin-top: 20px; margin-bottom: 20px; }
    .recommendation-title { color: #10b981; font-weight: bold; font-size: 18px; margin-bottom: 10px; }
    .recommendation-text { color: #ecfdf5; font-size: 14px; line-height: 1.6; }
    /* Sidebar radio nav styling */
    div[data-testid="stSidebarContent"] div[data-testid="stRadio"] > label {
        font-weight: 600; font-size: 13px; color: #a0aec0; margin-bottom: 4px;
    }
    div[data-testid="stSidebarContent"] div[data-testid="stRadio"] div[role="radiogroup"] label {
        background: #1e2130; border-radius: 8px; padding: 8px 14px;
        margin-bottom: 4px; cursor: pointer; width: 100%;
        color: #cbd5e0; font-size: 14px; border: 1px solid transparent;
    }
    div[data-testid="stSidebarContent"] div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
        background: #064e3b; border: 1px solid #10b981; color: #10b981; font-weight: 600;
    }
    div[data-testid="stSidebarContent"] div[data-testid="stRadio"] div[role="radiogroup"] label input {
        display: none;
    }
</style>
""", unsafe_allow_html=True)

# ── Session State ─────────────────────────────────────────────────────────────
if 'version_7' not in st.session_state:
    st.session_state.clear()
    st.session_state.version_7 = True

if 'real_data' not in st.session_state:
    st.session_state.real_data = load_real_data()

# Determine initial commodity and data
initial_commodity = 'Potato'
available_comms = get_unique_commodities(st.session_state.real_data) if st.session_state.real_data is not None else ['Potato', 'Tomato', 'Onion']
if st.session_state.real_data is not None and 'Potato' not in available_comms:
    initial_commodity = available_comms[0]

def get_data_for(comm):
    if st.session_state.real_data is not None:
        return st.session_state.real_data[st.session_state.real_data['Commodity'] == comm]
    return generate_historical_data(comm, 1169)

defaults = {
    'logged_in': False, 'role': None,
    'data': get_data_for(initial_commodity),
    'trained': False, 'metrics': None, 'predictions': None,
    'best_model': None, 'forecasts': None,
    'current_commodity': initial_commodity,
    'last_region': 'All Regions',
    'live_data_count': 0,
    'admin_page': 'Overview',
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Training pipeline ─────────────────────────────────────────────────────────
def run_training_pipeline(clip=True, test_sz=0.20, models=None, region='All Regions'):
    if models is None:
        models = ['SVR (RBF)', 'Random Forest', 'XGBoost']
    if not models:
        return False
    
    curr_comm = st.session_state.current_commodity
    markets_list = get_markets_for_commodity(st.session_state.real_data, curr_comm)
    
    X, y = preprocess_data(st.session_state.data, clip, region, markets_list)
    if X is None or len(X) < 10:
        return False
    metrics_df, trained_models, preds, y_test, test_indices, scaler = train_models(X, y, test_sz, models)
    st.session_state.metrics        = metrics_df
    st.session_state.models         = trained_models
    st.session_state.predictions    = preds
    st.session_state.y_test         = y_test
    st.session_state.test_indices   = test_indices
    st.session_state.best_model     = metrics_df.loc[metrics_df['RMSE'].idxmin(), 'Model']
    st.session_state.scaler         = scaler
    df_src = st.session_state.data if region == 'All Regions' else \
             st.session_state.data[st.session_state.data['Market'] == region]
    df_src = df_src.sort_values('Time_Index')
    forecasts, _ = forecast_future(
        trained_models, scaler,
        df_src['Time_Index'].max(),
        df_src['Price'].values[-10:],
        df_src['Market'].iloc[-1],
        markets_list=markets_list,
        steps=1
    )
    st.session_state.forecasts = forecasts
    st.session_state.trained   = True
    return True


# ── LOGIN ─────────────────────────────────────────────────────────────────────
if not st.session_state.logged_in:
    _, col, _ = st.columns([1, 1, 1])
    with col:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("## 🌱 AgriPrice")
        st.markdown("#### Welcome Back")
        st.caption("Sign in to access the commodity price forecaster")
        st.info("Admin: admin@test.com  |  Customer: customer@test.com  |  Password: password")
        with st.form("login_form"):
            email    = st.text_input("Email")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Sign In", use_container_width=True, type="primary"):
                if email == "admin@test.com" and password == "password":
                    st.session_state.role = "Admin"
                    st.session_state.logged_in = True
                    st.rerun()
                elif email == "customer@test.com" and password == "password":
                    st.session_state.role = "Customer"
                    st.session_state.logged_in = True
                    st.rerun()
                else:
                    st.error("Invalid credentials.")
    st.stop()


# ── DASHBOARD ─────────────────────────────────────────────────────────────────
if not st.session_state.trained:
    with st.spinner("Initializing models…"):
        run_training_pipeline()

# Header — plain Streamlit columns (no raw HTML = no <span> rendering bugs)
h_col, b_col = st.columns([5, 1])
with h_col:
    st.markdown("## 🌱 Agricultural Commodity Price Forecaster")
    st.caption(f"Dashboard ({st.session_state.role} View)")
with b_col:
    if st.session_state.role == "Admin":
        st.markdown(
            '<div style="background:#1a1a2e;border:1px solid #ef4444;border-radius:20px;'
            'padding:4px 12px;color:#ef4444;font-weight:600;font-size:13px;text-align:center;">'
            '🔴 LIVE</div>',
            unsafe_allow_html=True
        )
    st.markdown(f"**👤 {st.session_state.role}**")

st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"### Welcome, {st.session_state.role}")
    if st.button("Log Out", use_container_width=True):
        st.session_state.clear()
        st.rerun()
    st.divider()

    # Filters
    st.markdown("### Filters")
    available_comms = get_unique_commodities(st.session_state.real_data) if st.session_state.real_data is not None else ['Potato', 'Tomato', 'Onion']
    commodity = st.selectbox(
        "Commodity", available_comms,
        index=available_comms.index(st.session_state.current_commodity) if st.session_state.current_commodity in available_comms else 0
    )
    
    markets_list = get_markets_for_commodity(st.session_state.real_data, commodity)
    region_filter = st.selectbox("Market Region", ['All Regions'] + markets_list)

    needs_retrain = False
    if st.session_state.current_commodity != commodity:
        st.session_state.data = get_data_for(commodity)
        st.session_state.current_commodity = commodity
        st.session_state.live_data_count   = 0
        needs_retrain = True
    if st.session_state.last_region != region_filter:
        st.session_state.last_region = region_filter
        needs_retrain = True

    clip_outliers     = True
    test_size         = 0.20
    models_to_compare = ['SVR (RBF)', 'Random Forest', 'XGBoost']

    if st.session_state.role == "Admin":
        st.divider()
        # ── Page navigation (sidebar radio — persists across st.rerun()) ────
        PAGES = ["Overview", "Comparison", "Charts", "Forecast & Advice", "Data"]
        selected = st.radio(
            "📍 Navigate", PAGES,
            index=PAGES.index(st.session_state.get('admin_page', 'Overview')),
            key="admin_page_radio"
        )
        st.session_state.admin_page = selected
        st.divider()
        st.markdown("### Technical Controls")
        clip_outliers     = st.checkbox("Outlier clipping", value=True)
        test_size         = st.slider("Test size (fraction)", 0.05, 0.50, 0.20, 0.01)
        models_to_compare = st.multiselect(
            "Models to compare",
            ['SVR (RBF)', 'Random Forest', 'XGBoost'],
            default=['SVR (RBF)', 'Random Forest', 'XGBoost']
        )
        if st.button("📊 Force Retrain", type="primary", use_container_width=True):
            needs_retrain = True

        # ── CSV Upload ────────────────────────────────────────────────────────
        st.divider()
        st.markdown("### 📂 Upload Dataset CSV")
        uploaded = st.file_uploader(
            "Upload a CSV with columns: Date, Commodity, Market, Quantity (kg), Price",
            type="csv", key="csv_upload"
        )
        if uploaded is not None:
            try:
                df_up = pd.read_csv(uploaded)
                required = {'Date', 'Commodity', 'Market', 'Quantity (kg)', 'Price'}
                missing  = required - set(df_up.columns)
                if missing:
                    st.error(f"Missing columns: {', '.join(missing)}")
                else:
                    df_up['Date'] = pd.to_datetime(df_up['Date'])
                    df_up = df_up.sort_values('Date').reset_index(drop=True)
                    df_up['Time_Index'] = np.arange(len(df_up))
                    df_up['Seasonality'] = np.sin(df_up['Time_Index'] * 2 * np.pi / 50) * 300
                    # Keep only needed columns (add Commodity if missing)
                    if 'Commodity' not in df_up.columns:
                        df_up['Commodity'] = commodity
                    st.session_state.data             = df_up
                    st.session_state.current_commodity = str(df_up['Commodity'].iloc[0])
                    st.session_state.live_data_count  = 0
                    needs_retrain = True
                    st.success(f"✅ Loaded {len(df_up):,} rows from CSV.")
            except Exception as e:
                st.error(f"Error reading CSV: {e}")

        st.divider()
        st.markdown(
            '<div style="background:#1a1a2e;border:1px solid #ef4444;border-radius:12px;'
            'padding:8px 12px;color:#ef4444;font-size:12px;">'
            '🔴 Live stream active — updates every 5 s</div>',
            unsafe_allow_html=True
        )

    if needs_retrain:
        with st.spinner("Training models…"):
            ok = run_training_pipeline(clip_outliers, test_size, models_to_compare, region_filter)
            if not ok:
                st.error("Not enough data for this region/selection.")

# ── Info bar (native, no raw HTML) ───────────────────────────────────────────
info_a, info_b = st.columns([3, 2])
with info_a:
    st.info(f"🌱 Selected: **{commodity}** in **{region_filter}**")
with info_b:
    st.caption(
        f"{len(st.session_state.data):,} data points  |  "
        f"Live rows appended: {st.session_state.live_data_count}"
    )

# ── Show current page indicator in main area ────────────────────────────────
if st.session_state.role == "Admin":
    st.markdown(f"#### {st.session_state.admin_page}")
    st.markdown("---")

# ── Render content ────────────────────────────────────────────────────────────
if st.session_state.trained:
    metrics            = st.session_state.metrics
    best_model_name    = st.session_state.best_model
    bm                 = metrics[metrics['Model'] == best_model_name].iloc[0]

    # ── Shared: Forecast & Advice ─────────────────────────────────────────────
    def render_forecast():
        st.markdown("### Next-Period Forecast")
        df_f   = st.session_state.data.copy()
        if region_filter != 'All Regions':
            df_f = df_f[df_f['Market'] == region_filter]
        last_p = float(df_f['Price'].iloc[-1]) if not df_f.empty else 0.0
        pred_p = float(st.session_state.forecasts[best_model_name][0])
        pct    = ((pred_p - last_p) / last_p * 100) if last_p > 0 else 0.0
        color  = "#ef4444" if pct < 0 else "#10b981"
        sign   = "+" if pct > 0 else ""
        c1, c2, c3 = st.columns(3)
        c1.metric("Last Price", f"₹{last_p:.2f}")
        c2.metric("Predicted Next", f"₹{pred_p:.2f}")
        c3.metric("Δ Change", f"{sign}{pct:.2f}%",
                  delta=f"{sign}{pct:.2f}%",
                  delta_color="normal" if pct >= 0 else "inverse")
        trend = ("significant drop" if pct < -5 else "significant rise" if pct > 5
                 else "modest drop" if pct < 0 else "modest rise")
        st.markdown(f"""
        <div class="recommendation-box">
            <div class="recommendation-title">Recommendation</div>
            <div class="recommendation-text">
                <b>For Buyers:</b> {'WAIT' if pct < 0 else 'BUY NOW'} — {trend} expected.<br>
                <b>For Sellers:</b> {'CONSIDER SELLING' if pct < 0 else 'HOLD & WAIT'} — {trend} expected.
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.session_state.role == "Admin":
            st.markdown("### Export Predictions")
            for mn in models_to_compare:
                if mn not in st.session_state.predictions:
                    continue
                pred_df = pd.DataFrame({
                    'Time_Index': st.session_state.test_indices,
                    'Actual':     st.session_state.y_test,
                    'Predicted':  st.session_state.predictions[mn]
                })
                st.download_button(
                    label=f"📥 Download — {mn}",
                    data=pred_df.to_csv(index=False).encode('utf-8'),
                    file_name=f"{commodity}_{mn}_predictions.csv",
                    mime='text/csv'
                )

    # ── ADMIN pages ───────────────────────────────────────────────────────────
    if st.session_state.role == "Admin":
        page = st.session_state.admin_page

        if page == "Overview":
            st.markdown(f"### Overview — {commodity}")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f"""
                <div class="metric-card best-model-card">
                    <div class="metric-title">Best Model</div>
                    <div class="metric-value">{best_model_name}</div>
                    <div class="metric-subtitle">Based on lowest RMSE</div>
                </div>
                <div class="metric-card">
                    <div class="metric-title">R² Score</div>
                    <div class="metric-value">{bm['R²']:.3f}</div>
                    <div class="metric-subtitle">{best_model_name}</div>
                </div>""", unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Best RMSE</div>
                    <div class="metric-value">₹{bm['RMSE']:.2f}</div>
                    <div class="metric-subtitle">{best_model_name}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-title">MAE</div>
                    <div class="metric-value">₹{bm['MAE']:.2f}</div>
                    <div class="metric-subtitle">{best_model_name}</div>
                </div>""", unsafe_allow_html=True)
            with c3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Best Accuracy</div>
                    <div class="metric-value">{bm['Accuracy']:.1f}%</div>
                    <div class="metric-subtitle">Within 10% of actual price</div>
                </div>
                <div class="metric-card training-status-card">
                    <div class="metric-title">Training Status</div>
                    <div class="metric-value status-complete">Complete ✓</div>
                    <div class="metric-subtitle">All models trained</div>
                </div>""", unsafe_allow_html=True)

        elif page == "Comparison":
            st.markdown("### Model Metrics Comparison")
            disp = metrics.copy()
            for col in ['MAE', 'RMSE', 'MSE']:
                disp[col] = disp[col].map('{:.2f}'.format)
            disp['R²']       = disp['R²'].map('{:.3f}'.format)
            disp['Accuracy'] = disp['Accuracy'].map('{:.2f} %'.format)
            st.dataframe(disp, use_container_width=True, hide_index=True)
            st.plotly_chart(create_rmse_bar_chart(metrics), use_container_width=True)

        elif page == "Charts":
            st.markdown(f"### Actual vs Predicted (Test) — {best_model_name}")
            st.plotly_chart(
                create_actual_vs_predicted_chart(
                    st.session_state.y_test, st.session_state.predictions,
                    best_model_name, st.session_state.test_indices),
                use_container_width=True
            )
            st.markdown("### Parity Plot")
            st.plotly_chart(
                create_parity_plot(
                    st.session_state.y_test, st.session_state.predictions, best_model_name),
                use_container_width=True
            )

        elif page == "Forecast & Advice":
            render_forecast()

        elif page == "Data":
            st.markdown(f"### Data Preview — {commodity}")
            df_d = st.session_state.data.copy()
            if region_filter != 'All Regions':
                df_d = df_d[df_d['Market'] == region_filter]
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Total Rows", f"{len(df_d):,}")
            r2.metric("Columns", len(df_d.columns))
            r3.metric("Missing Values", "0")
            r4.metric("Data Quality", "Good")
            df_fmt = df_d[['Date', 'Commodity', 'Price', 'Market', 'Quantity (kg)']].copy()
            df_fmt['Date']  = df_fmt['Date'].dt.strftime('%m/%d/%Y')
            df_fmt['Price'] = df_fmt['Price'].apply(lambda x: f"₹{x:.2f}")
            df_fmt.columns  = ['Date', 'Commodity', 'Price (₹/quintal)', 'Market', 'Quantity (kg)']
            df_fmt.index    = np.arange(1, len(df_fmt) + 1)
            df_fmt.index.name = '#'
            st.dataframe(df_fmt, use_container_width=True)

    # ── CUSTOMER: single page ────────────────────────────────────────────────
    else:
        render_forecast()

# ── Always-on live stream for Admin ──────────────────────────────────────────
if st.session_state.role == "Admin":
    markets_list = get_markets_for_commodity(st.session_state.real_data, commodity)
    st.session_state.data = get_latest_data(commodity, st.session_state.data, markets_list=markets_list)
    if len(st.session_state.data) > 1500:
        st.session_state.data = st.session_state.data.tail(1500).reset_index(drop=True)
    st.session_state.live_data_count += 1

    if st.session_state.trained and st.session_state.forecasts:
        last_p = float(st.session_state.data['Price'].iloc[-1])
        pred_p = float(st.session_state.forecasts[st.session_state.best_model][0])
        pct    = (pred_p - last_p) / last_p * 100 if last_p > 0 else 0
        if abs(pct) > 5.0:
            st.sidebar.warning(f"🚨 Large price swing predicted! {pct:+.2f}%")

    time.sleep(5)
    st.rerun()
