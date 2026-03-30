# ============================================================
#  app.py  –  Streamlit Web App for Stock Price Prediction
# ============================================================

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys, os

# ── Page Config (MUST be first Streamlit call) ──────────────
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    h1, h2, h3 {
        font-family: 'Space Mono', monospace;
    }

    .main { background-color: #0d1117; }

    .stApp {
        background: linear-gradient(135deg, #0d1117 0%, #161b22 100%);
        color: #e6edf3;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #161b22;
        border-right: 1px solid #30363d;
    }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: #1c2128;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 16px;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #238636, #2ea043);
        color: white;
        border: none;
        border-radius: 8px;
        font-family: 'Space Mono', monospace;
        font-size: 14px;
        padding: 10px 24px;
        width: 100%;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #2ea043, #3fb950);
        box-shadow: 0 0 20px rgba(46,160,67,0.4);
        transform: translateY(-1px);
    }

    /* Input fields */
    .stTextInput > div > div > input,
    .stSelectbox > div > div,
    .stNumberInput > div > div > input {
        background: #21262d;
        color: #e6edf3;
        border: 1px solid #30363d;
        border-radius: 8px;
    }

    /* Slider */
    .stSlider > div { color: #e6edf3; }

    /* Info boxes */
    .info-card {
        background: #1c2128;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
    }

    .stat-label {
        font-family: 'Space Mono', monospace;
        font-size: 11px;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .stat-value {
        font-family: 'Space Mono', monospace;
        font-size: 22px;
        font-weight: 700;
        color: #3fb950;
    }

    .hero-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(90deg, #3fb950, #58a6ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }

    .hero-sub {
        font-family: 'DM Sans', sans-serif;
        color: #8b949e;
        font-size: 1rem;
        margin-top: 4px;
    }

    .tag {
        display: inline-block;
        background: #21262d;
        border: 1px solid #30363d;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 11px;
        font-family: 'Space Mono', monospace;
        color: #58a6ff;
        margin: 2px;
    }

    /* Hide Streamlit branding */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }

    /* Section headers */
    .section-header {
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 12px;
        padding-bottom: 8px;
        border-bottom: 1px solid #30363d;
    }

    div[data-testid="stExpander"] {
        background: #1c2128;
        border: 1px solid #30363d;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ── Imports from project ─────────────────────────────────────
try:
    import config
    from data_loader    import load_data
    from sliding_window import build_dataset, train_val_test_split, save_scalers
    from model          import build_model
    from train          import train as run_training
    from predict        import (predict_scaled, invert_scale,
                                evaluate, direction_accuracy, forecast_future)
except ImportError as e:
    st.error(f"❌ Import error: {e}. Make sure all project files are in the same folder as app.py.")
    st.stop()


# ── Helper: Plotly theme ─────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans", color="#e6edf3"),
    xaxis=dict(gridcolor="#21262d", linecolor="#30363d", showspike=True,
               spikecolor="#58a6ff", spikethickness=1),
    yaxis=dict(gridcolor="#21262d", linecolor="#30363d"),
    legend=dict(bgcolor="rgba(22,27,34,0.8)", bordercolor="#30363d",
                borderwidth=1),
    hovermode="x unified",
    margin=dict(l=10, r=10, t=40, b=10)
)


# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="hero-title">📈 StockAI</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">LSTM + Attention Predictor</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<div class="section-header">📌 Stock Settings</div>', unsafe_allow_html=True)

    ticker = st.text_input("Ticker Symbol", value="AAPL",
                           placeholder="e.g. TSLA, MSFT, GOOGL").upper().strip()

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", value=pd.to_datetime("2018-01-01"))
    with col2:
        end_date   = st.date_input("End Date",   value=pd.to_datetime("2024-01-01"))

    st.markdown("---")
    st.markdown('<div class="section-header">⚙️ Model Settings</div>', unsafe_allow_html=True)

    window_size   = st.slider("Window Size (days)", 20, 120, 60)
    forecast_days = st.slider("Forecast Days",       5,  60, 30)
    epochs        = st.slider("Max Epochs",          10, 100, 50)

    use_technical = st.toggle("Use Technical Indicators", value=True)

    st.markdown("---")

    run_btn = st.button("🚀  Run Prediction")

    st.markdown("---")
    st.markdown('<div class="section-header">🏷️ Model Architecture</div>', unsafe_allow_html=True)
    st.markdown("""
    <span class="tag">LSTM × 2</span>
    <span class="tag">Attention</span>
    <span class="tag">Huber Loss</span>
    <span class="tag">EarlyStopping</span>
    <span class="tag">MinMaxScaler</span>
    """, unsafe_allow_html=True)


# ── Main area ────────────────────────────────────────────────
st.markdown('<div class="hero-title">Stock Price Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Deep Learning with Stacked LSTM + Temporal Attention</div>',
            unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

if not run_btn:
    # ── Landing state ────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="info-card">
            <div class="stat-label">Model Type</div>
            <div style="font-family:'Space Mono';font-size:18px;color:#58a6ff;margin-top:6px;">
                LSTM + Attention
            </div>
            <div style="color:#8b949e;font-size:13px;margin-top:8px;">
                Stacked bidirectional LSTM with custom temporal attention pooling
            </div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="info-card">
            <div class="stat-label">Features</div>
            <div style="font-family:'Space Mono';font-size:18px;color:#f78166;margin-top:6px;">
                13 Indicators
            </div>
            <div style="color:#8b949e;font-size:13px;margin-top:8px;">
                OHLCV + RSI, MACD, Bollinger Bands, SMA crossover, volatility spreads
            </div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="info-card">
            <div class="stat-label">Pipeline</div>
            <div style="font-family:'Space Mono';font-size:18px;color:#3fb950;margin-top:6px;">
                End-to-End
            </div>
            <div style="color:#8b949e;font-size:13px;margin-top:8px;">
                Auto-download → Feature engineering → Train → Evaluate → Forecast
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.info("👈  Configure your settings in the sidebar, then click **🚀 Run Prediction** to start.")
    st.stop()


# ══════════════════════════════════════════════════════════════
#  PIPELINE EXECUTION
# ══════════════════════════════════════════════════════════════

# Patch config with user settings
config.TICKER        = ticker
config.START_DATE    = str(start_date)
config.END_DATE      = str(end_date)
config.WINDOW_SIZE   = window_size
config.EPOCHS        = epochs
config.USE_TECHNICAL = use_technical

progress = st.progress(0, text="Starting pipeline…")
status   = st.empty()


# ── Step 1: Load Data ─────────────────────────────────────────
status.info(f"📥  Downloading **{ticker}** data from Yahoo Finance…")
try:
    df = load_data()
except Exception as e:
    st.error(f"❌ Data download failed: {e}")
    st.stop()

progress.progress(15, text="Data downloaded ✅")


# ── Step 2: Build Dataset ─────────────────────────────────────
status.info("🔧  Engineering features and building sliding windows…")
try:
    X, y, scaler_X, scaler_y = build_dataset(df)
    (X_train, X_val, X_test,
     y_train, y_val, y_test) = train_val_test_split(X, y)
    save_scalers(scaler_X, scaler_y)
except Exception as e:
    st.error(f"❌ Dataset build failed: {e}")
    st.stop()

progress.progress(30, text="Dataset ready ✅")


# ── Step 3: Train Model ───────────────────────────────────────
status.info(f"🧠  Training LSTM model (up to {epochs} epochs, early stopping enabled)…")
try:
    model, history = run_training(X_train, y_train, X_val, y_val)
except Exception as e:
    st.error(f"❌ Training failed: {e}")
    st.stop()

progress.progress(70, text="Model trained ✅")


# ── Step 4: Predict ───────────────────────────────────────────
status.info("🔮  Generating predictions…")
pred_train = invert_scale(predict_scaled(model, X_train), scaler_y)
pred_val   = invert_scale(predict_scaled(model, X_val),   scaler_y)
pred_test  = invert_scale(predict_scaled(model, X_test),  scaler_y)

true_train = invert_scale(y_train, scaler_y)
true_val   = invert_scale(y_val,   scaler_y)
true_test  = invert_scale(y_test,  scaler_y)

progress.progress(85, text="Predictions ready ✅")


# ── Step 5: Align dates ───────────────────────────────────────
offset      = config.WINDOW_SIZE
all_dates   = df.index[offset : offset + len(y)]
n_train     = len(y_train)
n_val       = len(y_val)
dates_train = all_dates[:n_train]
dates_val   = all_dates[n_train : n_train + n_val]
dates_test  = all_dates[n_train + n_val:]


# ── Step 6: Metrics ───────────────────────────────────────────
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def calc_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100
    r2   = r2_score(y_true, y_pred)
    da   = np.mean(np.sign(np.diff(y_true)) == np.sign(np.diff(y_pred))) * 100
    return dict(RMSE=rmse, MAE=mae, MAPE=mape, R2=r2, DA=da)

m = calc_metrics(true_test, pred_test)


# ── Step 7: Future Forecast ───────────────────────────────────
status.info(f"📅  Forecasting next {forecast_days} business days…")
future_prices = forecast_future(model, X[-1], scaler_X, scaler_y, n_steps=forecast_days)
future_dates  = pd.bdate_range(
    start=df.index[-1] + pd.Timedelta(days=1), periods=forecast_days
)

progress.progress(100, text="Pipeline complete ✅")
status.success(f"✅  Done! Showing results for **{ticker}**")


# ══════════════════════════════════════════════════════════════
#  RESULTS DISPLAY
# ══════════════════════════════════════════════════════════════

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-header">📊 Test Set Performance</div>', unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("RMSE",               f"${m['RMSE']:.2f}")
c2.metric("MAE",                f"${m['MAE']:.2f}")
c3.metric("MAPE",               f"{m['MAPE']:.2f}%")
c4.metric("R² Score",           f"{m['R2']:.4f}")
c5.metric("Direction Accuracy", f"{m['DA']:.1f}%")

st.markdown("<br>", unsafe_allow_html=True)


# ── Chart 1: Full Prediction Overview ────────────────────────
st.markdown('<div class="section-header">📈 Actual vs Predicted – Full History</div>',
            unsafe_allow_html=True)

fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x=dates_train, y=true_train, name="Train – Actual",
    line=dict(color="#8b949e", width=1.5), opacity=0.7
))
fig1.add_trace(go.Scatter(
    x=dates_train, y=pred_train, name="Train – Predicted",
    line=dict(color="#58a6ff", width=1, dash="dot"), opacity=0.7
))
fig1.add_trace(go.Scatter(
    x=dates_val, y=true_val, name="Val – Actual",
    line=dict(color="#e3b341", width=1.5), opacity=0.85
))
fig1.add_trace(go.Scatter(
    x=dates_val, y=pred_val, name="Val – Predicted",
    line=dict(color="#d29922", width=1, dash="dot"), opacity=0.85
))
fig1.add_trace(go.Scatter(
    x=dates_test, y=true_test, name="Test – Actual",
    line=dict(color="#3fb950", width=2)
))
fig1.add_trace(go.Scatter(
    x=dates_test, y=pred_test, name="Test – Predicted",
    line=dict(color="#f78166", width=2)
))
# Shade splits
fig1.add_vrect(x0=str(dates_val[0].date()),  x1=str(dates_val[-1].date()),
               fillcolor="#e3b341", opacity=0.04, line_width=0)
fig1.add_vrect(x0=str(dates_test[0].date()), x1=str(dates_test[-1].date()),
               fillcolor="#3fb950",  opacity=0.04, line_width=0)
fig1.update_layout(**PLOT_LAYOUT, title=f"{ticker} — Train / Val / Test Splits", height=420)
st.plotly_chart(fig1, use_container_width=True)


# ── Chart 2: Test Zoom ────────────────────────────────────────
st.markdown('<div class="section-header">🔍 Test Period Zoom</div>', unsafe_allow_html=True)

fig2 = go.Figure()
fig2.add_trace(go.Scatter(
    x=dates_test, y=true_test, name="Actual",
    line=dict(color="#3fb950", width=2.5),
    fill=None
))
fig2.add_trace(go.Scatter(
    x=dates_test, y=pred_test, name="Predicted",
    line=dict(color="#f78166", width=2.5, dash="dash")
))
# Error ribbon
upper = pred_test + m["MAE"]
lower = pred_test - m["MAE"]
fig2.add_trace(go.Scatter(
    x=np.concatenate([dates_test, dates_test[::-1]]),
    y=np.concatenate([upper, lower[::-1]]),
    fill="toself", fillcolor="rgba(247,129,102,0.1)",
    line=dict(color="rgba(255,255,255,0)"),
    name="±MAE Band", hoverinfo="skip"
))
fig2.update_layout(**PLOT_LAYOUT,
    title=f"{ticker} — Test Set (MAE Band = ±${m['MAE']:.2f})", height=380)
st.plotly_chart(fig2, use_container_width=True)


# ── Chart 3: Future Forecast ──────────────────────────────────
st.markdown('<div class="section-header">🔭 Future Forecast</div>', unsafe_allow_html=True)

# Show last 60 days of real data + forecast
look_back  = 60
hist_dates = df.index[-look_back:]
hist_close = df["Close"].values[-look_back:]

fig3 = go.Figure()
fig3.add_trace(go.Scatter(
    x=hist_dates, y=hist_close,
    name="Historical Close",
    line=dict(color="#58a6ff", width=2)
))
# Connect last real point to first forecast
connect_dates  = [hist_dates[-1], future_dates[0]]
connect_prices = [hist_close[-1], future_prices[0]]
fig3.add_trace(go.Scatter(
    x=connect_dates, y=connect_prices,
    line=dict(color="#e3b341", width=1.5, dash="dot"),
    showlegend=False
))
fig3.add_trace(go.Scatter(
    x=future_dates, y=future_prices,
    name=f"Forecast ({forecast_days}d)",
    line=dict(color="#e3b341", width=2.5),
    mode="lines+markers",
    marker=dict(size=5, color="#e3b341")
))
# Forecast confidence band (widens over time)
sigma = m["RMSE"]
band_upper = future_prices + sigma * np.sqrt(np.arange(1, forecast_days + 1) / 5)
band_lower = future_prices - sigma * np.sqrt(np.arange(1, forecast_days + 1) / 5)
fig3.add_trace(go.Scatter(
    x=np.concatenate([future_dates, future_dates[::-1]]),
    y=np.concatenate([band_upper, band_lower[::-1]]),
    fill="toself", fillcolor="rgba(227,179,65,0.12)",
    line=dict(color="rgba(255,255,255,0)"),
    name="Uncertainty Band", hoverinfo="skip"
))
fig3.add_vline(x=str(hist_dates[-1].date()),
               line_dash="dash", line_color="#8b949e",
               annotation_text="Today", annotation_font_color="#8b949e")
fig3.update_layout(**PLOT_LAYOUT,
    title=f"{ticker} — {forecast_days}-Day Forecast", height=400)
st.plotly_chart(fig3, use_container_width=True)

# Forecast table
st.markdown('<div class="section-header">📅 Forecast Table</div>', unsafe_allow_html=True)
forecast_df = pd.DataFrame({
    "Date":          [d.date() for d in future_dates],
    "Predicted Price": [f"${p:,.2f}" for p in future_prices],
    "Change vs Today": [f"{((p - hist_close[-1]) / hist_close[-1]) * 100:+.2f}%"
                         for p in future_prices]
})
st.dataframe(forecast_df, use_container_width=True, hide_index=True)


# ── Chart 4: Training Curves ──────────────────────────────────
if history:
    st.markdown('<div class="section-header">🏋️ Training History</div>', unsafe_allow_html=True)
    fig4 = make_subplots(rows=1, cols=2,
                          subplot_titles=("Loss (Huber)", "MAE"))
    fig4.add_trace(go.Scatter(y=history["loss"],     name="Train Loss",
                              line=dict(color="#58a6ff", width=2)), row=1, col=1)
    fig4.add_trace(go.Scatter(y=history["val_loss"], name="Val Loss",
                              line=dict(color="#f78166", width=2)), row=1, col=1)
    fig4.add_trace(go.Scatter(y=history["mae"],      name="Train MAE",
                              line=dict(color="#58a6ff", width=2)), row=1, col=2)
    fig4.add_trace(go.Scatter(y=history["val_mae"],  name="Val MAE",
                              line=dict(color="#f78166", width=2)), row=1, col=2)
    fig4.update_layout(**PLOT_LAYOUT, height=320,
                        title="Model Training Curves",
                        showlegend=True)
    fig4.update_xaxes(gridcolor="#21262d")
    fig4.update_yaxes(gridcolor="#21262d")
    st.plotly_chart(fig4, use_container_width=True)


# ── Chart 5: Technical Indicators ────────────────────────────
if use_technical and "RSI" in df.columns:
    st.markdown('<div class="section-header">📉 Technical Indicators</div>', unsafe_allow_html=True)

    with st.expander("Show Technical Indicators", expanded=False):
        fig5 = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            row_heights=[0.5, 0.25, 0.25],
            subplot_titles=("Price + Bollinger Bands", "RSI", "MACD")
        )
        # Price
        fig5.add_trace(go.Scatter(x=df.index, y=df["Close"],
                                   name="Close", line=dict(color="#58a6ff", width=1.5)),
                       row=1, col=1)
        # Bollinger
        bb_upper = df["Close"].rolling(20).mean() + 2 * df["Close"].rolling(20).std()
        bb_lower = df["Close"].rolling(20).mean() - 2 * df["Close"].rolling(20).std()
        fig5.add_trace(go.Scatter(x=df.index, y=bb_upper,
                                   line=dict(color="#3fb950", width=0.8, dash="dot"),
                                   name="BB Upper"), row=1, col=1)
        fig5.add_trace(go.Scatter(x=df.index, y=bb_lower,
                                   line=dict(color="#f78166", width=0.8, dash="dot"),
                                   fill="tonexty", fillcolor="rgba(255,255,255,0.03)",
                                   name="BB Lower"), row=1, col=1)
        # RSI
        fig5.add_trace(go.Scatter(x=df.index, y=df["RSI"],
                                   line=dict(color="#e3b341", width=1.5),
                                   name="RSI"), row=2, col=1)
        fig5.add_hline(y=70, line_dash="dash", line_color="#f78166",
                       row=2, col=1, annotation_text="Overbought")
        fig5.add_hline(y=30, line_dash="dash", line_color="#3fb950",
                       row=2, col=1, annotation_text="Oversold")
        # MACD
        fig5.add_trace(go.Scatter(x=df.index, y=df["MACD"],
                                   line=dict(color="#58a6ff", width=1.5),
                                   name="MACD"), row=3, col=1)
        fig5.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"],
                                   line=dict(color="#f78166", width=1.5),
                                   name="Signal"), row=3, col=1)
        fig5.update_layout(**PLOT_LAYOUT, height=600, showlegend=True)
        fig5.update_xaxes(gridcolor="#21262d")
        fig5.update_yaxes(gridcolor="#21262d")
        st.plotly_chart(fig5, use_container_width=True)


# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#8b949e;font-size:12px;font-family:'Space Mono',monospace;">
    Built with LSTM + Temporal Attention &nbsp;|&nbsp; Data via Yahoo Finance &nbsp;|&nbsp; Not financial advice
</div>
""", unsafe_allow_html=True)
