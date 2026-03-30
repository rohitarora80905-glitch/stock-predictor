# 📈 Stock Price Prediction — LSTM + Sliding Window

A full end-to-end pipeline for stock price forecasting using a **Stacked LSTM with Temporal Attention**, trained on OHLCV data enriched with technical indicators, and framed as a supervised learning problem via a **sliding-window** approach.

---

## Project Structure

```
stock_prediction/
├── main.py            ← Orchestrates everything (entry point)
├── config.py          ← All hyper-parameters & paths (edit this first)
├── data_loader.py     ← Downloads & enriches stock data (yfinance + TA)
├── sliding_window.py  ← Builds (X, y) tensors from time series
├── model.py           ← LSTM + Temporal-Attention model definition
├── train.py           ← Training loop with EarlyStopping & LR scheduler
├── predict.py         ← Evaluation metrics & future forecasting
├── visualize.py       ← 5 publication-ready plots
├── requirements.txt   ← pip dependencies
└── saved_model/       ← Model + scalers (auto-created)
    ├── lstm_stock.keras
    ├── scaler_X.pkl
    └── scaler_y.pkl
```

---

## Quick Start

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline (AAPL by default)
python main.py

# 4. Different ticker or date range
python main.py --ticker TSLA --start 2019-01-01 --end 2024-06-01

# 5. Skip re-training (load saved model)
python main.py --skip-train

# 6. Forecast the next N days
python main.py --forecast 60
```

---

## How It Works

### 1. Data Loading (`data_loader.py`)
- Downloads OHLCV data via **yfinance**
- Adds derived features:
  - Price spreads (High-Low, Open-Close)
  - Volume moving average
  - **RSI (14)**, **MACD**, **Bollinger Band %B**
  - **SMA-20/50 crossover signal**

### 2. Sliding Window (`sliding_window.py`)
```
Day 0 ──────────────── Day W-1  →  predict Day W
         ↑ one window (W=60)
```
- Converts the time series into supervised samples `(X[i], y[i])`
- `X[i]` has shape `(W, F)` — W days × F features
- `y[i]` is the scaled closing price at `i + forecast_step`
- Separate **MinMaxScaler** for features (X) and target (y) so inverse-transform works cleanly
- **Time-series safe split** — no shuffling; train → val → test in chronological order

### 3. Model (`model.py`)
```
Input (W, F)
    │
LSTM-128 (return_sequences=True)
    │  Dropout(0.2)
LSTM-64  (return_sequences=True)
    │  Dropout(0.2)
TemporalAttention   ← learns which time steps matter most
    │
Dense-32 + ReLU
    │  Dropout(0.1)
Dense-1  (price output)
```
- **Huber loss** — robust to outlier price spikes vs plain MSE
- **Adam** optimizer with `ReduceLROnPlateau`
- **EarlyStopping** restores best weights automatically

### 4. Evaluation (`predict.py`)
| Metric | Description |
|--------|-------------|
| RMSE   | Root Mean Squared Error |
| MAE    | Mean Absolute Error |
| MAPE   | Mean Absolute Percentage Error |
| R²     | Coefficient of determination |
| Direction Acc | % days predicted up/down correctly |

### 5. Future Forecasting
- Auto-regressive multi-step forecast:
  the predicted price at step *t* is fed back as the Close feature for step *t+1*
- Returns a price series for the next N business days

---

## Configuration (`config.py`)
| Parameter | Default | Description |
|-----------|---------|-------------|
| `TICKER` | `AAPL` | Yahoo Finance symbol |
| `WINDOW_SIZE` | `60` | Look-back period in days |
| `FORECAST_STEP` | `1` | Prediction horizon |
| `TRAIN_RATIO` | `0.70` | Train fraction |
| `VAL_RATIO` | `0.15` | Validation fraction |
| `LSTM_UNITS_1` | `128` | First LSTM layer size |
| `LSTM_UNITS_2` | `64` | Second LSTM layer size |
| `EPOCHS` | `50` | Max training epochs |
| `BATCH_SIZE` | `32` | Mini-batch size |
| `DROPOUT` | `0.2` | Dropout rate |

---

## Output Plots (saved in `./plots/`)
| File | Contents |
|------|----------|
| `01_training_curves.png` | Loss & MAE across epochs |
| `02_full_predictions.png` | Actual vs predicted for all splits |
| `03_test_zoom.png` | Test set detail + residual bar chart |
| `04_future_forecast.png` | Historical + N-day forecast |
| `05_correlation.png` | Feature correlation heatmap |

---

## Disclaimer
> This project is for **educational purposes only**.
> Past stock performance is not indicative of future results.
> Do not use model predictions for real financial decisions.
