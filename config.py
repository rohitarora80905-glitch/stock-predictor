# ============================================================
#  config.py  –  Central configuration for Stock Prediction
# ============================================================

# ---------- Data ----------
TICKER        = "AAPL"          # Stock ticker symbol
START_DATE    = "2018-01-01"    # Historical data start
END_DATE      = "2024-01-01"    # Historical data end
TARGET_COL    = "Close"         # Column to predict

# ---------- Sliding Window ----------
WINDOW_SIZE   = 60              # Number of past days used as features
FORECAST_STEP = 1               # How many days ahead to predict

# ---------- Features ----------
FEATURE_COLS  = ["Close", "Open", "High", "Low", "Volume"]
USE_TECHNICAL = True            # Add RSI, MACD, Bollinger Bands

# ---------- Train / Val / Test split ----------
TRAIN_RATIO   = 0.70
VAL_RATIO     = 0.15
# TEST_RATIO  = remaining 0.15 (automatic)

# ---------- Model (LSTM) ----------
LSTM_UNITS_1  = 128
LSTM_UNITS_2  = 64
DENSE_UNITS   = 32
DROPOUT       = 0.2
LEARNING_RATE = 1e-3

# ---------- Training ----------
EPOCHS        = 50
BATCH_SIZE    = 32
PATIENCE      = 10              # EarlyStopping patience

# ---------- Paths ----------
MODEL_PATH    = "saved_model/lstm_stock.keras"
SCALER_PATH   = "saved_model/scaler.pkl"
PLOT_DIR      = "plots"
