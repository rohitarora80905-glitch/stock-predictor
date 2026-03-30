# ============================================================
#  predict.py  –  Evaluation, metrics & future forecasting
# ============================================================

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras
import config


# ------------------------------------------------------------------
# Core prediction helpers
# ------------------------------------------------------------------

def predict_scaled(model: keras.Model,
                   X: np.ndarray) -> np.ndarray:
    """Raw model output in scaled [0,1] space."""
    return model.predict(X, batch_size=config.BATCH_SIZE, verbose=0).flatten()


def invert_scale(y_scaled: np.ndarray,
                 scaler_y: MinMaxScaler) -> np.ndarray:
    """Bring predictions back to original price scale."""
    return scaler_y.inverse_transform(y_scaled.reshape(-1, 1)).flatten()


# ------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------

def evaluate(y_true: np.ndarray,
             y_pred: np.ndarray,
             label:  str = "Test") -> dict:
    """
    Compute MAE, RMSE, MAPE, R² on original-scale values.
    """
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100
    r2   = r2_score(y_true, y_pred)

    metrics = {
        "RMSE":  rmse,
        "MAE":   mae,
        "MAPE":  mape,
        "R2":    r2
    }

    print(f"\n{'='*40}")
    print(f"  {label} Metrics")
    print(f"{'='*40}")
    print(f"  RMSE  : {rmse:>10.4f}")
    print(f"  MAE   : {mae:>10.4f}")
    print(f"  MAPE  : {mape:>10.2f}%")
    print(f"  R²    : {r2:>10.4f}")
    print(f"{'='*40}\n")
    return metrics


# ------------------------------------------------------------------
# Direction accuracy (up/down)
# ------------------------------------------------------------------

def direction_accuracy(y_true: np.ndarray,
                       y_pred: np.ndarray) -> float:
    """
    Fraction of days where predicted direction (up/down) matches actual.
    """
    actual_dir    = np.sign(np.diff(y_true))
    predicted_dir = np.sign(np.diff(y_pred))
    acc = np.mean(actual_dir == predicted_dir) * 100
    print(f"  Direction Accuracy : {acc:.2f}%")
    return acc


# ------------------------------------------------------------------
# Multi-step future forecast
# ------------------------------------------------------------------

def forecast_future(model:     keras.Model,
                    last_window: np.ndarray,   # (W, F) – last known window
                    scaler_X:  MinMaxScaler,
                    scaler_y:  MinMaxScaler,
                    n_steps:   int = 30) -> np.ndarray:
    """
    Autoregressively predict n_steps days beyond the dataset.

    Strategy: slide the window forward, replacing the Close column (index 0)
    with the newly predicted value at each step.

    Returns
    -------
    prices : np.ndarray of shape (n_steps,)  in original price scale
    """
    window = last_window.copy()          # (W, F)
    preds_scaled = []

    # Identify the index of 'Close' in the feature array
    close_col_idx = 0   # Close is always first feature (see sliding_window.py)

    for _ in range(n_steps):
        inp   = window[np.newaxis, :, :]            # (1, W, F)
        p_sc  = model.predict(inp, verbose=0)[0, 0] # scalar, scaled
        preds_scaled.append(p_sc)

        # Roll window forward, insert predicted close in Close column
        new_row          = window[-1].copy()
        new_row[close_col_idx] = p_sc
        window           = np.vstack([window[1:], new_row])

    prices = scaler_y.inverse_transform(
        np.array(preds_scaled, dtype=np.float32).reshape(-1, 1)
    ).flatten()
    return prices
