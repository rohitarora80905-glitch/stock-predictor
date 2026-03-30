# ============================================================
#  sliding_window.py  –  Build supervised dataset via sliding window
# ============================================================

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib, os
import config


def build_dataset(df: pd.DataFrame,
                  feature_cols: list[str] | None = None,
                  target_col: str = config.TARGET_COL,
                  window_size: int = config.WINDOW_SIZE,
                  forecast_step: int = config.FORECAST_STEP
                  ) -> tuple[np.ndarray, np.ndarray, MinMaxScaler, MinMaxScaler]:
    """
    Parameters
    ----------
    df            : enriched price DataFrame
    feature_cols  : columns to use as input features
    target_col    : column to predict
    window_size   : look-back period W
    forecast_step : how many steps ahead to predict

    Returns
    -------
    X      : shape (N, W, F)  – sliding windows of features
    y      : shape (N,)       – scaled target values
    scaler_X, scaler_y
    """
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c != "Close"]
        # Always include Close
        if target_col not in feature_cols:
            feature_cols = [target_col] + feature_cols

    feat_data   = df[feature_cols].values.astype(np.float32)
    target_data = df[[target_col]].values.astype(np.float32)

    # ---- scale features (MinMax per column) ----
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    feat_scaled = scaler_X.fit_transform(feat_data)

    # ---- scale target separately (needed to invert predictions) ----
    scaler_y = MinMaxScaler(feature_range=(0, 1))
    target_scaled = scaler_y.fit_transform(target_data).flatten()

    # ---- build sliding windows ----
    X_list, y_list = [], []
    for i in range(window_size, len(feat_scaled) - forecast_step + 1):
        X_list.append(feat_scaled[i - window_size : i])          # (W, F)
        y_list.append(target_scaled[i + forecast_step - 1])      # scalar

    X = np.array(X_list, dtype=np.float32)   # (N, W, F)
    y = np.array(y_list,  dtype=np.float32)  # (N,)

    print(f"[Window] X shape: {X.shape}  |  y shape: {y.shape}")
    return X, y, scaler_X, scaler_y


def train_val_test_split(X: np.ndarray, y: np.ndarray,
                          train_ratio: float = config.TRAIN_RATIO,
                          val_ratio:   float = config.VAL_RATIO
                          ) -> tuple:
    """
    Time-series safe split (no shuffle).
    Returns X_train, X_val, X_test, y_train, y_val, y_test
    """
    n = len(X)
    t = int(n * train_ratio)
    v = int(n * (train_ratio + val_ratio))

    return (X[:t], X[t:v], X[v:],
            y[:t], y[t:v], y[v:])


def save_scalers(scaler_X: MinMaxScaler, scaler_y: MinMaxScaler,
                 path_X: str = "saved_model/scaler_X.pkl",
                 path_y: str = "saved_model/scaler_y.pkl") -> None:
    os.makedirs(os.path.dirname(path_X), exist_ok=True)
    joblib.dump(scaler_X, path_X)
    joblib.dump(scaler_y, path_y)
    print(f"[Window] Scalers saved → {path_X}, {path_y}")


def load_scalers(path_X: str = "saved_model/scaler_X.pkl",
                 path_y: str = "saved_model/scaler_y.pkl"
                 ) -> tuple[MinMaxScaler, MinMaxScaler]:
    return joblib.load(path_X), joblib.load(path_y)
