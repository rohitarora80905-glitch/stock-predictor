# ============================================================
#  main.py  –  Orchestrates the full stock prediction pipeline
# ============================================================
#
#  Usage:
#      python main.py               # full pipeline (train + predict)
#      python main.py --skip-train  # load saved model, only predict
#      python main.py --ticker TSLA # override ticker from CLI
#
# ============================================================

import argparse
import os
import numpy as np
import pandas as pd

# ── local imports ──────────────────────────────────────────
import config
from data_loader   import load_data
from sliding_window import (build_dataset, train_val_test_split,
                             save_scalers, load_scalers)
from model         import build_model, load_model
from train         import train as run_training
from predict       import (predict_scaled, invert_scale,
                            evaluate, direction_accuracy, forecast_future)
from visualize     import (plot_training_curves, plot_predictions,
                            plot_test_zoom, plot_forecast, plot_correlation,
                            print_plot_summary)


# ── CLI ────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stock Price Prediction – LSTM + Sliding Window")
    p.add_argument("--ticker",      type=str,  default=config.TICKER)
    p.add_argument("--start",       type=str,  default=config.START_DATE)
    p.add_argument("--end",         type=str,  default=config.END_DATE)
    p.add_argument("--window",      type=int,  default=config.WINDOW_SIZE)
    p.add_argument("--epochs",      type=int,  default=config.EPOCHS)
    p.add_argument("--skip-train",  action="store_true",
                   help="Load a pre-trained model instead of training")
    p.add_argument("--forecast",    type=int,  default=30,
                   help="Number of future days to forecast")
    return p.parse_args()


# ── Pipeline ────────────────────────────────────────────────
def main() -> None:
    args = parse_args()

    # Override config with CLI values (makes config mutable for this session)
    config.TICKER      = args.ticker
    config.START_DATE  = args.start
    config.END_DATE    = args.end
    config.WINDOW_SIZE = args.window
    config.EPOCHS      = args.epochs

    print("\n" + "="*60)
    print(f"  Stock Prediction Pipeline  |  {config.TICKER}")
    print("="*60 + "\n")

    # ── 1. Load & enrich data ──────────────────────────────
    df = load_data()
    plot_correlation(df)

    # ── 2. Build sliding-window dataset ───────────────────
    X, y, scaler_X, scaler_y = build_dataset(df)
    (X_train, X_val, X_test,
     y_train, y_val, y_test) = train_val_test_split(X, y)

    save_scalers(scaler_X, scaler_y)

    # ── 3. Train or load ───────────────────────────────────
    if args.skip_train and os.path.exists(config.MODEL_PATH):
        model = load_model(config.MODEL_PATH)
        scaler_X, scaler_y = load_scalers()
        history = None
    else:
        model, history = run_training(X_train, y_train, X_val, y_val)
        if history:
            plot_training_curves(history)

    # ── 4. Predict on all splits ───────────────────────────
    pred_train = invert_scale(predict_scaled(model, X_train), scaler_y)
    pred_val   = invert_scale(predict_scaled(model, X_val),   scaler_y)
    pred_test  = invert_scale(predict_scaled(model, X_test),  scaler_y)

    true_train = invert_scale(y_train, scaler_y)
    true_val   = invert_scale(y_val,   scaler_y)
    true_test  = invert_scale(y_test,  scaler_y)

    # ── 5. Align dates ─────────────────────────────────────
    # Window consumes the first WINDOW_SIZE rows → shift index
    offset      = config.WINDOW_SIZE
    all_dates   = df.index[offset : offset + len(y)]

    n_train = len(y_train)
    n_val   = len(y_val)

    dates_train = all_dates[:n_train]
    dates_val   = all_dates[n_train : n_train + n_val]
    dates_test  = all_dates[n_train + n_val :]

    # ── 6. Evaluate ────────────────────────────────────────
    evaluate(true_train, pred_train, "Train")
    evaluate(true_val,   pred_val,   "Validation")
    metrics = evaluate(true_test, pred_test, "Test")
    direction_accuracy(true_test, pred_test)

    # ── 7. Visualise ───────────────────────────────────────
    plot_predictions(dates_train, true_train, pred_train,
                     dates_val,   true_val,   pred_val,
                     dates_test,  true_test,  pred_test)

    plot_test_zoom(dates_test, true_test, pred_test, metrics)

    # ── 8. Future forecast ────────────────────────────────
    last_window  = X[-1]   # most recent window, shape (W, F), already scaled
    future_prices = forecast_future(model, last_window, scaler_X, scaler_y,
                                    n_steps=args.forecast)

    last_date    = df.index[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1),
                                  periods=args.forecast)

    print(f"\n[Forecast] Next {args.forecast} business-day prices:")
    for d, p in zip(future_dates, future_prices):
        print(f"  {d.date()}  →  ${p:,.2f}")

    plot_forecast(df, future_dates, future_prices)

    print_plot_summary()
    print("\n[Done] Pipeline complete.")


if __name__ == "__main__":
    main()
