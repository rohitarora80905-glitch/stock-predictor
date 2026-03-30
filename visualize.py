# ============================================================
#  visualize.py  –  All plotting routines
# ============================================================
#
#  FIX: Use the 'Agg' backend so plots render correctly in
#  headless / server / SSH / WSL environments where a GUI
#  display is unavailable.  Every figure is saved to disk
#  via _save(); plt.show() is removed (it blocks or silently
#  fails in non-GUI environments).
# ============================================================

import os
import numpy as np
import pandas as pd

import matplotlib
# ── Set non-interactive backend BEFORE importing pyplot ──────
# This must come before `import matplotlib.pyplot`.
# Agg renders to PNG files without needing any display at all.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
import config

plt.style.use("seaborn-v0_8-darkgrid")

COLORS = {
    "actual":   "#2196F3",
    "train":    "#4CAF50",
    "val":      "#FF9800",
    "test":     "#F44336",
    "forecast": "#9C27B0",
    "loss":     "#E91E63",
}

os.makedirs(config.PLOT_DIR, exist_ok=True)

# Track saved files so main() can print a summary
_saved_plots: list = []


# ---- Helpers ----

def _save(fig: plt.Figure, name: str) -> None:
    path = os.path.join(config.PLOT_DIR, f"{name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)          # free memory; no GUI popup needed
    _saved_plots.append(path)
    print(f"[Plot] Saved → {path}")


def print_plot_summary() -> None:
    """Call once at the end of main() to show where all graphs were saved."""
    if not _saved_plots:
        return
    print("\n" + "─" * 60)
    print(f"  {len(_saved_plots)} graph(s) saved to '{config.PLOT_DIR}/':")
    for p in _saved_plots:
        print(f"    • {p}")
    print("─" * 60)
    print("  Open the PNG files above to view all graphs.\n")


# ------------------------------------------------------------------
# 1. Training curves
# ------------------------------------------------------------------

def plot_training_curves(history: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History", fontsize=14, fontweight="bold")

    for ax, metric, title in zip(
        axes,
        [("loss", "val_loss"), ("mae", "val_mae")],
        ["Huber Loss", "Mean Absolute Error"]
    ):
        ax.plot(history[metric[0]], label="Train", color=COLORS["train"])
        ax.plot(history[metric[1]], label="Validation", color=COLORS["val"], linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()

    plt.tight_layout()
    _save(fig, "01_training_curves")


# ------------------------------------------------------------------
# 2. Full prediction overlay
# ------------------------------------------------------------------

def plot_predictions(dates_train, y_train_true, y_train_pred,
                     dates_val,   y_val_true,   y_val_pred,
                     dates_test,  y_test_true,  y_test_pred) -> None:
    fig, ax = plt.subplots(figsize=(16, 7))
    fig.suptitle(f"{config.TICKER} – Actual vs Predicted (all splits)",
                 fontsize=14, fontweight="bold")

    ax.plot(dates_train, y_train_true, color=COLORS["actual"],
            linewidth=1.2, label="Actual", alpha=0.8)
    ax.plot(dates_train, y_train_pred, color=COLORS["train"],
            linewidth=1, linestyle="--", label="Train pred", alpha=0.9)
    ax.plot(dates_val,   y_val_pred,   color=COLORS["val"],
            linewidth=1, linestyle="--", label="Val pred",   alpha=0.9)
    ax.plot(dates_test,  y_test_true,  color=COLORS["actual"],
            linewidth=1.2, alpha=0.8)
    ax.plot(dates_test,  y_test_pred,  color=COLORS["test"],
            linewidth=1.5, linestyle="--", label="Test pred", alpha=0.9)

    ax.axvspan(dates_train[0], dates_train[-1], alpha=0.05, color=COLORS["train"])
    ax.axvspan(dates_val[0],   dates_val[-1],   alpha=0.08, color=COLORS["val"])
    ax.axvspan(dates_test[0],  dates_test[-1],  alpha=0.08, color=COLORS["test"])

    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.set_xlabel("Date"); ax.set_ylabel("Price (USD)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    _save(fig, "02_full_predictions")


# ------------------------------------------------------------------
# 3. Test-set zoom
# ------------------------------------------------------------------

def plot_test_zoom(dates_test, y_test_true, y_test_pred, metrics) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 9),
                             gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(f"{config.TICKER} – Test Set Prediction Detail",
                 fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.plot(dates_test, y_test_true, color=COLORS["actual"], linewidth=2, label="Actual")
    ax.plot(dates_test, y_test_pred, color=COLORS["test"],
            linewidth=1.8, linestyle="--", label="Predicted")
    ax.fill_between(dates_test, y_test_true, y_test_pred,
                    alpha=0.15, color=COLORS["test"])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.set_ylabel("Price (USD)")

    txt = (f"RMSE={metrics['RMSE']:.2f}  MAE={metrics['MAE']:.2f}  "
           f"MAPE={metrics['MAPE']:.2f}%  R²={metrics['R2']:.4f}")
    ax.text(0.01, 0.97, txt, transform=ax.transAxes, fontsize=9,
            va="top", bbox=dict(boxstyle="round", fc="white", alpha=0.7))
    ax.legend()

    ax2 = axes[1]
    residuals = y_test_pred - y_test_true
    ax2.bar(dates_test, residuals, color=COLORS["test"], alpha=0.6, width=1)
    ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax2.set_xlabel("Date"); ax2.set_ylabel("Residual")

    plt.tight_layout()
    _save(fig, "03_test_zoom")


# ------------------------------------------------------------------
# 4. Future forecast
# ------------------------------------------------------------------

def plot_forecast(df, future_dates, future_prices, lookback: int = 120) -> None:
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.suptitle(f"{config.TICKER} – {config.FORECAST_STEP}-step Future Forecast",
                 fontsize=14, fontweight="bold")

    hist = df["Close"].iloc[-lookback:]
    ax.plot(hist.index, hist.values, color=COLORS["actual"],
            linewidth=2, label="Historical Close")
    ax.plot(future_dates, future_prices, color=COLORS["forecast"],
            linewidth=2, linestyle="--", label="Forecast",
            marker="o", markersize=4)

    std_approx = hist.std() * 0.05
    ax.fill_between(future_dates,
                    future_prices - 2 * std_approx,
                    future_prices + 2 * std_approx,
                    alpha=0.2, color=COLORS["forecast"],
                    label="±2σ band (approx)")

    ax.axvline(hist.index[-1], color="gray", linestyle=":", linewidth=1.5,
               label="Forecast start")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.set_xlabel("Date"); ax.set_ylabel("Price (USD)")
    ax.legend()
    plt.tight_layout()
    _save(fig, "04_future_forecast")


# ------------------------------------------------------------------
# 5. Feature correlation heatmap
# ------------------------------------------------------------------

def plot_correlation(df) -> None:
    import seaborn as sns
    numeric_cols = df.select_dtypes(include=np.number).columns
    corr = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="RdYlGn", center=0, vmin=-1, vmax=1,
                linewidths=0.5, ax=ax)
    ax.set_title(f"{config.TICKER} – Feature Correlation Matrix",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(fig, "05_correlation")
