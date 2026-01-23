"""
ARIMA/SARIMA overview demo, inspired by MATLAB 'arimaOverviewMatlab.m'.

- Loads the classic AirPassengers monthly dataset via RDatasets (if online),
  otherwise falls back to a synthetic seasonal series.
- Applies log transform and differencing if requested.
- Plots data, ACF, PACF; fits a seasonal ARIMA and forecasts 60 steps.

Usage:
    python -m src.arima_overview --dataset airline --transform log --d 1
"""
from __future__ import annotations
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.api import datasets as sm_datasets
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_airline() -> pd.Series:
    # Try to get the AirPassengers dataset via RDatasets
    try:
        air = sm_datasets.get_rdataset("AirPassengers", "datasets", cache=True).data
        # Data is a monthly time series in a column 'value' or first column
        y = air.iloc[:, -1]
        # Create a monthly DatetimeIndex starting from 1949-01
        idx = pd.date_range(start="1949-01-01", periods=len(y), freq="MS")
        return pd.Series(y.values, index=idx, name="AirPassengers")
    except Exception:
        # Fallback: synthetic seasonal series
        rng = np.random.default_rng(0)
        t = np.arange(12 * 12)  # 12 years monthly
        seasonal = 100 + 20 * np.sin(2 * np.pi * t / 12)
        trend = 0.5 * t
        noise = rng.normal(0, 5, size=t.shape)
        y = seasonal + trend + noise
        idx = pd.date_range(start="1949-01-01", periods=len(y), freq="MS")
        return pd.Series(y, index=idx, name="SyntheticAirline")


def transform_series(y: pd.Series, transform: str, d: int) -> pd.Series:
    if transform == "log":
        y = np.log(y)
    if d == 1:
        y = y.diff().dropna()
    elif d == 2:
        y = y.diff().diff().dropna()
    return y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="airline", choices=["airline"], help="Dataset choice")
    parser.add_argument("--transform", type=str, default="log", choices=["none", "log"], help="Data transform")
    parser.add_argument("--d", type=int, default=1, choices=[0, 1, 2], help="Differencing order")
    args = parser.parse_args()

    y = load_airline()
    y_trans = transform_series(y, args.transform, args.d)

    # Plot data
    plt.figure(figsize=(8, 4))
    plt.plot(y.index, y.values, linewidth=2)
    plt.title(f"Data: {y.name}")
    plt.xlabel("time")
    plt.ylabel("measurement")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "arima_data.png", dpi=200)
    plt.close()

    # ADF Test
    try:
        adf_res = adfuller(y_trans.values)
        print(f"ADF p-value: {adf_res[1]:.4f}")
    except Exception:
        pass

    # ACF/PACF
    fig, axes = plt.subplots(3, 1, figsize=(8, 8))
    axes[0].plot(y_trans.index, y_trans.values, linewidth=2)
    axes[0].set_title("Transformed series")
    plot_acf(y_trans, ax=axes[1])
    plot_pacf(y_trans, ax=axes[2])
    fig.tight_layout()
    fig.savefig(OUT_DIR / "arima_acf_pacf.png", dpi=200)
    plt.close(fig)

    # Seasonal ARIMA example: SARIMAX with (p,d,q)x(P,D,Q,s)
    # Similar to MATLAB example: Constant=0, D=1, Seasonality=12, MA(1), SMA(12)
    order = (0, args.d, 1)
    seasonal_order = (0, 1, 1, 12)
    model = SARIMAX(y, order=order, seasonal_order=seasonal_order, trend='n', enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)

    # Forecast next 60 months
    steps = 60
    forecast = res.get_forecast(steps=steps)
    yF = forecast.predicted_mean
    conf = forecast.conf_int()
    upper = conf.iloc[:, 1]
    lower = conf.iloc[:, 0]

    plt.figure(figsize=(8, 4))
    plt.plot(y, color=(.75, .75, .75), label="Observed")
    plt.plot(yF.index, yF.values, 'r', linewidth=2, label="Forecast")
    plt.plot(upper.index, upper.values, 'k--', linewidth=1.5, label="95% Upper")
    plt.plot(lower.index, lower.values, 'k--', linewidth=1.5, label="95% Lower")
    plt.xlim([y.index[0], yF.index[-1]])
    plt.title("Forecast and 95% Forecast Interval")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "arima_forecast.png", dpi=200)
    plt.close()

    print("Saved: arima_data.png, arima_acf_pacf.png, arima_forecast.png in outputs/")


if __name__ == "__main__":
    main()
