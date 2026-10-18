"""
Unit tests for Monthly Standardized Sensitivity Analysis in pyair2stream.
"""
import matplotlib.figure
import numpy as np
import pandas as pd
import pytest

import pyair2stream


def test_compute_monthly_sensitivity_synthetic():
    # Create 3 years of synthetic daily data
    dates = pd.date_range("2020-01-01", "2022-12-31", freq="D")
    rng = np.random.default_rng(42)

    # Air temperature with annual cycle
    doy = dates.dayofyear.to_numpy()
    air_temp = 10 + 10 * np.sin(2 * np.pi * (doy - 80) / 365) + rng.normal(0, 2, size=len(dates))

    # Discharge with spring peak
    flow = 5 + 3 * np.cos(2 * np.pi * (doy - 120) / 365) + rng.exponential(1, size=len(dates))

    # Water temperature generated with positive Ta dependence and negative Q dependence
    # T_w = 0.8 * T_a - 0.3 * ln(Q) + noise
    water_temp = 0.8 * air_temp - 0.3 * np.log(flow) + rng.normal(0, 0.5, size=len(dates))

    res_df = pyair2stream.compute_monthly_sensitivity(
        dates=dates,
        air_temp=air_temp,
        water_temp=water_temp,
        flow=flow,
        ta_window=1,
        detrend_month=False
    )

    assert isinstance(res_df, pd.DataFrame)
    assert len(res_df) == 12
    assert "beta_ta" in res_df.columns
    assert "beta_q" in res_df.columns
    assert "r2" in res_df.columns

    # Verify synthetic sensitivities recovery: beta_ta > 0, beta_q < 0 for summer months
    for m in [6, 7, 8]:
        row = res_df.loc[m]
        assert row["beta_ta"] > 0
        assert row["beta_q"] < 0
        assert 0 <= row["r2"] <= 1.0


def test_plot_monthly_sensitivity_returns_figure():
    dates = pd.date_range("2020-01-01", "2021-12-31", freq="D")
    rng = np.random.default_rng(123)
    air_temp = 10 + 8 * np.sin(2 * np.pi * dates.dayofyear / 365) + rng.normal(0, 1, len(dates))
    flow = 2 + rng.uniform(0.5, 3, len(dates))
    water_temp = 0.7 * air_temp - 0.2 * np.log(flow) + rng.normal(0, 0.5, len(dates))

    sens_df = pyair2stream.compute_monthly_sensitivity(dates, air_temp, water_temp, flow)
    fig, ax = pyair2stream.plot_monthly_sensitivity(sens_df)

    assert isinstance(fig, matplotlib.figure.Figure)
    assert ax is not None
