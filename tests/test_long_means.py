"""
The means of whole seasons and years: scenario.season_means, held_out_range and correct_mean, and
the cross-validation's check of them (cross_validation.check_long_means; docs/METHODS.md §13).
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from pyair2stream import scenario
from pyair2stream.cross_validation import FoldResult, check_long_means
from pyair2stream.uncertainty import generate_ar1_noise


def test_season_means_of_calendar_years():
    dates = pd.date_range("2001-06-15", "2003-08-31")
    x = np.vstack([dates.month.to_numpy(float), 2.0 * dates.month])
    whole = scenario.season_means(x, dates)
    assert list(whole) == [2002]                                   # 2001 and 2003 are covered only in part
    assert whole[2002] == pytest.approx([dates[dates.year == 2002].month.to_numpy().mean() * k for k in (1, 2)])
    assert list(scenario.season_means(x, dates, months=[7, 8])) == [2001, 2002, 2003]
    assert scenario.season_means(x, dates, months=[7, 8])[2001][0] == pytest.approx(7.5)
    assert list(scenario.season_means(x, dates, months=[6, 7])) == [2002, 2003]      # half of June 2001 is missing
    assert list(scenario.season_means(x, dates, months=[6, 7], min_share=0.7)) == [2001, 2002, 2003]


def test_season_means_use_the_days_with_a_value():
    dates = pd.date_range("2001-01-01", "2001-12-31")
    x = np.ones(len(dates))
    x[:30] = np.nan
    x[40] = 336.0
    assert scenario.season_means(x, dates) == {}
    assert scenario.season_means(x, dates, min_share=0.9)[2001] == pytest.approx([2.0])
    with pytest.raises(ValueError, match="min_share"):
        scenario.season_means(x, dates, min_share=0)
    with pytest.raises(ValueError, match="calendar months"):
        scenario.season_means(x, dates, months=[13])


def test_season_that_spans_new_year_with_water_years():
    dates = pd.date_range("2001-10-01", "2003-09-30")
    water_year = dates.year + (dates.month >= 10)
    x = np.where(dates < "2002-10-01", 1.0, 3.0)
    winter = scenario.season_means(x, dates, months=[12, 1, 2], years=water_year)
    assert {y: v[0] for y, v in winter.items()} == {2002: 1.0, 2003: 3.0}
    assert list(scenario.season_means(x, dates, years=water_year)) == [2002, 2003]
    part = dates >= "2001-12-15"
    assert list(scenario.season_means(x[part], dates[part], months=[12, 1, 2], years=water_year[part])) == [2003]


def test_held_out_range_and_correct_mean_are_the_same_distribution():
    d = np.array([0.4, -0.2, 0.1, 0.7, np.nan])
    values = np.random.default_rng(0).normal(12.0, 0.01, 200_000)
    lo, hi = scenario.held_out_range(np.median(values), d, 90)
    half = student_t.ppf(0.95, 3) * np.nanstd(d, ddof=1) * np.sqrt(1.25)
    assert (lo + hi) / 2 == pytest.approx(12.0 + 0.25, abs=1e-3) and hi - lo == pytest.approx(2 * half)
    out = scenario.correct_mean(values, d, seed=1)
    assert np.percentile(out, [5, 95]) == pytest.approx([lo, hi], abs=0.02)
    np.testing.assert_array_equal(out, scenario.correct_mean(values, d, seed=1))
    assert scenario.correct_mean(values, d, seed=1, lower=12.0).min() == 12.0
    assert scenario.held_out_range(0.1, d, 90, lower=0.0)[0] == 0.0
    for call in (lambda: scenario.correct_mean(values, [0.1, 0.2]), lambda: scenario.held_out_range(1.0, [0.1, 0.2], 90)):
        with pytest.raises(ValueError, match="at least 3"):
            call()
    with pytest.raises(ValueError, match="one year"):
        scenario.correct_mean(np.ones((5, 3)), d)


def test_correct_statistic_with_the_spread_of_the_held_out_years():
    counts = np.random.default_rng(0).poisson(20, 50_000).astype(float)
    d = [4.0, -6.0, 1.0, 9.0, -3.0]
    out = scenario.correct_statistic(counts, d, seed=2, lower=0, spread="held-out")
    np.testing.assert_array_equal(out, scenario.correct_mean(counts, d, seed=2, lower=0))
    assert np.percentile(out, [5, 95]) == pytest.approx(scenario.held_out_range(20.0, d, 90), abs=0.5)
    # The default is unchanged: the simulations' own spread.
    np.testing.assert_array_equal(scenario.correct_statistic(counts, d, seed=2, lower=0),
                                  scenario.correct_statistic(counts, d, seed=2, lower=0, spread="simulated"))
    with pytest.raises(ValueError, match="spread must be"):
        scenario.correct_statistic(counts, d, spread="measured")


@pytest.mark.parametrize("n", [3, 5, 10])
def test_the_range_holds_as_often_as_stated_for_any_number_of_years(n):
    d = np.random.default_rng(n).normal(0.3, 0.5, (20_000, n + 1))
    inside = [lo <= row[-1] <= hi for row in d[:4000]
              for lo, hi in [scenario.held_out_range(0.0, row[:-1], 90)]]
    assert np.mean(inside) == pytest.approx(0.9, abs=0.016)        # 3.4 standard errors


def _folds(n_years, year_sd, sigma=0.6, rho=0.8, seed=0):
    """Held-out years with AR(1) errors and, on top, a shift of the whole year."""
    rng = np.random.default_rng(seed)
    folds = []
    for k in range(n_years):
        dates = pd.date_range(f"{2000 + k}-01-01", f"{2000 + k}-12-31")
        sim = 12 - 8 * np.cos(2 * np.pi * (dates.day_of_year.to_numpy() - 20) / 365)
        obs = sim + generate_ar1_noise(len(dates), sigma, rho, [(0, len(dates) - 1)], rng) + rng.normal(0, year_sd)
        obs[rng.random(len(dates)) < 0.05] = -999.0
        folds.append(FoldResult(fold_id=k, label=str(2000 + k), held_out_start=dates[0], held_out_end=dates[-1],
                                n_obs_held_out=int((obs != -999).sum()), par_best=np.zeros(8), nse=np.nan,
                                kge=np.nan, rmse=np.nan, obs_held_out=obs, sim_held_out=sim, dates_held_out=dates,
                                sigma=sigma, rho=rho, years_held_out=dates.year.to_numpy(), ice_floor=0.0))
    return folds


def test_check_finds_years_that_run_warm_or_cold_and_the_correction_allows_for_them():
    per_year, summary = check_long_means(_folds(60, year_sd=0.4), n_simulations=300, seed=1)
    summary = summary.set_index("period")
    assert list(summary.index) == list(scenario.LONG_MEANS) and (summary.n_years == 60).all()
    assert (summary.share_inside < 0.65).all()
    assert (summary.share_inside_corrected >= 0.8).all()
    assert (summary.sd_deviation > 1.5 * summary.simulated_sd).all()
    assert set(per_year.season_months) == {"6 7 8 9", "all"}
    # Each year is judged with the other years only.
    row = per_year[per_year.period == "yearly mean"].iloc[0]
    others = per_year[(per_year.period == "yearly mean") & (per_year.year != row.year)].deviation
    assert scenario.held_out_range(row["median"], others, 90) == pytest.approx((row.corrected_lower, row.corrected_upper))


def test_check_with_too_few_years_or_days():
    per_year, summary = check_long_means(_folds(3, year_sd=0.0), season_months=[7, 8], n_simulations=50, seed=1)
    assert len(per_year) == 6 and per_year.inside_corrected.isna().all()
    assert summary.share_inside_corrected.isna().all()
    folds = _folds(4, year_sd=0.0)
    folds[0].obs_held_out[:200] = -999.0                           # season mean from what is left, no yearly mean
    per_year, _ = check_long_means(folds, season_months=[9, 10], n_simulations=50, seed=1)
    assert per_year.groupby("period").size().to_dict() == {"season mean": 4, "yearly mean": 3}


def test_aggregate_says_that_long_means_are_too_narrow(capsys):
    dates = pd.date_range("2001-01-01", "2002-12-31")
    for freq, how, noted in (("MS", "mean", False), ("30D", "mean", False), ("7D", "mean", False),
                             ("YS", "mean", True), ("QS", "sum", True), ("90D", "mean", True), ("YS", "max", False)):
        scenario.aggregate(np.ones((1, len(dates))), dates, how=how, freq=freq)
        assert ("correct_mean" in capsys.readouterr().out) == noted, (freq, how)
