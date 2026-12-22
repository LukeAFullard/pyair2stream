import numpy as np
import pandas as pd
import pytest
from datetime import date
from pyair2stream.config import CommonData
from pyair2stream.cross_validation import (
    CVConfig, assign_year_groups, build_folds, run_leave_one_year_out_cv,
    count_blocks, jackknife_rows, summarize, FoldResult
)

@pytest.fixture
def dummy_data(tmp_path):
    data = CommonData()
    data.folder = str(tmp_path)  # calibration runs write their history here, not the working directory
    n_tot = 365 * 4 + 1   # 2010-01-01 to 2013-12-31 (2012 is a leap year): whole years
    data.n_tot = n_tot
    data.date = np.zeros((n_tot, 3), dtype=np.int32)

    start_date = pd.Timestamp("2010-01-01")
    dates = pd.date_range(start_date, periods=n_tot, freq="D")
    data.date[:, 0] = dates.year
    data.date[:, 1] = dates.month
    data.date[:, 2] = dates.day

    return data

def test_assign_year_groups_calendar(dummy_data):
    wy = assign_year_groups(dummy_data, water_year_start_month=1)
    assert np.all(wy == dummy_data.date[:, 0])

def test_assign_year_groups_water_year(dummy_data):
    wy = assign_year_groups(dummy_data, water_year_start_month=10)
    # 2010-09-30 should be 2010
    idx_sept = np.where((dummy_data.date[:, 0] == 2010) & (dummy_data.date[:, 1] == 9))[0][-1]
    assert wy[idx_sept] == 2010
    # 2010-10-01 should be 2011
    idx_oct = np.where((dummy_data.date[:, 0] == 2010) & (dummy_data.date[:, 1] == 10))[0][0]
    assert wy[idx_oct] == 2011

def test_build_folds_single_year(dummy_data):
    dummy_data.Twat_obs = np.ones(dummy_data.n_tot)
    # min_train_years=1, skip_first_year=True -> first 2 years skipped
    config = CVConfig(unit="year", n_years_per_fold=1, water_year_start_month=1, min_train_years=1, skip_first_year=True)
    folds = build_folds(dummy_data, config)
    assert len(folds) == 2 # 2012, 2013 (2010 and 2011 skipped)
    assert folds[0][0] == "2012"
    assert folds[1][0] == "2013"

def test_build_folds_n_years(dummy_data):
    dummy_data.Twat_obs = np.ones(dummy_data.n_tot)
    config = CVConfig(unit="n_years", n_years_per_fold=2, water_year_start_month=1, min_train_years=0, skip_first_year=True)
    folds = build_folds(dummy_data, config)
    # 2010 skipped. 2011, 2012, 2013 remain. Blocks of 2 -> [2011, 2012]
    # 2013 is dropped because it's a partial block.
    assert len(folds) == 1
    assert folds[0][0] == "2011-2012"

def test_cross_validation_leak_prevention(dummy_data):
    """
    Regression test ensuring that held-out observations are masked using the hardcoded
    MISSING_DATA_SENTINEL, regardless of the user's `mineff_index` setting.
    """
    from pyair2stream.cross_validation import _mask_fold
    from pyair2stream.model import aggregation, statis

    # Set mineff_index to a plausible but non-sentinel value (e.g. 0.5)
    dummy_data.mineff_index = 0.5
    dummy_data.gap_tolerant = False

    n_tot = dummy_data.n_tot
    dummy_data.Tair = np.ones(n_tot) * 10
    dummy_data.Twat_obs = np.ones(n_tot) * 10  # Genuinely 10 everywhere
    dummy_data.Q = np.ones(n_tot) * 10
    dummy_data.tt = np.linspace(0, 4, n_tot)

    dummy_data.parmin = np.array([-5, -5, -5, -1, 0, 0, 0, -1], dtype=np.float64)
    dummy_data.parmax = np.array([15, 1.5, 5, 1, 20, 10, 1, 5], dtype=np.float64)
    dummy_data.par = np.zeros(8, dtype=np.float64)
    dummy_data.par_best = np.zeros(8, dtype=np.float64)
    dummy_data.flag_par = np.ones(8, dtype=int)
    dummy_data.Twat_mod = np.zeros(n_tot)
    dummy_data.Twat_mod_agg = np.zeros(n_tot)
    dummy_data.Twat_obs_agg = np.zeros(n_tot)
    dummy_data.I_pos = np.zeros(n_tot, dtype=np.int32)
    dummy_data.I_inf = np.zeros(n_tot, dtype=np.int32)
    dummy_data.time_res = "1d"
    dummy_data.parmin = np.array([-5, -5, -5, -1, 0, 0, 0, -1], dtype=np.float64)
    dummy_data.parmax = np.array([15, 1.5, 5, 1, 20, 10, 1, 5], dtype=np.float64)
    dummy_data.par = np.zeros(8, dtype=np.float64)
    dummy_data.par_best = np.zeros(8, dtype=np.float64)
    dummy_data.flag_par = np.ones(8, dtype=int)

    # Define a mock fold targeting the second half of the data
    fold_idx = np.arange(n_tot // 2, n_tot)

    # 1. Base case: no masking, everything is valid
    # Since time_res is "1d", statis will set eval_mask to true and populates I_inf
    dummy_data.eval_mask = np.ones(n_tot, dtype=bool)
    aggregation(dummy_data)
    statis(dummy_data)
    n_dat_unmasked = dummy_data.n_dat

    # aggregation skips the first 365 days of warm-up padding when counting n_dat
    assert n_dat_unmasked == n_tot - 365

    # 2. Mask the fold
    orig_twat, orig_tair, orig_q = _mask_fold(dummy_data, fold_idx)

    # Verify the masking used the codebase sentinel, NOT mineff_index
    assert np.all(dummy_data.Twat_obs[fold_idx] == -999.0)

    # 3. Re-aggregate to rebuild I_inf and I_pos mapping
    aggregation(dummy_data)
    statis(dummy_data)
    n_dat_masked = dummy_data.n_dat

    # The masked rows should be fully excluded from the calibration objective size (n_dat)
    assert n_dat_masked == n_dat_unmasked - len(fold_idx)

    # The valid objective indices (I_inf) must not contain any indices from fold_idx
    for valid_agg_idx in range(n_dat_masked):
        # I_inf[:, 2] stores the original row index matching the target array
        original_row_idx = dummy_data.I_inf[valid_agg_idx, 2]
        assert original_row_idx not in fold_idx, "Data leak: held-out row entered calibration objective"

def test_run_leave_one_year_out_cv(dummy_data):
    # Seed numpy random to de-flake the stochastic optimizers with tiny particle/run counts
    np.random.seed(42)
    # PSO_mode draws from its own local np.random.Generator, so seed via data.random_seed.
    dummy_data.random_seed = 42

    dummy_data.gap_tolerant = False
    dummy_data.n_run = 10
    dummy_data.version = 5
    dummy_data.mod_num = "RK4"
    n_tot = dummy_data.n_tot
    dummy_data.Tair = np.sin(np.linspace(0, 4 * np.pi, n_tot)) + 10
    dummy_data.Twat_obs = np.sin(np.linspace(0, 4 * np.pi, n_tot)) * 0.8 + 10
    dummy_data.Q = np.ones(n_tot) * 10
    dummy_data.tt = np.linspace(0, 4, n_tot)

    dummy_data.parmin = np.zeros(8)
    dummy_data.parmax = np.ones(8) * 10
    dummy_data.par = np.ones(8)
    dummy_data.par_best = np.ones(8)
    dummy_data.flag_par = np.ones(8, dtype=bool)

    # Initialize required arrays
    dummy_data.Twat_mod = np.zeros(n_tot)
    dummy_data.Twat_mod_agg = np.zeros(n_tot)
    dummy_data.Twat_obs_agg = np.zeros(n_tot)
    dummy_data.I_pos = np.zeros(n_tot, dtype=np.int32)
    dummy_data.I_inf = np.zeros(n_tot, dtype=np.int32)

    # Needs a runmode for the fallback optimizer override
    dummy_data.runmode = 'PSO'
    dummy_data.time_res = "1d"
    dummy_data.n_particles = 5
    dummy_data.mod_num = "RK4"
    dummy_data.fun_obj = "NSE"
    dummy_data.objective_function = "NSE"
    dummy_data.fun_obj = "NSE"

    config = CVConfig(
        unit="year",
        n_years_per_fold=1,
        water_year_start_month=1,
        min_train_years=1,
        skip_first_year=True,
        optimizer_overrides={"n_run": 2}
    )

    # Back up original obs to ensure they aren't mutated permanently
    orig_obs = dummy_data.Twat_obs.copy()

    results = run_leave_one_year_out_cv(dummy_data, config, 'PSO')

    # 2010 skipped (skip_first_year), 2011 skipped (min_train_years) -> 2012, 2013 tested
    assert len(results) == 2
    assert results[0].label == "2012"
    assert results[1].label == "2013"

    # Verify no permanent mutation
    np.testing.assert_array_equal(dummy_data.Twat_obs, orig_obs)

    # Verify we got metrics
    for r in results:
        assert not np.isnan(r.rmse)

def test_run_leave_one_year_out_cv_gap_tolerant(dummy_data):
    from pyair2stream.cross_validation import run_leave_one_year_out_cv, summarize
    np.random.seed(42)
    # PSO_mode draws from its own local np.random.Generator, so seed via data.random_seed.
    dummy_data.random_seed = 42

    dummy_data.gap_tolerant = True
    dummy_data.n_run = 10
    dummy_data.version = 5
    n_tot = dummy_data.n_tot
    dummy_data.Tair = np.sin(np.linspace(0, 4 * np.pi, n_tot)) + 10
    dummy_data.Twat_obs = np.sin(np.linspace(0, 4 * np.pi, n_tot)) * 0.8 + 10
    dummy_data.Q = np.ones(n_tot) * 10
    dummy_data.tt = np.linspace(0, 4, n_tot)

    dummy_data.parmin = np.zeros(8)
    dummy_data.parmax = np.ones(8) * 10
    dummy_data.par = np.ones(8)
    dummy_data.par_best = np.ones(8)
    dummy_data.flag_par = np.ones(8, dtype=bool)

    # Initialize required arrays
    dummy_data.Twat_mod = np.zeros(n_tot)
    dummy_data.Twat_mod_agg = np.zeros(n_tot)
    dummy_data.Twat_obs_agg = np.zeros(n_tot)
    dummy_data.I_pos = np.zeros(n_tot, dtype=np.int32)
    dummy_data.I_inf = np.zeros(n_tot, dtype=np.int32)

    # Required for compute_qmedia
    dummy_data._n_tot_raw = n_tot - 365
    dummy_data.doy_climatology = np.zeros(366)

    dummy_data.segments = [(0, n_tot - 1)]

    # Needs a runmode for the fallback optimizer override
    dummy_data.runmode = 'PSO'
    dummy_data.time_res = "1d"
    dummy_data.n_particles = 5
    dummy_data.mod_num = "RK4"
    dummy_data.fun_obj = "NSE"
    dummy_data.objective_function = "NSE"

    config = CVConfig(
        unit="year",
        n_years_per_fold=1,
        water_year_start_month=1,
        min_train_years=1,
        skip_first_year=True,
        min_valid_obs=1,
        optimizer_overrides={"n_run": 2, "n_particles": 2} # speed up test
    )

    results = run_leave_one_year_out_cv(dummy_data, config, 'PSO')

    assert len(results) > 0, "CV did not return any results"
    for r in results:
        assert r.nse >= -1e6  # Just verify it computed something

    df = summarize(results)
    assert not df.empty

    # Assert data was restored
    assert (dummy_data.Tair != -999.0).all()
    assert (dummy_data.Q != -999.0).all()

def test_run_leave_one_year_out_cv_may_hold_out_the_first_year(dummy_data):
    from pyair2stream.cross_validation import run_leave_one_year_out_cv
    np.random.seed(42)

    dummy_data.gap_tolerant = False
    dummy_data.n_run = 10
    dummy_data.version = 5
    n_tot = dummy_data.n_tot
    dummy_data.Tair = np.sin(np.linspace(0, 4 * np.pi, n_tot)) + 10
    dummy_data.Twat_obs = np.sin(np.linspace(0, 4 * np.pi, n_tot)) * 0.8 + 10
    dummy_data.Q = np.ones(n_tot) * 10
    dummy_data.tt = np.linspace(0, 4, n_tot)

    dummy_data.Twat_mod_agg = np.zeros(n_tot)
    dummy_data.Twat_obs_agg = np.zeros(n_tot)
    dummy_data.I_pos = np.zeros(n_tot, dtype=np.int32)
    dummy_data.I_inf = np.zeros(n_tot, dtype=np.int32)
    dummy_data.time_res = "1d"
    dummy_data.parmin = np.array([-5, -5, -5, -1, 0, 0, 0, -1], dtype=np.float64)
    dummy_data.parmax = np.array([15, 1.5, 5, 1, 20, 10, 1, 5], dtype=np.float64)
    dummy_data.par = np.zeros(8, dtype=np.float64)
    dummy_data.par_best = np.zeros(8, dtype=np.float64)
    dummy_data.flag_par = np.ones(8, dtype=int)
    dummy_data.Twat_mod = np.zeros(n_tot)
    dummy_data.mod_num = "RK4"
    dummy_data.fun_obj = "NSE"
    dummy_data.folder = ""
    dummy_data.station = "test"
    dummy_data.series = "test"

    # We want to test unit="n_years", water_year_start_month=10, skip_first_year=False, min_train_years=0
    # Our dummy data is 4 years (1460 days) starting 2010-01-01
    # 2010 water year (Oct 2009-Sep 2010): first 273 days (Jan 1 to Sep 30 2010)
    # 2011 water year (Oct 2010-Sep 2011): next 365 days
    # 2012 water year (Oct 2011-Sep 2012): next 366 days (leap)
    # 2013 water year (Oct 2012-Sep 2013): next 365 days
    # 2014 water year (Oct 2013-Dec 2013): remaining 91 days
    config = CVConfig(
        unit="n_years",
        n_years_per_fold=2,
        water_year_start_month=10,
        min_train_years=0,
        skip_first_year=False,
        optimizer_overrides={"n_run": 2, "n_particles": 2}
    )

    # Allowed now: the first year needs no earlier data (0.5.1). Two-year blocks, the short
    # trailing one dropped. (This fixture has no warm-up block, so its first rows are not
    # checked for a partial year; test_a_partial_first_or_last_year... covers that.)
    with pytest.warns(UserWarning, match="short trailing"):
        results = run_leave_one_year_out_cv(dummy_data, config, 'PSO')
    assert len(results) == 1


def test_every_whole_year_is_held_out_by_default(dummy_data):
    dummy_data.Twat_obs = np.ones(dummy_data.n_tot)
    assert [label for label, _ in build_folds(dummy_data, CVConfig())] == ["2010", "2011", "2012", "2013"]


def test_holding_out_the_first_year_hides_its_copy_in_the_warm_up(tmp_path):
    from pyair2stream.cross_validation import _mask_fold, _restore_fold
    dates = pd.date_range("2010-01-01", "2012-12-31")
    data = CommonData()
    data.n_tot = 365 + len(dates)
    data.date = np.full((data.n_tot, 3), -999, dtype=np.int32)
    data.date[365:, 0], data.date[365:, 1], data.date[365:, 2] = dates.year, dates.month, dates.day
    data.Twat_obs = np.arange(data.n_tot, dtype=np.float64)
    data.Twat_obs[:365] = data.Twat_obs[365:730]
    data.Tair, data.Q = np.ones(data.n_tot), np.ones(data.n_tot)
    before = data.Twat_obs.copy()
    folds = dict(build_folds(data, CVConfig()))
    assert list(folds) == ["2010", "2011", "2012"]
    saved = _mask_fold(data, folds["2010"])
    assert np.all(data.Twat_obs[:365] == -999.0) and np.all(data.Twat_obs[folds["2010"]] == -999.0)
    _restore_fold(data, folds["2010"], *saved)
    np.testing.assert_array_equal(data.Twat_obs, before)
    saved = _mask_fold(data, folds["2011"])       # a later year: the warm-up keeps its copy of 2010
    np.testing.assert_array_equal(data.Twat_obs[:365], before[:365])
    _restore_fold(data, folds["2011"], *saved)
    np.testing.assert_array_equal(data.Twat_obs, before)


def test_jackknife_reduces_to_the_standard_jackknife_when_every_block_is_held_out():
    from scipy import stats
    rng = np.random.default_rng(0)
    par = rng.normal(size=(6, 8))
    se, lower, upper = jackknife_rows(par, n_blocks=6)
    n = 6
    standard = np.sqrt((n - 1) / n * np.sum((par - par.mean(0)) ** 2, axis=0))
    np.testing.assert_allclose([se[f"p{i + 1}"] for i in range(8)], standard)
    t = stats.t.ppf(0.95, n - 1)
    np.testing.assert_allclose([upper[f"p{i + 1}"] for i in range(8)], par.mean(0) + t * standard)
    np.testing.assert_allclose([lower[f"p{i + 1}"] for i in range(8)], par.mean(0) - t * standard)
    assert lower["fold"] == "jackknife_90_lower" and upper["fold"] == "jackknife_90_upper"


def test_jackknife_scales_up_when_some_blocks_are_never_held_out():
    # 6 folds from a record of 8 blocks: SE^2 = (n-1)^2 / (n * (m-1)) * sum of squares, with n = 8, m = 6
    par = np.random.default_rng(1).normal(size=(6, 8))
    se = jackknife_rows(par, n_blocks=8)[0]
    ss = np.sum((par - par.mean(0)) ** 2, axis=0)
    np.testing.assert_allclose([se[f"p{i + 1}"] for i in range(8)], np.sqrt((7 ** 2) / (8 * 5) * ss))
    with pytest.raises(ValueError, match="at least 2 folds"):
        jackknife_rows(par[:1], n_blocks=8)
    with pytest.raises(ValueError, match="n_blocks"):
        jackknife_rows(par, n_blocks=4)


def test_unwrap_phase_moves_only_values_across_new_year():
    from pyair2stream.config import unwrap_phase
    x = np.array([0.40, 0.55, 0.69])
    np.testing.assert_array_equal(unwrap_phase(x), x)
    np.testing.assert_array_equal(unwrap_phase([1.02, 0.97, 1.05]), [1.02, 0.97, 1.05])   # bounds past 1
    np.testing.assert_allclose(unwrap_phase([0.98, 0.99, np.nan, 0.01]), [0.98, 0.99, np.nan, 1.01])
    np.testing.assert_allclose(unwrap_phase([0.98, 0.02, 0.01]), [-0.02, 0.02, 0.01])


def test_jackknife_of_the_seasonal_timing_does_not_break_at_new_year():
    # The same folds, half a year apart: the interval must have the same width around the shifted centre.
    middle = np.array([0.490, 0.495, 0.499, 0.505, 0.500, 0.497])
    par = np.tile(np.arange(8.0), (6, 1))
    par[:, 6] = middle
    se, lo, hi = jackknife_rows(par, n_blocks=6, phase=(6,))
    plain = jackknife_rows(par, n_blocks=6)
    assert (se["p7"], lo["p7"], hi["p7"]) == tuple(r["p7"] for r in plain)      # unchanged away from New Year
    par[:, 6] = (middle + 0.5) % 1.0
    se2, lo2, hi2 = jackknife_rows(par, n_blocks=6, phase=(6,))
    assert se2["p7"] == pytest.approx(se["p7"])
    assert hi2["p7"] - lo2["p7"] == pytest.approx(hi["p7"] - lo["p7"])
    assert (lo2["p7"] - lo["p7"]) % 1 == pytest.approx(0.5)
    assert hi2["p7"] - lo2["p7"] < 0.1 < jackknife_rows(par, n_blocks=6)[2]["p7"] - lo2["p7"]
    # Folds all over the year: the interval is the whole year, no wider.
    par[:, 6] = [0.0, 0.2, 0.4, 0.55, 0.7, 0.9]
    _, lo3, hi3 = jackknife_rows(par, n_blocks=6, phase=(6,))
    assert hi3["p7"] - lo3["p7"] == pytest.approx(1.0)


def test_summarize_treats_a7_as_a_time_of_year():
    def fold(k, a7):
        return FoldResult(fold_id=k, label=str(2001 + k), held_out_start=pd.Timestamp("2001-01-01"),
                          held_out_end=pd.Timestamp("2001-12-31"), n_obs_held_out=365, nse=0.9, kge=0.9,
                          rmse=0.5, par_best=np.array([1, 1, 1, 0, 0, 1, a7, 0]),
                          obs_held_out=np.ones(3), sim_held_out=np.ones(3))
    t = summarize([fold(k, a) for k, a in enumerate((0.99, 0.995, 0.005, 0.99))], n_blocks=4).set_index("fold")
    assert t.loc["mean", "p7"] == pytest.approx(0.995) and t.loc["std", "p7"] < 0.01
    assert 0.9 < t.loc["jackknife_90_lower", "p7"] < 0.995 < t.loc["jackknife_90_upper", "p7"] < 1.1
    assert t.loc["2003", "p7"] == 0.005                      # each fold's value as fitted


def test_summarize_adds_jackknife_rows_and_count_blocks(dummy_data):
    config = CVConfig(unit="year")
    assert count_blocks(dummy_data, config) == 4          # 2010-2013
    results = []
    for k, year in enumerate((2012, 2013)):
        results.append(FoldResult(fold_id=k, label=str(year), held_out_start=pd.Timestamp(f"{year}-01-01"),
                                  held_out_end=pd.Timestamp(f"{year}-12-31"), n_obs_held_out=365,
                                  nse=0.9, kge=0.9, rmse=0.5, par_best=np.arange(8) + k,
                                  obs_held_out=np.ones(3), sim_held_out=np.ones(3)))
    df = summarize(results, n_blocks=4).set_index("fold")
    assert {"jackknife_se", "jackknife_90_lower", "jackknife_90_upper"} <= set(df.index)
    assert "jackknife_se" not in summarize(results).set_index("fold").index


def test_gap_tolerant_cv_does_not_score_the_unscored_start_of_a_segment(dummy_data):
    """A real forcing gap inside a held-out year starts a new segment. Its first
    warmup_drop_days begin from an approximate temperature and are not scored in
    calibration (docs/METHODS.md §10), so cross-validation must not score them either."""
    dummy_data.random_seed = 42
    dummy_data.gap_tolerant = True
    dummy_data.version = 5
    n_tot = dummy_data.n_tot
    dummy_data.Tair = np.sin(np.linspace(0, 4 * np.pi, n_tot)) + 10
    dummy_data.Twat_obs = np.sin(np.linspace(0, 4 * np.pi, n_tot)) * 0.8 + 10
    gap = np.where((dummy_data.date[:, 0] == 2012) & (dummy_data.date[:, 1] == 6)
                   & (dummy_data.date[:, 2] <= 5))[0]          # 1-5 June 2012
    dummy_data.Tair[gap] = -999.0
    dummy_data.Q = np.ones(n_tot) * 10
    dummy_data.tt = np.linspace(0, 4, n_tot)
    dummy_data.parmin = np.zeros(8)
    dummy_data.parmax = np.ones(8) * 10
    dummy_data.par = np.ones(8)
    dummy_data.par_best = np.ones(8)
    dummy_data.flag_par = np.ones(8, dtype=bool)
    dummy_data.Twat_mod = np.zeros(n_tot)
    dummy_data._n_tot_raw = n_tot - 365
    dummy_data.runmode = 'PSO'
    dummy_data.time_res = "1d"
    dummy_data.n_run = 2
    dummy_data.n_particles = 2
    dummy_data.mod_num = "CRN"
    dummy_data.fun_obj = "NSE"

    config = CVConfig(unit="year", min_train_years=1, skip_first_year=True, min_valid_obs=1)
    results = {r.label: r for r in run_leave_one_year_out_cv(dummy_data, config, 'PSO')}

    # 2012 has 366 days: 5 in the gap and the first 15 after it are not scored.
    assert results["2012"].n_obs_held_out == 366 - 5 - dummy_data.warmup_drop_days
    assert results["2013"].n_obs_held_out == np.sum(dummy_data.date[:, 0] == 2013)   # all scored
    after_gap = gap[-1] + 1 - np.where(dummy_data.date[:, 0] == 2012)[0][0]
    assert np.all(results["2012"].obs_held_out[after_gap:after_gap + 15] == -999.0)
    assert (dummy_data.Tair[gap] == -999.0).all()       # the real gap is still there


def test_a_partial_first_or_last_year_trains_but_is_not_held_out_or_a_block(tmp_path, capsys):
    # A record from 19 July 2010 to 3 March 2013 (rows 0-364 are the warm-up copy).
    dates = pd.date_range("2010-07-19", "2013-03-03")
    data = CommonData()
    data.folder = str(tmp_path)
    data.n_tot = 365 + len(dates)
    data.date = np.full((data.n_tot, 3), -999, dtype=np.int32)
    data.date[365:, 0], data.date[365:, 1], data.date[365:, 2] = dates.year, dates.month, dates.day
    data.Twat_obs = np.ones(data.n_tot)
    config = CVConfig(unit="year", water_year_start_month=1, min_train_years=0, skip_first_year=True)
    folds = build_folds(data, config)
    assert [label for label, _ in folds] == ["2011", "2012"]
    assert "year(s) 2013 are only partly covered by the record" in capsys.readouterr().out
    assert count_blocks(data, config) == 2           # 2011 and 2012; not the partial 2010 and 2013
    # Water years from October: 2011 (Oct 2010 - Sep 2011) and 2012 are whole; 2010 and 2013 are not.
    water = CVConfig(unit="year", water_year_start_month=10, min_train_years=0, skip_first_year=True)
    assert [label for label, _ in build_folds(data, water)] == ["2011", "2012"]
    assert count_blocks(data, water) == 2


def test_fold_ensemble_members_are_never_below_the_ice_floor():
    from pyair2stream.cross_validation import FoldResult, _fold_ensemble
    dates = pd.date_range("2003-01-01", periods=60)
    r = FoldResult(fold_id=0, label="2003", held_out_start=dates[0], held_out_end=dates[-1], n_obs_held_out=60,
                   par_best=np.zeros(8), nse=0.0, kge=0.0, rmse=0.0, obs_held_out=np.full(60, 0.5),
                   sim_held_out=np.full(60, 0.5), dates_held_out=dates, sigma=1.0, rho=0.8, ice_floor=0.0)
    _, ens = _fold_ensemble(r, "ar1", 500, np.random.default_rng(0))
    assert ens.min() == 0.0 and (ens == 0.0).mean() > 0.2      # about 31% of values would be below 0
    _, free = _fold_ensemble(FoldResult(**{**r.__dict__, "ice_floor": float("-inf")}), "ar1", 500,
                             np.random.default_rng(0))
    assert free.min() < 0.0
