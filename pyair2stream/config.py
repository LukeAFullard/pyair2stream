"""
Configuration and central data structures for pyair2stream.

This module defines the primary data transfer object (`CommonData`) that
carries model configuration, physical boundaries, forcing arrays, and state
variables throughout the calibration and simulation processes.
"""

import math
from dataclasses import dataclass
from typing import Optional
import numpy as np
import numpy.typing as npt

# Constants from Fortran module
N_PAR: int = 8
PI: np.float64 = np.float64(math.pi) # ACOS(0.d0)*2.d0 is math.pi
TTT: np.float64 = np.float64(1.0 / 365.0)
MISSING_DATA_SENTINEL: np.float64 = np.float64(-999.0)

# 0-based indices of the parameters (a1..a8 -> 0..7) each model version uses.
# Every other parameter is fixed at zero for that version.
ACTIVE_PARAMS = {
    3: (0, 1, 2),
    4: (0, 1, 2, 3),
    5: (0, 1, 2, 5, 6),
    7: (0, 1, 2, 4, 5, 6, 7),
    8: (0, 1, 2, 3, 4, 5, 6, 7),
}
VALID_VERSIONS = tuple(ACTIVE_PARAMS)
# 0-based index of a7, the time of year at which the seasonal term peaks, as a fraction of the year.
PHASE_PARAM = 6


def unwrap_phase(values) -> np.ndarray:
    """
    Fractions of the year (values of a7) moved by whole years so that they lie on one side of
    New Year: 0.99 and 0.01 are a week apart, not a year, and become 0.99 and 1.01. The model
    is the same for a7 and a7 + 1, so means, standard deviations and intervals must be taken of
    these values. Each value is moved to within half a year of the circular mean of them all;
    values less than half a year apart are returned unchanged.
    """
    x = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(x)
    if not ok.any():
        return x.copy()
    angle = 2.0 * np.pi * x[ok]
    centre = np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()) / (2.0 * np.pi)
    centre += np.round(x[ok].mean() - centre)       # the turn the values themselves are on
    return x - np.round(x - centre)


def zero_flow_ok(version: int, min_theta_floor=None) -> bool:
    """Whether a day of zero discharge can be simulated. Versions 3 and 5 do not use
    discharge. Version 7 fixes a4 = 0, so it never divides by theta^a4: at theta = 0 its
    discharge terms drop out. Versions 4 and 8 divide by theta^a4 and need
    min_theta_floor (or gap-tolerant mode, which leaves such days out)."""
    return version in (3, 5, 7) or min_theta_floor is not None


def theta_floor_of(version: int, min_theta_floor=None):
    """The lowest theta the model runs at, for `io.theta_of_days`: min_theta_floor when set,
    0 for version 7 (which runs zero-flow days at theta = 0), else None (zero-flow days are
    not simulated)."""
    if min_theta_floor is not None:
        return min_theta_floor
    return 0.0 if version == 7 else None
VALID_RUN_MODES = ('DE', 'PSO', 'LATHYP', 'FORWARD', 'DE-MCMC')
VALID_INTEGRATORS = ('CRN', 'EXP', 'RK4', 'RK2', 'EUL')
VALID_OBJECTIVES = ('NSE', 'KGE', 'RMS')
# Residual-error model for DE-MCMC and prediction intervals. AR(1) is the default:
# real model errors persist from day to day, and with independent (iid) errors the
# intervals for multi-day quantities (e.g. 7-day means) are far too narrow
# (validation/REPORT.md, V5).
DEFAULT_NOISE_MODEL = 'ar1'
# How DE-MCMC scores a parameter set when the noise model is ar1 (docs/METHODS.md §12).
# 'least_squares' (default): the least-squares (iid) likelihood with the effective number of
# independent observations n(1 - rho)/(1 + rho), so the chain is centred on the least-squares
# fit. 'exact': the exact AR(1) likelihood, which on real rivers can move the parameters away
# from the best fit, towards slightly worse and cooler predictions (validation/REPORT.md, V5).
VALID_LIKELIHOODS = ('least_squares', 'exact')
DEFAULT_LIKELIHOOD = 'least_squares'
# The time scale at which the AR(1) correlation rho of the errors is estimated (docs/METHODS.md §12).
# 'weekly' (default): rho reproduces the measured correlation between consecutive 7-day mean errors,
# the persistence that matters for 7-day means, runs of warm days and seasonal peaks. 'daily': rho is
# the lag-1 correlation of consecutive days. For errors that really are AR(1) both give the same rho;
# real model errors also have a slow part (weeks) that the daily estimate misses (validation V4, V9).
VALID_RHO_TIMESCALES = ('weekly', 'daily')
DEFAULT_RHO_TIMESCALE = 'weekly'


@dataclass
class CommonData:
    """
    Data class representing the `commondata` module in AIR2STREAM_MODULES.f90.
    """
    # Scalars - Integers
    n_Q: int = 0
    n_tot: int = 0
    n_dat: int = 0
    version: int = 0
    qty: int = 0
    n_run: int = 0
    n_particles: int = 0
    de_tol: float = 1e-3

    # Gap-tolerant mode fields
    gap_tolerant: bool = False
    Qmedia_user: Optional[float] = None
    calib_theta_min: Optional[float] = None
    calib_theta_max: Optional[float] = None
    calib_last_year: Optional[int] = None      # of the calibration's last measured water temperature
    warmup_drop_days: int = 15
    # A file shorter than a year, outside gap-tolerant mode: the warm-up holds its first
    # day's conditions and its first warmup_drop_days are not scored (io.read_Tseries).
    warmup_from_first_day: bool = False
    min_segment_days: int = 30
    segments: Optional[list] = None
    sensitivity_analysis: bool = False
    sensitivity_perturbations: Optional[list] = None
    # 'value' (default): perturb by delta_pct% of the parameter's own calibrated
    # value. 'range': perturb by delta_pct% of (parmax - parmin) instead, which is
    # comparable across parameters and immune to the near-zero-value problem.
    sensitivity_perturbation_mode: str = 'value'
    mcmc_walkers: int = 32
    mcmc_steps: int = 20000

    # Set True by read_Tseries only once a validation period has been fully and
    # successfully loaded (file present, >= 1 year, valid gap-tolerant segments if
    # applicable). main.forward() must gate the validation block on this flag, not
    # on data.n_tot -- a too-short validation period returns before data.n_tot is
    # overwritten, so it stays at the calibration value.
    validation_available: bool = False

    # Forward options
    forward_options: Optional[dict] = None

    # Uncertainty-quantification options parsed from `uncertainty_options:` in the
    # config (noise_model, ar1_rho, prediction_interval, save_ensemble,
    # strict_convergence, burnin_fraction). Declared explicitly (rather than set
    # only by assignment in io.py) so it is visible to type checkers and callers
    # don't need `getattr(data, 'uncertainty_options', {})`.
    uncertainty_options: Optional[dict] = None

    # Top-level calibration seed. None runs unseeded.
    random_seed: Optional[int] = None
    # How a FORWARD run with prediction intervals chose its parameter sets, for the summary:
    # {"seed": int or None, "source": "forward_options.random_seed" / "random_seed" / None,
    #  "reused_from": path or None}. None when no parameter sets were drawn.
    forward_draw: Optional[dict] = None
    # The output folder's files when the run started ({relative path: (mtime_ns, size)}), so
    # the summary describes only the files this run wrote (results.files_of_this_run).
    folder_before: Optional[dict] = None

    # Cross Validation
    cross_validation: Optional['CVConfig'] = None  # Expected to be Optional[CVConfig]

    # Scalars - Floats (np.float64 to enforce 64-bit precision)
    Qmedia: np.float64 = np.float64(0.0)
    theta_j: np.float64 = np.float64(0.0)
    theta_j1: np.float64 = np.float64(0.0)
    DD_j: np.float64 = np.float64(0.0)
    DD_j1: np.float64 = np.float64(0.0)
    Tice_cover: np.float64 = np.float64(0.0)
    prc: np.float64 = np.float64(0.0)
    mean_obs: np.float64 = np.float64(0.0)
    TSS_obs: np.float64 = np.float64(0.0)
    std_obs: np.float64 = np.float64(0.0)
    mineff_index: np.float64 = np.float64(0.0)
    finalfit: np.float64 = np.float64(0.0)
    c1: np.float64 = np.float64(0.0)
    c2: np.float64 = np.float64(0.0)
    # Numerical-stability guard settings
    max_plausible_twat: np.float64 = np.float64(60.0)
    stability_error_fraction: np.float64 = np.float64(0.10)
    # Stop an explicit-integrator run if a difference can grow more than this many times over
    # a stretch of days (model.largest_growth); the default is model.STABILITY_MAX_GROWTH.
    stability_max_growth: np.float64 = np.float64(100.0)

    # Opt-in escape hatch for a legitimate zero-flow (or negative, e.g. sensor fault)
    # discharge day in a version that evaluates theta = Q/Qmedia (4, 7, 8). None
    # (the default) means `check_nonpositive_discharge` raises instead -- see
    # USER_GUIDE.md §9.2. When set (a small positive float,
    # e.g. 1e-6), `theta` is clamped to at least this value before `theta ** a4` is
    # evaluated in every integrator, so the same non-gap-tolerant run can proceed
    # instead of hitting a `ZeroDivisionError` (a4 > 0) or a silent `inf` (a4 < 0).
    min_theta_floor: Optional[float] = None

    # Declared calendar for the forcing series: 'standard' (real Gregorian dates) or
    # 'noleap' (real dates without 29 February: 365 days every year). '360_day' is
    # refused: convert such files to the standard calendar first (USER_GUIDE.md §5).
    calendar: str = 'standard'
    # With calendar 'noleap': remove rows dated 29 February (with a warning) instead of refusing the file.
    drop_29_february: bool = False
    wmin: np.float64 = np.float64(0.0)
    wmax: np.float64 = np.float64(0.0)

    # Input data file paths, stashed by `read_calibration` for `read_Tseries` to
    # consume. Declared explicitly rather than set only by assignment.
    _input_data_path_cal: Optional[str] = None
    _input_data_path_val: Optional[str] = None

    # Raw (pre-warm-up-padding) row count of the most recently loaded series, used by
    # `compute_qmedia` to report the fraction of missing discharge. Declared
    # explicitly rather than set only by assignment.
    _n_tot_raw: Optional[int] = None

    # Set True once `detect_segments` has printed its one-time fragmentation
    # diagnostics for the current data load, so repeated calls inside the
    # optimizer hot loop don't spam the same warning. Declared explicitly rather
    # than tested via `hasattr`.
    _segment_warned: bool = False

    # Strings
    folder: str = ""
    name: str = ""
    air_station: str = ""
    water_station: str = ""
    station: str = ""
    model: str = ""
    runmode: str = ""
    series: str = ""
    unit: str = ""
    time_res: str = ""
    fun_obj: str = ""
    mod_num: str = ""

    # Allocatable arrays - Integer
    I_pos: Optional[npt.NDArray[np.int32]] = None
    I_inf: Optional[npt.NDArray[np.int32]] = None
    date: Optional[npt.NDArray[np.int32]] = None

    # Tracking metrics across evaluations
    current_nse: np.float64 = np.float64(-999.0)
    current_r2: np.float64 = np.float64(-999.0)
    current_mae: np.float64 = np.float64(-999.0)

    # Allocatable arrays - Float (np.float64)
    tt: Optional[npt.NDArray[np.float64]] = None
    Tair: Optional[npt.NDArray[np.float64]] = None
    Twat_obs_agg: Optional[npt.NDArray[np.float64]] = None
    Twat_obs: Optional[npt.NDArray[np.float64]] = None
    Q: Optional[npt.NDArray[np.float64]] = None
    Twat_mod: Optional[npt.NDArray[np.float64]] = None
    Twat_mod_agg: Optional[npt.NDArray[np.float64]] = None
    parmin: Optional[npt.NDArray[np.float64]] = None
    parmax: Optional[npt.NDArray[np.float64]] = None
    par: Optional[npt.NDArray[np.float64]] = None
    par_best: Optional[npt.NDArray[np.float64]] = None

    # Allocatable arrays - Logical (Bool)
    flag_par: Optional[npt.NDArray[np.bool_]] = None
    eval_mask: Optional[npt.NDArray[np.bool_]] = None
    doy_climatology: Optional[npt.NDArray[np.float64]] = None
