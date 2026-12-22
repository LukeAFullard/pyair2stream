# How pyair2stream works

This document describes every step `pyair2stream` takes to turn your data into
results. It is written for someone who has to understand, check, or explain a
result (for example in a report or a hearing), not only for modelling
specialists. Where a step differs from the original Fortran `air2stream`, this is
stated. Section numbers are cited by the program's own error messages.

For how to *run* the software, see the [User Guide](../USER_GUIDE.md). For a
plain-language explanation of the uncertainty statistics and tests (§11–§13),
with figures, see [UNCERTAINTY.md](UNCERTAINTY.md).

**Contents**

1. [What the model is](#1-what-the-model-is)
2. [Input data](#2-input-data)
3. [The warm-up year](#3-the-warm-up-year)
4. [Discharge scaling (Qmedia)](#4-discharge-scaling-qmedia)
5. [The equation and model versions](#5-the-equation-and-model-versions)
6. [Solving the equation](#6-solving-the-equation)
7. [Measuring the fit](#7-measuring-the-fit)
8. [Calibration](#8-calibration)
9. [Validation](#9-validation)
10. [Gap-tolerant mode](#10-gap-tolerant-mode)
11. [Cross-validation](#11-cross-validation)
12. [Parameter and prediction uncertainty (DE-MCMC)](#12-parameter-and-prediction-uncertainty-de-mcmc)
13. [Forward runs and scenario comparisons](#13-forward-runs-and-scenario-comparisons)
14. [Sensitivity analysis](#14-sensitivity-analysis)
15. [Automatic checks](#15-automatic-checks)
16. [Limitations and good practice](#16-limitations-and-good-practice)
17. [Differences from the Fortran original](#17-differences-from-the-fortran-original)
18. [References](#18-references)

---

## 1. What the model is

`air2stream` (Toffolon and Piccolroaz, 2015) predicts the **daily mean water
temperature** of a river from **daily mean air temperature** and, optionally,
**daily mean discharge** (flow). It is a *hybrid* model: a single equation shaped
by the physics of a river's heat budget, whose 3 to 8 coefficients (parameters
`a1`–`a8`) are not measured but *fitted* to observed water temperature at your
site.

A run has two stages, and optionally a third:

1. **Calibrate**: search for the parameter values that make simulated water
   temperature match your observations best (§8).
2. **Simulate**: run the model with those parameters, on the calibration period
   and, if supplied, on a separate validation period (§9), or on new inputs such
   as a scenario (§13).
3. **Quantify uncertainty** (optional): find every parameter set consistent
   with the data and the typical size and persistence of the model's errors
   (§12), and use them to give ranges, probabilities that a limit was exceeded,
   and differences between scenarios (§13). Cross-validation checks whether such
   ranges hold in years the model was not calibrated on (§11).

**The uncertainty methods at a glance.** They answer different questions and
are meant to be used together:

| Method | Question it answers | Period | How to run it | Where the result is | § |
|---|---|---|---|---|---|
| DE-MCMC parameter intervals | How precisely do the calibration data fix each parameter? | calibration | `run_mode: DE-MCMC` | `parameter_significance_*.csv`; the samples in `MCMC_chain_*.csv` | §12 |
| DE-MCMC prediction band | What range of daily water temperature do the parameter uncertainty and the model's own error give, and how often did it contain the measurements? | calibration only | `run_mode: DE-MCMC` | `MCMC_envelopes_*.csv`; coverage in `MCMC_chain_*_meta.json` | §12 |
| FORWARD prediction intervals | The same range for any other period or scenario, from the chain; probabilities that a limit was exceeded; differences between scenarios | any period | `run_mode: FORWARD` with `forward_options.enable_prediction_intervals` | `Forward_Prediction_Envelopes_*.csv`, `Forward_Prediction_Ensemble_*.npz` and `_meta.json`; `pyair2stream.scenario` | §13 |
| Cross-validation scores | How well does a calibration predict years it was not fitted to? | each held-out year | `cross_validation.enabled: true` with DE, PSO or LATHYP | `cv_results.csv`, `cv_error_by_fold.*`, `cv_parameters_by_fold.*`, `cv_bias_by_month.*` | §11 |
| Cross-validated interval coverage | Did intervals of each level hold in the held-out years? | held-out years | as above | `cv_interval_coverage.csv`; `cv_interval_coverage.*` (figure, from `cv_conformal_margins.csv`) | §11 |
| Cross-validated check of yearly statistics | Did the ranges of yearly peaks and counts hold, and is the model biased in them? | held-out years | as above | `cv_yearly_statistics*.csv` | §11 |
| Cross-validated correction | Corrects the yearly statistics of FORWARD simulations for that bias | the years predicted | `scenario.correct_statistic` | your own script | §13 |
| Jackknife parameter intervals | A second, independent estimate of the parameters' uncertainty, from how they change between folds | calibration years | as for cross-validation | `jackknife_*` rows of `cv_results.csv` | §11 |

They are related through the error model. A single error size σ and
persistence ρ, estimated from the residuals of the best fit (§12, "Error
persistence"), set the random error added to every simulated series: in the
DE-MCMC band, in FORWARD intervals, and in the cross-validation checks (there
each fold's own σ and ρ, from its training years). The likelihood (§12, item 2)
uses ρ to set how much information the calibration data carry, and so the width
of the DE-MCMC parameter intervals. The cross-validation checks use one
parameter set per fold, so they test the error model on years not used for
fitting; a FORWARD run adds the parameter uncertainty from the chain, so its
ranges are slightly wider. The DE-MCMC and jackknife parameter intervals are
computed in unrelated ways; where they disagree, the parameters are poorly
determined by the data.

## 2. Input data

Each input file is a CSV with one row per calendar day and the columns `Date`,
`T_air` (°C), `T_water` (°C) and `Discharge`.

**One set of checks, for every file.** The same function
(`pyair2stream.data_checks.check_table`) checks every file a run reads: the
calibration file, the input of a FORWARD run, and the validation file. The
pre-analysis report `analyze_timeseries` uses it too, with the same settings, so
it cannot pass a table that a run would reject. A run stops at the first error.
The message names the file, the column and the first line concerned (line 1 is
the header). Warnings are printed and the run continues.

**When.** The calibration (or FORWARD) file is checked when it is loaded, before
anything else. The validation file is checked right after it, before any
calibration, because validation only happens once the calibration (which can
take hours) has finished. A cross-validation run does not use a validation file,
and says so.

The checks:

- **Every calendar day must have a row, once, in date order.** A date with no
  row, a repeated date, dates out of order, and a blank or unreadable date are
  errors. A missing *value* is fine: leave the cell blank or write `-999`; both
  mean "missing". Text that is not a number (such as `n.a.`) is an error.
- **`T_water` may have gaps.** Days without an observation are simulated but not
  scored. Calibration and validation files need the column and at least one
  measurement; a FORWARD file does not.
- **`T_air` and `Discharge` must be complete** in the default mode. If they have
  gaps, use gap-tolerant mode (§10). Versions 3 and 5 do not use discharge, so the
  column may be absent or incomplete for them.
- **Discharge must be positive** for versions 4 and 8, because the equation
  divides by a power of discharge. Zero is an error unless you set
  `min_theta_floor` (§5; a warning gives the number of days) or, in a
  calibration or validation, use gap-tolerant mode (the days then become gaps,
  with a warning; in a FORWARD run they are an error, §10). Version 7 fixes
  a4 = 0, so it does not divide by θ: a zero-flow day is simulated at θ = 0,
  where its discharge terms drop out (a note says how many). Negative discharge
  is an error for every version that uses discharge (4, 7 and 8).
- **Any start date.** The time of year is taken from each row's date, so a
  file may start on any day (the Fortran assumed 1 January; §17).
- **Calibration: at least 365 days**, so that the parameters of the yearly
  cycle (a5–a8 and the seasonal behaviour of the others) can be fitted: from part
  of a year they would mean nothing for the other seasons. A shorter calibration
  file is an error.
- **Validation and FORWARD files: at least 30 days.** A file shorter than a year
  is used with a warning that a year or more is recommended (a short period says
  little about the other seasons) and the warm-up described in §3. A validation
  file shorter than 30 days is skipped with a warning; a FORWARD file is an error.
- **Validation days should not be calibration days.** A warning gives the number
  of days with a measured water temperature in both files: on those days the
  validation score does not test the model on data it was not fitted to.
- Dates must be real (Gregorian) dates. With `calendar: "noleap"` (365-day
  climate-model years) the dates are real dates without 29 February, checked
  like standard dates. A row dated 29 February is an error, unless
  `drop_29_february: true`: the rows are then removed, with a warning that
  counts them and the water-temperature measurements they held. A 360-day calendar is refused: its 30 February cannot be
  held by the dates used in the outputs, plots and cross-validation, and
  relabelling its rows would shift the months against the seasons by about 5
  days a year. Such files are converted to the standard calendar first
  (USER_GUIDE §5).
- **Implausible values are reported**, not changed: a warning lists `T_air`
  outside −60 to 60 °C and `T_water` outside −2 to 50 °C. Such values usually
  mean a missing-value code other than blank or `-999` (for example `-99`), which
  would otherwise be used as a real temperature.

## 3. The warm-up year

The simulated temperature on any day depends on the day before, so the simulation
needs a starting value. To make that starting value irrelevant, the first 365
rows of the record, whatever day it starts on, are copied with their time of
year and run **once before** the real record (a "warm-up" or "spin-up" year).
The copy ends the day before the record starts, so the simulation enters the
record in the right season. The simulation starts from the observed water
temperature on the first day (or 4 °C if that day has no observation), runs
through the copied year, and then continues into the real record.

The warm-up year is never scored and never written to output files. (Gap-tolerant
mode handles start values differently; see §10.)

**Files shorter than a year** (validation and FORWARD only, §2) have no year to
copy. Their warm-up holds the conditions of the first day (air temperature,
discharge and time of year) for 365 days, so the simulation enters the record at
the water temperature that matches them. Water temperature on the first day
lags the air, so this start is approximate; its error fades as exp(−B·t), as
after a gap in gap-tolerant mode (§10). The first `warmup_drop_days` (default
15) are therefore not scored and are marked `warm_up = 1` in the output file,
and a warning says if the calibrated model needs longer than that (3/B days) to
forget its start. In a test on a 60-day summer piece of a 4-year synthetic
record, the short-file simulation differed from the full one by less than
0.05 °C after the first 15 days. Values on the marked days are left in the
outputs; for statistics of a short scenario, leave them out, or start the file
at least `warmup_drop_days` before the period of interest. Files of a year or
more are unchanged.

## 4. Discharge scaling (Qmedia)

The model never sees discharge directly. It only uses the ratio

    θ = Discharge / Qmedia

where `Qmedia` is the mean of the discharge values in the **calibration** record,
unless you set `Qmedia:` yourself. Missing days are left out. Zero-flow days are
included when the model simulates them (version 7, or `min_theta_floor` set,
§5), as in the original Fortran, so `Qmedia` is the river's mean
discharge; otherwise they are not simulated and are left out of the mean too. The fitted
parameters are only meaningful together with the `Qmedia` they were fitted with,
so:

- the validation period is simulated with the calibration `Qmedia`;
- every calibration writes it to `calibration_metadata.json`;
- it must be positive (θ is divided by it): zero or a negative value is refused
  for the versions that use discharge;
- a FORWARD run must be given it explicitly (`Qmedia:` or
  `paths.calibration_metadata`). Recomputing it from new discharge data would
  rescale θ and cancel part or all of the discharge change being studied.

## 5. The equation and model versions

The full (8-parameter) model is

    dTw/dt = [ a1 + a2·Ta − a3·Tw + θ·( a5 + a6·cos(2π(t − a7)) − a8·Tw ) ] / θ^a4

with `Tw` water temperature, `Ta` air temperature, `t` the time of year as a
fraction (day-of-year ÷ days in that year) and θ the scaled discharge (§4). In
words: water temperature is pulled towards a balance with air temperature (`a1`,
`a2`, `a3`). Further terms are weighted by discharge θ: a constant (`a5`), an
annual cycle with amplitude `a6` and timing `a7` (for effects air temperature does
not capture, such as groundwater or snowmelt), and extra relaxation (`a8`). The
whole rate is divided by θ^a4, which represents how discharge changes the
river's thermal inertia.

The simpler versions fix some parameters at zero:

| Version | Parameters used | Uses discharge | Seasonal term | Equation |
|:-:|---|:-:|:-:|---|
| 3 | a1, a2, a3 | no | no | `a1 + a2·Ta − a3·Tw` |
| 4 | a1–a4 | yes | no | `(a1 + a2·Ta − a3·Tw) / θ^a4` |
| 5 | a1, a2, a3, a6, a7 | no | yes | `a1 + a2·Ta − a3·Tw + a6·cos(2π(t − a7))` |
| 7 | all except a4 | yes | yes | full equation with θ^a4 = 1 |
| 8 | a1–a8 | yes | yes | full equation |

Parameters a version does not use are forced to zero everywhere, including
values typed into `parameters_forward`.

If `min_theta_floor` is set, θ is raised to at least that value wherever it
appears (in θ^a4 and in the discharge-weighted terms), so a zero-flow day does
not make the equation undefined. Version 7 (a4 = 0) needs no floor: without one
it runs a zero-flow day at θ = 0 (with one, at the floor).

## 6. Solving the equation

The equation is stepped forward one day at a time (time step = 1 day) with the
daily inputs. Five methods (`integrator`) are available:

| Integrator | Method | Stability |
|---|---|---|
| `CRN` (default) | Crank–Nicolson (semi-implicit, 2nd order) | stable for any B ≥ 0 |
| `EXP` | exponential / integrating factor, with A and B (dTw/dt = A − B·Tw) averaged over the two days of the step | stable for any B ≥ 0 |
| `RK4` | Runge–Kutta 4th order | only while B < 2.785 |
| `RK2` | Heun (Runge–Kutta 2nd order) | only while B < 2.0 |
| `EUL` | explicit Euler, Fortran variant (inputs of the next day) | only while B < 2.0 |

`B` is how fast water temperature relaxes (per day); for version 8,
`B = (a3 + a8·θ) / θ^a4`. A negative B is physically impossible (water
temperature would move away from equilibrium); see §7 for how it can arise and
the warning about it. Because B depends on discharge, the explicit methods
(RK4, RK2, EUL) can become unstable on flows different from calibration and then
give wrong numbers without any error. Before a simulation with one of them, the
package checks the B series (CRN and EXP need no check): the share of days with B above the method's limit, and how much a
difference in the simulated temperature can grow over a stretch of days. Both
include zero-flow days that are simulated (version 7, or at `min_theta_floor`,
where versions 4 and 8 divide by the floor raised to a4 and B can be very large). The
equation is linear in water temperature, so one step multiplies a difference by
a factor that follows from B on the days the step uses (`step_amplification`),
and the growth over a stretch is the product of these factors (`largest_growth`;
§15). `CRN` is therefore the default and is the
method recommended by the original authors. `RK4`, `RK2` and `EUL` reproduce the
Fortran exactly and are mainly useful for that purpose.

After every step, water temperature is not allowed below `Tice_cover` (default
0 °C), as in the Fortran.

With a one-day step, no scheme follows the equation exactly when water
temperature responds within a day (large B). Compared with a fine-step
solution of the same equation, CRN differs by 0.04–0.10 °C RMS on the Swiss
rivers, and EUL by 0.7–0.9 °C RMS (up to 4.5 °C on single days) even where
stable (validation V6). This is
not an error in the predictions, because the parameters are calibrated with
the scheme and absorb its behaviour. It does mean that **parameters belong to
the scheme they were calibrated with**. The parameters published by Piccolroaz
et al. (2016) are CRN parameters; those of Toffolon and Piccolroaz (2015) are
RK4 parameters (validation V2 and V13). Calibrating with EXP instead of CRN
changed validation RMSE by less than 0.03 °C.

## 7. Measuring the fit

**Scored days.** A day is scored if it has an observed water temperature and is
not in the warm-up year (and not in the unscored start of a file shorter than a
year, §3, or, in gap-tolerant mode, of a segment, §10).

**Time resolution.** With `time_resolution: "1d"`, each scored day is compared
directly. With `"Nw"` (N weeks) the record is cut into consecutive blocks of N×7
days starting on the first day; with `"1m"` into calendar months. A block is used
only if the fraction of its days with a scored observation is at least `prc`
(above 0 and at most 1; default 1.0, i.e. every day). The fraction is of the
block's full length: a month's calendar days (February 28 in a `noleap`
record), N×7 days for weeks. So a month or block that the record covers only in
part, at either end, is scored only if enough of the whole month or block is
measured. The block's observed value is
the mean of those observations, and the simulated value is the mean of the
simulation **on the same days**.

Weekly or monthly means cannot see what happens from one day to the next. A
parameter set whose daily simulation zigzags (in air2stream, a negative
relaxation rate a3 makes the simulation swing between the 0 °C floor and high
values) can then score as well as the true one. With the authors' bounds,
which allow a negative a2 and a3, 8 of 30 weekly-scored calibrations of version
5 on synthetic data ended on such a set: daily errors of about 11 °C, weekly
means that fit (validation V4, case J). Physically, water warms with the air
and relaxes towards equilibrium, so a2 and a3 should be at least 0; with those
bounds no calibration ended there (case K). After every calibration and
forward run pyair2stream warns if the relaxation rate B (§6) is negative on
any day, or if successive daily changes of the simulation are correlated below
−0.5 (sensible fits give about +0.5).

**Objective function** (`objective_function`), computed over the n scored values:

- **NSE** (Nash–Sutcliffe efficiency) = 1 − Σ(sim − obs)² / Σ(obs − mean obs)².
  1 is perfect; 0 means no better than always predicting the observed mean.
- **KGE** (Kling–Gupta efficiency) = 1 − √[(r − 1)² + (α − 1)² + (β − 1)²], with
  r the correlation, α the ratio of standard deviations (sim/obs) and β the ratio
  of means (sim/obs). 1 is perfect.
- **RMS** = root-mean-square error in °C (smaller is better; internally the
  negative is maximised).

**Other reported measures** (in `goodness_of_fit_*.csv` and plot titles), on
the same scored values (daily values, or weekly or monthly means): N,
NSE, R² (squared correlation between simulated and observed), RMSE, MAE, and
AIC = n·ln(SSE/n) + 2(k+1) and BIC = n·ln(SSE/n) + (k+1)·ln(n), where SSE is the
sum of squared errors and k the number of fitted parameters (the +1 is the error
variance). AIC and BIC assume independent errors (§16).

**Mean error by month and season** (`bias_by_month_*.csv` and `.png`, for the
calibration and validation periods; `cv_bias_by_month.*` for the held-out years
of a cross-validation). A model can score well over the year and still be too
warm in summer and too cool in spring. For each calendar month, each season
(December counted with January and February of the same year) and the whole
year, the daily errors (simulated − measured) are first averaged within each
year. The unscored warm-up days (`warm_up` = 1, §3 and §10) are left out, as
from the scores. A month, season or year counts in a year if the record covers all of
its days (a record that starts or ends part-way through it does not) and at
least 10 of a month's days have both values (a season 30, a year 120). The bias is the mean of these yearly values, with the
95% interval mean ± t₀.₉₇₅,ₙ₋₁ · sd/√n over the n years (none with fewer than
two). Days are not used as independent values because errors persist from day
to day and can last a whole season, so an interval from daily values would be
far too narrow. An interval that excludes zero means the model is consistently
biased in that month or season.

## 8. Calibration

Parameters are searched only within `parameter_bounds` (8 minimum and 8 maximum
values). The search maximises the objective function (§7).

- **`DE` (recommended)** — Differential Evolution (SciPy defaults: `best1bin`
  strategy, mutation 0.5–1.0, crossover 0.7, Latin-hypercube start) with a
  population of `n_particles` × 8 candidates for up to `n_run` generations,
  stopping earlier once the population has converged: when the spread of its
  scores is below `tol` (default 0.001) times their mean. SciPy's own default,
  0.01, is too loose for these objectives. An NSE spread of 0.01 is ten times the
  difference between good and poor fits, and it stopped some calibrations a
  third of the way through, on a worse fit. The best candidate is then
  refined by a local L-BFGS-B search within the same bounds; the refined result
  is kept only if it is better. A parameter set whose simulation runs away (or
  gives no score) gets a large finite penalty, so the local search's
  finite-difference slopes stay defined; if the search still stops early, the
  run says so.
- **`PSO`** — Particle Swarm Optimisation as in the Fortran: `n_particles`
  particles, `n_run` iterations, inertia decreasing linearly from `wmax` to
  `wmin`, attraction weights `c1`, `c2`. A particle that reaches a bound stops
  there and is not scored in that iteration (as in the Fortran). The search stops early once 90% of particles have converged on the best
  position.
- **`LATHYP`** — `n_run` Latin-hypercube samples of the bounds; the best is kept.
  This explores the parameter space rather than optimising it.

Every parameter set tried is written to `0_*.csv` with its objective, NSE, R² and
MAE. After the search, the model is re-run with the best parameters and the
objective is recomputed; if it does not match, the run stops with an error.

**Reproducibility.** With `random_seed:` set, DE, PSO, LATHYP and DE-MCMC give
identical results on every run. Without it, results can differ between runs. A
FORWARD run's only random choice is the draw of parameter sets for its
prediction intervals: it uses `forward_options.random_seed`, else `random_seed`
(if both are set and differ, `forward_options.random_seed`, with a note).
`summary.md` states which seed decided the run, or that none did.

## 9. Validation

If `paths.validation_data` is given, the calibrated parameters are run on that
record, with its own warm-up year (§3) and the calibration `Qmedia` (§4), and
scored exactly as in §7. Validation needs at least 30 days; otherwise it is
skipped with a message. A file shorter than a year starts from its first day's
conditions and its first `warmup_drop_days` are not scored (§3). Validation shows how well the model predicts data it was
not fitted to, which is the better guide to its reliability.

## 10. Gap-tolerant mode

With `gap_tolerant: true`, `T_air` and `Discharge` may have gaps:

1. The record is split into **segments**: runs of consecutive days with valid
   `T_air` (and, for versions 4/7/8, discharge, which for versions 4 and 8 must
   be positive unless `min_theta_floor` is set). Segments shorter than `min_segment_days`
   (default 30) are dropped. Zero-flow days left out this way are reported (a
   warning with their number and the first one; in the calibration's output
   file also `Q_gap` and `gaps_summary.txt`); in a FORWARD run they are an
   error, because the scenario's results would silently leave them out.
2. Each segment is simulated **separately**. In a calibration or validation it
   starts from the observed water temperature on its first day if there is one,
   otherwise from the average observed water temperature for that calendar date
   in the calibration record (1 March is averaged with 1 March of every year,
   leap years included; 29 February has its own average, and dates without
   observations are interpolated).
   A FORWARD run starts it from the temperature at which the equation is at rest
   under the first day's conditions, A/B in dTw/dt = A − B·Tw (§6), not below
   `Tice_cover` (if B is not positive there is no such temperature, and the
   day's air temperature is used): a scenario's start then follows its own forcing, needs no
   water-temperature measurements, and is the same for paired runs. Measured
   water temperature in a FORWARD file is used only to report the fit. As for
   a short file (§3), the start is approximate (water temperature lags the air,
   and the first day may be unusual), and its error fades within the unscored
   days below. In the output files, `warm_up` = 1 marks those days.
3. The first `warmup_drop_days` (default 15) of every segment are simulated but
   **not scored**, so the approximate start value can be forgotten. A
   difference in the start value decays as exp(−∫B dt), so after three
   relaxation times (3/B days, using the median B over the segments) about 95%
   of it has gone. The program warns if the warm-up is shorter than that. If,
   in a calibration, it is longer, and a warm-up of 3/B days (with segments of at least twice
   that) would score at least 30 more observations and 5% more, it prints
   those settings and the number they would score.
4. There is no separate 365-day warm-up (§3).
5. Water-temperature observations inside a gap are not used.

`gaps_summary.txt` lists the segments and how many observations were scored.
Scattered gaps can exclude much more data than their share: on the Dischmabach
record, removing 5% of days at random left 781 of 2,197 observations scorable
with the default settings.

Example 05's `gap_study.py` tests the mode on the Mentue (version 8, about 130
DE calibrations of 2002–2009, with air temperature removed). It compares each
calibration's predictions for 2010–2012 with those of the calibration on the
complete record (RMS difference). The optimizer's own scatter is 0.004 °C.

- **Restart memory.** Restarted on every day of the record, the model was within
  0.02 °C of a run without the restart after 3 days (restart from the measured
  water temperature) or 4 days (from the day-of-year average). Here 3/B is
  3.1 days. From published parameters, 3/B rounded up is 2–3 days on the three
  Swiss rivers and 2–11 days on 23 rivers in British Columbia; it is largest
  for snowmelt rivers.
- **Long gaps** (30, 91, 182 and 365 days, at four places each). Mean change:
  gap-tolerant mode 0.01–0.05 °C; filled with a straight line 0.02–1.14 °C;
  filled with the smoothed day-of-year mean of the other years 0.01–0.12 °C.
  Gap-tolerant mode changed the predictions least at every length.
- **Scattered one-day gaps** (1–20% of days, three draws each). With the default
  warm-up (15 days, segments of at least 30), 82–1% of observations were scored
  and the change was 0.04–0.24 °C up to 10% missing; at 20% the calibration
  failed. With a 4-day warm-up (segments of at least 8), 94–27% were scored and
  the change was 0.02–0.15 °C. Filling the days with a straight line changed
  the predictions by 0.005–0.03 °C. A 0-day warm-up scored 99–80% and changed
  the predictions little. But it flattered the reported fit (RMSE 0.53 °C
  against 0.64 °C on the same days without restarts, at 20% missing), because
  each segment starts from an observation.
Scores from gap-tolerant runs are not directly comparable to runs on complete
records, because the removed days (often floods or freezes) are rarely typical
(§16).

## 11. Cross-validation

Cross-validation tests how well calibrated parameters predict years they were
not fitted to. With `cross_validation.enabled: true` and `run_mode` DE, PSO or
LATHYP:

1. Years are labelled by calendar year, or by a water year starting in
   `water_year_start_month`.
2. Every year becomes a fold (one year each, or blocks of `n_years_per_fold`),
   the first one included. It needs no earlier data: in the default mode the
   hidden year keeps its air temperature and discharge, so the model runs
   through it as usual, after the warm-up year (§3), whose copy of the hidden
   year's measurements is hidden too (the simulation then starts at 4 °C, a
   year before the record); in gap-tolerant mode the hidden year is a gap
   during calibration, and is then simulated with its inputs restored, within
   the record's segments like any other day (§10). `skip_first_year` and
   `min_train_years` can exclude the first years (until version 0.5.0 the first
   two were excluded by default); every fold is calibrated on all the years it
   does not hide, so excluding them only removes test years. A year the record covers
   only in part (its last year, when it ends part-way through one) is used for
   training but not held out, with a warning: a few months are not a test of a
   year. Folds with fewer than `min_valid_obs` (default 10) observations are
   skipped.
3. For each fold: its water-temperature observations are hidden; `Qmedia`
   (unless set with `Qmedia:`) and, in gap-tolerant mode, the day-of-year
   climatology are recomputed without the fold; the model is calibrated on the rest; the full record is simulated; and
   NSE, KGE and RMSE are computed on the hidden days only (daily values,
   whatever `time_resolution` the calibration scored; in gap-tolerant mode not
   on the unscored start of a segment, §10). In gap-tolerant mode the fold's
   air temperature and discharge are also hidden during calibration, so the
   fold becomes a gap; they are restored for the simulation that is scored. Why
   the inputs are otherwise kept is explained below the list.
4. `cv_results.csv` lists each fold's scores and parameters, plus the mean and
   standard deviation across folds and "pooled" scores over all held-out days;
   `cv_bias_by_month.*` gives the mean error by month and season over the
   held-out days (§7). `cv_error_by_fold.*` draws each fold's RMSE, and
   `cv_parameters_by_fold.*` each fold's parameters with the jackknife intervals
   (below), as a difference from the mean of the folds in % of it; a
   parameter whose interval includes zero is listed, not drawn.
5. **Check of yearly statistics** (`cv_yearly_statistics.csv` and
   `cv_yearly_statistics_summary.csv`). For each held-out year, 1,000 series are
   made from the fold's simulation plus random error from the fold's own error
   model (σ and ρ estimated on its training years, as in §12). The highest daily
   mean, the highest 7-day moving mean and the number of days above `threshold`
   (default: the 90th percentile of the measured temperatures of all held-out
   years together) are computed in
   each series and in the measurements, over the days that were measured. A
   year counts if the held-out dates cover all of it and at least 80% of its
   `season_months` (default: the four warmest months) was measured. For each year and statistic the output gives the
   predicted percentiles, the share of series below the measured value (the
   probability integral transform, PIT, which is uniform between 0 and 1 if the
   predictions are right; Gneiting et al., 2007) and the **deviation**: measured
   minus predicted median. The summary gives the share of years inside the central
   50%, 80%, 90% and 95% ranges and the range at `prediction_interval`, the
   shares expected by chance (95% binomial range), and the
   mean deviation with its 95% confidence interval. Parameter uncertainty is not
   included (each fold has one parameter set), so these ranges are slightly
   narrower than a FORWARD run's (§13). Set `threshold` and `season_months` to
   the limit and season in question: the defaults are chosen from the measured
   temperatures of the held-out years themselves. That changes no prediction, but a
   question fixed in advance is easier to defend.
6. **Coverage at each level** (`cv_interval_coverage.csv`). From the same
   simulations, the share of measured held-out days, and of 7-day moving means,
   inside the central 50%, 80%, 90% and 95% ranges and at `prediction_interval`.
   It shows whether intervals at the level you report held at your site.
7. **Conformal margins** (`cv_conformal_margins.csv`). From the same
   simulations, the margin that would have made each interval hold in the
   held-out years, for days and 7-day and 30-day means, and how well it held
   in each year when set from the other years only. Optional; see §13.
   `cv_interval_coverage.*` draws the shares inside without and with the
   margins against the stated level. No band for chance is drawn: the values of
   a year are not independent (errors last several days), so a binomial band
   would be far too narrow.

Every range in items 5 to 7 is reported at `uncertainty_options.prediction_interval`
(default 90%), and coverage at 50%, 80%, 90% and 95% as well.

**What is hidden, and why.** A fold hides the held-out year's measured water
temperatures, the quantity predicted, and keeps its air temperature and
discharge, from which the year is then predicted. This is the standard design.
Cross-validation hides the responses of the held-out cases and predicts them
from their own predictors (Stone, 1974; Hastie et al., 2009, §7.10), and a
hydrological split-sample test simulates the test period from its measured
inputs (Klemeš, 1986; Coron et al., 2012). Using the inputs is not leakage,
which is information about the target that would not be available when
predicting (Kaufman et al., 2012): a prediction always has its inputs. The
model never uses measured water temperature, so hiding it removes all of the
year's information about the answer, and every step of the prediction that
uses it is repeated inside each fold (calibration, σ and ρ, and in gap-tolerant
mode the day-of-year climatology). During calibration the model runs through the held-out year with
its inputs, which shape only the first days to weeks of the next year.

Validation V12 tested the alternatives on 96 held-out river-years. Hiding the
inputs during calibration too (in gap-tolerant mode, where the year then becomes
a gap) changed no year's RMSE by more than 0.005 °C against the same mode with
the inputs kept (another optimizer seed alone: 0.008 °C), and a 60-day
buffer of unused days on each side of the year (h-block cross-validation;
Burman et al., 1994) by no more than 0.008 °C; neither changed the coverage of
the 90% interval or the mean error of the yearly statistics measurably.

**What it does not test.**

- *Errors in the inputs.* Cross-validation uses measured air temperature and
  discharge, so it measures the model's skill given correct inputs, as the
  "perfect predictor" experiments of climate downscaling do (Gutiérrez et al.,
  2019). Errors in projected, transferred or scenario inputs must be assessed
  separately (§16).
- *Forecasting a changing future.* Each fold is calibrated on later as well as
  earlier years, as is usual in hydrology (Coron et al., 2012), but where a
  record changes over time only a test that keeps time order is fully honest
  (Arlot and Celisse, 2010, §8.3). In V12, calibrating on earlier years only
  predicted as accurately (RMSE 0.787 against 0.785 °C on the same 78 years),
  but its 90% intervals held on 87.1% of days against 89.6%, because the error
  size estimated from earlier years only was smaller. V5 (the later years of
  each record) and V10 (warmer years) are the forward tests: quote them, as
  well as the cross-validation, for predictions of future years.

Large variation of the parameters between folds means they are poorly determined
by the data (equifinality). The spread between folds (`std`) is not a confidence
interval: the folds share most of their data, so it understates the uncertainty
(in validation V4 it contained the true values only 39–60% of the time).

`cv_results.csv` therefore also gives **jackknife intervals** for the parameters.
With θᵢ the parameters fitted without block i (m folds), θ̄ their mean, and n the
number of blocks in the whole record (whole years, or groups of
`n_years_per_fold`; a partial first or last year is not a block of the same size
and is not counted):

  SE² = (n − 1)² / [n · (m − 1)] · Σᵢ (θᵢ − θ̄)²,  interval = θ̄ ± t_(1+L)/2,m−1 · SE,

with L the level `uncertainty_options.parameter_interval` as a fraction
(default 90, so L = 0.90; the rows are named `jackknife_90_lower`,
`jackknife_90_upper` and `jackknife_se`). They are given when at least two
folds were run.

When every block is held out (m = n) this simplifies to the standard
delete-one-block jackknife, SE² = (n − 1)/n · Σᵢ (θᵢ − θ̄)². When fewer blocks
are held out (first years excluded, or years with too few observations), the
block variance is estimated from the m available deletions with the Bessel
correction (m − 1).

The timing `a7` is a fraction of the year, so 0.99 and 0.01 are a week apart,
not a year. Its fold values are first moved by whole years to the same side of
New Year (within half a year of their circular mean), and θ̄, SE and the
interval are taken of those. The interval is at most a year wide (θ̄ ± 0.5,
which says only that the timing is unknown) and can run past 0 or 1: 0.95 to
1.04 is mid-December to mid-January. The rows `mean` and `std` and the DE-MCMC
parameter table (§12) treat `a7` the same way. Where no fold crosses New Year
this changes nothing.

In validation V4 these 90%
intervals contained the true parameters 83–95% of the time for every version.
On the same data, the DE-MCMC parameter intervals (§12, default likelihood)
contained them 97% of the time for version 5 and 93% for version 8. For
versions 4, 7 and 8 set `Qmedia`
explicitly, so that every fold uses the same discharge scaling.

The jackknife intervals inherit the optimizer's randomness. Where parameters
trade off (equifinality), a fold can end on a distant parameter set with almost
the same fit, and that one fold widens the interval. In V12, another optimizer
seed alone changed the jackknife standard errors by a factor of 0.65 to 1.41
(median over the parameters, for each river and version), and those of single
parameters by up to a factor of 1.46 or down to 0.10. Read the jackknife intervals of
poorly determined parameters as indicative, and check them with a second
`random_seed`; predictions are not affected.

A cross-validation run does not also produce a single final calibration.

## 12. Parameter and prediction uncertainty (DE-MCMC)

`run_mode: DE-MCMC` first calibrates with DE (§8), then estimates how uncertain
the parameters and predictions are, using Markov chain Monte Carlo (MCMC). It
needs `objective_function` NSE or RMS: both are least squares, so the DE best fit
is also the most likely value of the likelihood below. A KGE best fit is a
different point, and the ranges would not describe it, so DE-MCMC refuses KGE.
The steps:

1. **Prior.** Every parameter value inside the bounds is considered equally
   plausible beforehand; values outside are impossible. Results therefore depend
   on the bounds.
2. **Likelihood** (how well a parameter set explains the data), computed on the
   same scored values as the objective (§7), assuming normally distributed errors
   of constant size (the size is estimated, not supplied). A model's daily errors
   persist (AR(1) correlation ρ, estimated once from the DE fit's daily
   residuals, limited to 0–0.99; see "Error persistence" at the end of this section), so n days of
   errors carry the information of fewer independent ones.
   - `noise_model: "ar1"` with `likelihood: "least_squares"` (the default):
     log L = −(n_eff/2)·ln(SSE/n), with n_eff = n / F and F the variance of the
     mean of the n scored errors relative to independent ones:
     F = 1 + (2/n)·Σ_{i<j} ρ^|tᵢ − tⱼ|, summed over all pairs of scored days
     tᵢ, tⱼ. Values on either side of a gap are therefore related, but less than
     consecutive days. For n consecutive days F tends to (1+ρ)/(1−ρ), the usual
     effective number of independent observations for AR(1) errors
     (n_eff = n·(1−ρ)/(1+ρ); for a few years of complete data the two differ by
     well under 1%, about 0.5% for four years at ρ = 0.86); for sparse measurements (say one day a week) F is much
     smaller, and n_eff closer to n. Its best value is the least-squares fit,
     the criterion the original authors calibrated with, and its spread is
     widened to allow for the autocorrelation.
   - `noise_model: "ar1"` with `likelihood: "exact"`: the exact AR(1) likelihood
     (the Gaussian density of the scored errors, with correlation ρ^|tᵢ − tⱼ|).
     Errors are converted to independent "innovations": the first scored day
     gives e₀·√(1−ρ²), and each later one, d days after the previous scored
     day, gives (eₜ − ρ^d·eₜ₋d)·√[(1−ρ²)/(1−ρ^2d)]. Then
     log L = −(n/2)·ln(SSE_innovations/n) + Σ ln(scale factors). Days on either
     side of a gap are linked through ρ^d rather than treated as independent;
     for d = 1 this is the usual eₜ − ρ·eₜ₋₁. This weighs
     day-to-day changes in the error far more than its overall level. On real
     rivers, where the model is never exactly right, it moved the parameters away
     from the best fit, to slightly worse and cooler predictions (see below), so
     it is not the default.
   - `noise_model: "iid"` treats every day's error as independent:
     log L = −(n/2)·ln(SSE/n). With autocorrelated errors this understates
     parameter uncertainty, and makes intervals for multi-day quantities far too
     narrow.
   With weekly or monthly scoring (§7) each scored value is the mean of a block
   of m days (m = 7N for `"Nw"`, 30 for `"1m"`), and block means are much less
   correlated from one block to the next than days are. The least-squares
   likelihood then uses the same F with block correlations: block means k
   blocks apart have correlation r_b·ρ^(m(k−1)), with r_b the correlation
   between the means of adjacent blocks of AR(1) errors (the formula g_m under
   "Error persistence" below, with m days). For n consecutive blocks
   F tends to 1 + 2·r_b/(1 − ρ^m); for m = 1 this is (1+ρ)/(1−ρ). The
   daily n_eff applied to block means would make parameter intervals 1.6–4.4
   times too wide for ρ = 0.5–0.95. Every scored value enters both likelihoods,
   including blocks next to a gap. The exact AR(1) likelihood is a day-scale
   model; with weekly or monthly scoring it treats the block errors as
   independent and warns, since its intervals are then too narrow if errors
   persist from block to block. Each likelihood replaces the error size by
   its best estimate; this gives the same result as treating the error size as
   unknown with the standard non-informative prior (∝ 1/σ) and averaging over it.
3. **Sampling.** `mcmc_walkers` (default 32; at least twice the number of
   fitted parameters) chains ("walkers") are started
   close to the DE optimum (spread 0.1% of each parameter's bound range,
   reflected back inside the bounds) and advanced together by `emcee`'s
   ensemble sampler with the differential-evolution move (ter Braak, 2006): each
   proposal moves a walker along the difference between two others, which suits
   the strongly correlated parameters of air2stream.
4. **Run length and convergence.** The sampler runs in blocks of 1,000 steps
   (at least 2,000). The first max(30% of steps, 5× the longest autocorrelation
   time, estimated on the whole chain so far) steps are discarded as burn-in
   (or `burnin_fraction` of them). It stops when the number of post-burn-in steps is
   at least 50 times the longest autocorrelation time (estimated after
   burn-in) and split-R̂ (computed after burn-in) is below 1.01 for every
   parameter, or when `mcmc_steps` (default 20,000) is reached. After burn-in,
   every k-th step is kept, with k half the shortest autocorrelation time
   (rounded down, at least 1). If the
   chain has not converged, the run stops with an error and writes its
   diagnostics (`strict_convergence: true`, the default); with `false` it
   continues and every output is marked as not converged.
5. **Prediction interval.** Up to 1000 parameter sets are drawn from the chain
   (without replacement).
   For each, the model is run and random error is added to every day: normally
   distributed with standard deviation equal to that parameter set's daily
   root-mean-square residual (`iid`), or an AR(1) series with the same standard
   deviation and ρ (`ar1`). Like the simulation itself, each simulated series
   is kept at or above `Tice_cover` (water is not colder than the ice floor),
   so in winter the lower edge of the band does not fall below it. The
   `prediction_interval` (default 90%; any level
   above 0 and below 100) is the band
   between the matching lower and upper percentiles of these simulations on each
   day. The program then reports the **coverage**: the share of observed days
   inside the band (it should be close to the nominal percentage). This band and
   its coverage are for the calibration period; for any other period, including
   validation, use a FORWARD run from the chain (§13).
6. Any drawn parameter set whose simulation diverges (§15) is excluded and
   reported: not finite, above `max_plausible_twat`, or, with RK4, RK2 or EUL, a
   difference that can grow more than `stability_max_growth` times (§6). If more
   than `max_divergent_fraction` (default 10%) diverge, the run stops (with
   `on_divergent_draw: "raise"`, at the first one).

On any single day, iid and AR(1) errors have the same spread, so the daily band
is about the same width under both. They differ for multi-day quantities (weekly
means, days in a row above a threshold): use the raw ensemble for those
(`save_ensemble: true`, and `pyair2stream.scenario`), never averages of the
daily percentiles.

**How ρ is estimated.** By default (`uncertainty_options.rho_timescale:
"weekly"`), ρ is the larger of the lag-1 correlation of consecutive days'
errors and the AR(1) coefficient that reproduces the correlation of
consecutive 7-day mean errors. `"daily"` uses the lag-1 correlation only. The
estimators, their properties, where ρ is used, the reasons for the weekly
scale, the evidence and the alternatives are set out in
[Error persistence: how it is estimated, and why the weekly scale](#error-persistence-how-it-is-estimated-and-why-the-weekly-scale)
at the end of this section.

**What the validation shows** ([validation/REPORT.md](../validation/REPORT.md)).
On synthetic data from a known truth, kept at or above 0 °C as real water
temperatures are (none of the 18,225 measured days of the Swiss rivers is below
0 °C), 90% prediction intervals contained 89–91% of new observations for
versions 5 and 8 with every likelihood. With the default least-squares
likelihood the 90% parameter intervals contained the true values 93–98% of
the time for both versions (V4). When each calendar year's errors were also
shifted by a random offset (0.18 °C, about the excess year-to-year variation
found on real rivers, V18), the parameter intervals still contained the truth
99–100% of the time, and the ranges of paired scenario differences held, but
90% intervals of 30-day means held only 83–85% of the time (V4, cases L and M). The exact AR(1)
likelihood's intervals for version 8 contained the truth only about 75% of the
time: its parameters trade off against each other and that posterior is far from
normal. The sampler was cross-checked against emcee's stretch move. On three real
rivers, 90% intervals contained 84.8–90.0% of daily values in years not used
for calibration (the default settings and every other setting tested gave
values in this range), and for 7-day means 87–93% with the default settings,
against 81–88% with `rho_timescale: "daily"` and 39–59% with `iid` (V5). On the same rivers, the parameters published by Piccolroaz et al.
(2016) lay inside these intervals for every river and version except version 8
on the Mentue, where 5 of its 8 lay outside (76 of 81 parameter values inside
in all): there many parameter combinations fit almost equally well, and the
published set is not where a least-squares calibration on these data lands
(V2).

**At other levels.** On synthetic data, mean coverage was within 1.5 points of
every level tested (50%, 80%, 90%, 95% and 99%) for every correctly specified
case (V4). (Before the synthetic data were kept at or above 0 °C, about 3% of
them lay below the ice floor, where no interval reaches, and coverage fell up
to 3.2 points short.)
On the Swiss rivers, pooled over 48 years held out by cross-validation per
version, daily intervals held from 50% to 95% (95% intervals: 94.4–94.5% of
days), but 99% intervals held only 98.0–98.2%: the model's real errors have
heavier tails than the normal distribution assumed (V11). In the later
validation years of V5, whose errors were larger than in calibration, daily
intervals were narrower than stated, more so at high levels (90%: 85–90%; 95%:
91–95%; 99%: 95–99.5%). 7-day means held at every level (V11: 96% at 95%,
98.5–99.1% at 99%).

**An alternative tested: an error size that changes with the season.** The
error size σ is the same all year. A size measured for each calendar month
(the root-mean-square residual of the month's days, interpolated smoothly
between months, with the same overall size) was tested by leave-one-year-out
cross-validation of the three Swiss rivers (versions 5 and 8, 96 held-out
years), against the constant size, on the same calibrations. The model's
errors varied only mildly over the year (monthly sizes 0.7–1.5 times the
yearly one, in no common pattern; on the Mentue smaller in summer). With
version 8 the seasonal size made the 90% intervals hold less often on the
hottest 10% of days (87.6% against 91.1%; by air temperature 87.8% against
91.0%) and for the highest daily mean of each year (72% of years against 80%),
with the same interval score overall (2.80 °C both; lower is better: it
rewards narrow intervals that hold). With version 5 it improved the interval
score by 3–5% but not the coverage on the hottest days (84% against 85%):
version 5 underestimates the peaks, a bias that a different error size cannot
remove. The constant size was therefore kept.

**Where the chain is centred.** With the default least-squares likelihood the
chain is centred on the DE best fit: in V5 the centre of the band stayed within
0.01 °C of the best fit's. With `likelihood: "exact"` it can be centred
elsewhere, also for versions whose parameters do not trade off: in V5 it moved
by up to 0.11 °C (cooler, Dischmabach version 5). For a limit on warm water, a
cooler band would understate the chance of exceedance.

**Outputs:** `MCMC_chain_*.csv` (post-burn-in samples, thinned as in item 4),
`MCMC_chain_*_meta.json` (σ, ρ, the settings the parameters were fitted with,
diagnostics, coverage, excluded draws), `MCMC_envelopes_*.csv` (the daily band
and median), `MCMC_ensemble_*.npz` (every simulated series, with
`save_ensemble: true`), and the
parameter summary `parameter_significance_*.csv` (posterior mean, standard
deviation, central credible interval at `parameter_interval`, default 90%, and
whether zero lies outside the central 95% credible interval, whatever the
interval's level). This is the Bayesian counterpart of a test at the 5% level,
not a p-value: it says 95% of the posterior lies on one side of zero.
Excluding zero only means something for parameters where zero means "no
effect" (`a2`, `a4`, `a5`, `a6`, `a8`). It says nothing about `a1`, `a3` or the
seasonal timing `a7`.

### Error persistence: how it is estimated, and why the weekly scale

This subsection documents the one part of the uncertainty method that is
pyair2stream's own: the choice of the AR(1) persistence ρ. A plain-language
account, with figures, is in
[UNCERTAINTY.md §5](UNCERTAINTY.md#5-the-models-errors-their-size-and-how-long-they-last).
The numbers below come from `docs/figures/make_uncertainty_figures.py`, which
calibrates versions 5 and 8 on the three Swiss rivers (DE, seed 42), and from
the validation suite.

**The problem.** The error model is an AR(1) process with one persistence
parameter ρ (§12, items 2 and 5). Real model errors have two memories. Their
correlation falls steeply over the first one or two days and then decays
slowly over weeks (UNCERTAINTY.md, Figure 4). An AR(1) correlation falls by the
same factor every day, so a single ρ cannot reproduce both. ρ must be chosen
for the quantities it is used for. Those are mostly aggregates: 7-day means,
runs of warm days, yearly peaks, counts of days above a threshold, and the
information content of a long record of daily errors.

**The estimators.** Let eₜ be the error (simulated − measured) on scored day t
at the DE best fit, within the segments of §10 (one segment without gap-tolerant
mode), the warm-up year excluded.

- *Daily*, ρ₁: the Pearson correlation of (eₜ₋₁, eₜ) over all pairs of
  consecutive scored days in the same segment, clipped to [0, 0.99]. With fewer
  than 30 pairs, ρ₁ = 0, with a warning.
- *Weekly*, ρ₇. For every start day s such that days s … s + 13 are scored and
  in one segment, let ē⁽¹⁾ₛ be the mean error over days s … s + 6 and ē⁽²⁾ₛ over
  s + 7 … s + 13. r₇ is the Pearson correlation of (ē⁽¹⁾ₛ, ē⁽²⁾ₛ) over all such
  s. Every start day is used, so the result does not depend on the day the
  weeks start, and the pairs overlap. ρ₇ is the solution of g₇(ρ) = r₇, where
  for blocks of m days

  `g_m(ρ) = Σ_{d=1}^{2m−1} (m − |d − m|) ρ^d / [m + 2 Σ_{k=1}^{m−1} (m − k) ρ^k]`

  is the correlation between the means of two adjacent, non-overlapping m-day
  blocks of a stationary AR(1) process. (The numerator is the covariance of the
  two block sums divided by the variance of one day: there are m − |d − m|
  pairs of days d apart across the two blocks. The denominator is the variance
  of one block sum, likewise scaled.) g_m is continuous and strictly increasing
  on [0, 1), with g_m(0) = 0 and g_m → 1 as ρ → 1, so the solution is unique;
  it is found by Brent's method. If r₇ ≤ 0, ρ₇ = 0. If r₇ ≥ g₇(0.99) = 0.954,
  ρ₇ = 0.99. With fewer than 140 pairs (about 21 complete weeks of
  scored days), ρ₇ is not computed and ρ₁ is used, with a warning.
- *The default*, `rho_timescale: "weekly"`: ρ = max(ρ₁, ρ₇).
  `rho_timescale: "daily"`: ρ = ρ₁.

Some values of g₇: g₇(0.3) = 0.05, g₇(0.5) = 0.12, g₇(0.7) = 0.26,
g₇(0.86) = 0.52. The curve is steep at high ρ, so ρ₇ is not sensitive to the
sampling error of r₇ there. On the Mentue, r₇ = 0.52 ± 0.05 gives
ρ₇ = 0.86 ± 0.02.

Both estimates need daily observations. A window counts only if all 7 days
are scored, so with many missing days ρ₁ is used, and ρ₁ needs consecutive
scored days: with a measurement every other day there are none, and ρ = 0,
with a warning. With ρ = 0 (fewer than 30 consecutive pairs), bands for
multi-day quantities are too narrow; a FORWARD run can then be given a ρ with
`uncertainty_options.ar1_rho`, which must be justified separately. The chain's
and the FORWARD run's `_meta.json` record `rho_measured: false` in that case,
and `summary.md` marks ρ as not measured.

ρ is estimated once, at the DE best fit, on the calibration's scored days. In a
cross-validation, each fold estimates its own σ and ρ on its training days. The
chain's `_meta.json` records `rho`, `rho_measured`, `rho_timescale`, `rho_likelihood`,
`scoring_block_days` and `likelihood_variance_factor` (F = n/n_eff). FORWARD
runs use the chain's ρ. They say so when it was estimated at another time scale than
their own `rho_timescale` (chains from version 0.4.1 or earlier used consecutive
days). If ρ reaches its limit of 0.99, a warning says so: errors that persist
for months usually mean a systematic error, such as a bias in one season (§7,
mean error by month and season).

*What kind of estimate it is.* ρ₇ is a moment estimate: the AR(1) that
reproduces one moment of the real errors, the lag-one autocorrelation of their
7-day means. It is not a maximum-likelihood estimate, and it does not claim the
errors are AR(1). If the errors are AR(1), ρ₁ and ρ₇ estimate the same ρ.
In validation V4, with AR(1) errors, the daily and the default estimates
averaged 0.691 and 0.699. If the
errors also have a slow part, ρ₇ > ρ₁. On the Swiss rivers, r₇ was 0.52–0.81,
where an AR(1) with ρ₁ implies g₇(ρ₁) = 0.25–0.51. So ρ₇ = 0.86–0.95 against
ρ₁ = 0.70–0.86.

**Where ρ is used.**

| Use | How |
|---|---|
| Least-squares likelihood (default) | n_eff = n / F, from the spacing of the scored days (item 2); about n(1 − ρ)/(1 + ρ) for complete daily data, and the block formula of item 2 for weekly or monthly scoring. This sets the width of the posterior, and so of the parameter intervals. |
| Prediction noise (DE-MCMC band, FORWARD runs) | each simulated series gets eₜ = ρ eₜ₋₁ + σ √(1 − ρ²) zₜ, zₜ standard normal, started from its stationary distribution in each segment, and is kept at or above `Tice_cover` |
| FORWARD runs | ρ is `uncertainty_options.ar1_rho` if set (with a note), else the chain's, from its `_meta.json`; only a chain that records none makes the run estimate ρ from its own residuals |
| Cross-validation check (§11) | each fold's own σ and ρ |
| Exact AR(1) likelihood | always ρ₁, because whitening (eₜ − ρ eₜ₋₁) is a day-scale operation |

**Why the weekly scale: predictions.** Compliance quantities are built from
many days. The variance of the mean of m consecutive errors depends on every
correlation up to lag m (Bayley and Hammersley, 1946):

  `Var(ē_m) = σ²/m · [1 + 2 Σ_{k=1}^{m−1} (1 − k/m) r_k]`.

Matched to consecutive days, an AR(1)'s correlation dies out within two weeks
(0.70¹⁴ ≈ 0.007), while the real errors' slow part does not. The table compares
four single-ρ choices: the typical error of an m-day mean that each implies,
divided by that of the real errors (six cases: three rivers, versions 5 and
8).

| m (days) | ρ₁ ("daily") | ρ matching the variance of 7-day means | ρ = max(ρ₁, ρ₇) ("weekly", default) | ρ matching 30-day persistence (g₃₀(ρ) = r₃₀) |
|---|---|---|---|---|
| ρ | 0.70–0.86 | 0.73–0.88 | 0.86–0.95 | 0.94–0.96 |
| 7 | 0.94–0.98 | 1.00 | 1.09–1.17 | 1.09–1.26 |
| 14 | 0.84–0.90 | 0.90–0.94 | 1.08–1.17 | 1.09–1.38 |
| 30 | 0.70–0.77 | 0.75–0.81 | 1.02–1.11 | 1.07–1.46 |
| 60 | 0.61–0.68 | 0.65–0.73 | 0.94–1.07 | 1.07–1.46 |
| 90 | 0.58–0.70 | 0.62–0.76 | 0.91–1.15 | 1.16–1.42 |

In variance terms, ρ₁ understates the variance of 30–90-day mean errors by a
factor of 1.7 to 3. The default overstates it by a factor of 1.17–1.37 for 7–14
days and is within 0.83–1.32 at 60–90 days. Of the four choices, it is the only
one that stays within about 20% (in standard deviation) of the real errors from
1 to 90 days. A noise model that understates low-frequency variability gives
intervals that are too narrow (Poppick et al., 2017). In hydrology, ignoring
error persistence understates the uncertainty of aggregated quantities (Evin et
al., 2014). Reliable intervals at several time scales need errors at several
time scales (McInerney et al., 2020).

Matching the *variance* of 7-day means gets 7 days exactly right, but not the
persistence *between* weeks, on which yearly peaks, counts and monthly means
depend. Matching a longer scale (30 days) over-widens every shorter quantity.
A week is the shortest scale at which the slow part dominates the correlation
(r₇ is about twice g₇(ρ₁) on every river). It also gives thousands of
overlapping pairs from a few years of data. And many temperature standards are
set on 7-day means.

**Why the weekly scale: parameters.** With correlated errors, the sampling
covariance of least-squares estimates is σ²(JᵀJ)⁻¹ JᵀRJ (JᵀJ)⁻¹ (the
"sandwich"; R is the correlation matrix of the errors, J the sensitivity of the
simulated temperature to each parameter on each day). The n_eff likelihood
widens every parameter's variance by the same factor, (1 + ρ)/(1 − ρ). Each
parameter needs a factor of about 1 + 2·Σ_k r_J(k)·r_e(k), with r_J the
autocorrelation of its sensitivity and r_e that of the errors.

- That is close to the full allowance for slow errors when the parameter's
  effect varies slowly (the constant a1, the seasonal amplitude a6 and timing
  a7).
- It is much smaller when the effect varies from day to day (the air
  temperature and relaxation coefficients a2 and a3).

With one factor for all parameters, the factor must be large enough for the
slowest parameter. Validation V4 computes this formula and compares it with the
measured spread of the estimates; they agree closely. With fast + slow errors,
ρ₁ made a7's interval about 1.5 times too narrow (measured 1.55; the formula
predicts 1.59). Its 90% interval contained the truth 67% of the time. The
weekly ρ gave it the right width (93%). The cost is that the intervals of the
fast-varying parameters are wider than necessary, by a factor of about two to
three in V4. That happens with either ρ: it is a property of a single effective
sample size. The two errors are not equal: an interval that is too wide errs on
the side of caution; one that is too narrow claims more than the data show. On
the Swiss rivers, the weekly ρ makes n_eff 2.3–3.4 times smaller than ρ₁ does,
so parameter intervals are 1.5–1.8 times wider.

**Why the larger of the two.** The result is never less persistent than
consecutive days show. When errors are only weakly correlated, r₇ is small and
imprecise, because g₇ is flat near 0 (g₇(0.5) = 0.12). ρ₇ alone would then be
noisy, and ρ₁ sets the floor. For AR(1) errors, taking the larger changes nothing
(V4, V9).

**The evidence.**

| Test | Weekly ρ (default) | Daily ρ | Check |
|---|---|---|---|
| AR(1) errors, synthetic: ρ estimated; 90% parameter intervals containing the truth | 0.699; 97.3% | 0.691; 97.3% | V4 E, G |
| Fast + slow errors, synthetic: 90% parameter intervals | 98.7% | 88.7% | V4 H, I |
| Same, interval of a7 alone | 93% | 67% | V4 H, I |
| Same, 90% ranges of yearly peaks and counts | 89–94% | 83–90% | V9 A |
| Real rivers, later years: daily values inside 90% intervals | 84.8–90.0% | 84.8–89.2% | V5 |
| Same, 7-day means | 87.2–92.9% | 80.8–88.5% | V5 |
| Same, 90% ranges of yearly peaks and counts | 80–93% | 60–87% | V9 B |

The synthetic fast + slow errors are built like the real ones (60% of the
variance in a part with ρ = 0.55, 40% in a part with ρ = 0.96). The real-river
tests use years that were not used for calibration.

**Criticisms and alternatives.**

- *The AR(1) is knowingly misspecified, and ρ₇ is not a likelihood estimate.*
  True. The aim is not to estimate the parameter of a true AR(1), but to choose
  the single-memory error model whose aggregates behave like the real errors'.
  The choice is judged by predictive coverage, out of sample (the table above).
  When the errors are AR(1), nothing is lost.
- *A two-component error model (fast + slow AR(1)) would be more faithful.*
  It would. The sum of two AR(1) processes is an ARMA(2,1) process (Box et al.,
  2015), and sums of AR(1) components can approximate much longer memories
  (Granger, 1980). It is not implemented. It adds two error parameters to be
  estimated jointly with up to eight model parameters. A few years of data hold
  only a few dozen independent slow episodes, so the slow part's variance and
  time scale are poorly determined. The effective sample size and the
  likelihood would need new forms and their own validation. It remains the
  natural refinement.
- *Parameter-specific widths would avoid over-wide intervals for a2 and a3.*
  Adjusting the posterior towards the sandwich covariance (Ribatet et al.,
  2012) would do this. It is not implemented. The current choice errs on the
  side of caution for those parameters, and predictions are not affected.
- *A block bootstrap of the residuals would need no error model* (Künsch,
  1989). It needs a block length, which is the same kind of choice. With long
  blocks, a few years of data give few independent blocks. And it cannot
  produce errors larger than those observed. Not implemented; a reasonable
  cross-check.
- *Why not choose ρ to maximise coverage in cross-validation?* That would tune
  the error model to the test and make the test meaningless. ρ is set by a rule
  fixed in advance, from the calibration data only; the tests then check it.
- *Seasonal errors.* The errors' size varies by season (§16); ρ and σ are the
  same all year. Check coverage in the season of the limit (V5 reports summer
  coverage).

Use `rho_timescale: "daily"` to reproduce results made with version 0.4.1 or
earlier, or to show how much a conclusion depends on the choice.


## 13. Forward runs and scenario comparisons

`run_mode: FORWARD` runs the model with known parameters on any input file,
without calibrating. It requires the calibration `Qmedia` (§4). Given
`paths.calibration_metadata` (the calibration's `calibration_metadata.json`), it
takes `Qmedia` and the calibrated parameters from it (unless
`parameters_forward` is given), refuses a different model version, integrator
or `Tice_cover`, a different `min_theta_floor` (for the versions that use
discharge), or a `Qmedia:` setting that differs from the recorded one,
and warns if any day has θ outside the range seen in calibration
(extrapolation), giving the number of days, the first one, the lowest and
highest θ, and how many are zero-flow days run at `min_theta_floor` (or, for
version 7, at θ = 0). θ is taken
as the model uses it, so zero-flow days count at the floor, both in the
calibration's range and in the run. If the file contains water-temperature observations, the fit is
reported as in §7.

**Prediction intervals** (`forward_options.enable_prediction_intervals: true`)
reuse a DE-MCMC chain (`mcmc_chain_path`; if the file does not exist, the run
warns and gives no intervals): `n_samples` (default 1000, at most the chain's
length) parameter sets are drawn without replacement, each is run, and error
is added; each simulated series is kept at or above `Tice_cover`, as in §12.
Unlike the DE-MCMC band, every draw gets the same σ. The error model (`ar1` or
`iid`) is the one the chain was fitted with, recorded in its `_meta.json`,
unless the run's settings name another (then a note says so). Its standard
deviation σ is `forward_options.residual_sigma`, or else the root-mean-square
daily residual of the calibration's best fit, stored in the chain's
`_meta.json` (without either, the run stops). For `ar1`, ρ is
taken from `ar1_rho`, else from the chain's `_meta.json`, else from this run's
own residuals. A value set in the run's settings instead of the chain's is
reported as a note, so it appears in `summary.md`.
With the `_meta.json` that DE-MCMC writes next to the chain, the interval
therefore does not depend on the observations it is checked against. The run
refuses a chain whose `_meta.json` records another model version, integrator,
`Qmedia` (by more than 0.1%), `Tice_cover` or `min_theta_floor` than its own.
Files written before these were recorded give a note asking you to check them. Coverage is reported if observations exist. The noise
model, σ and ρ used are recorded in the run's
`Forward_Prediction_Ensemble_*_meta.json`. σ and ρ are used at their estimated
values; their own uncertainty is not added.

**Probability that a limit was exceeded.** With `save_ensemble: true` every
simulated series is kept (`.npz`): one per parameter draw, each with its own
error series. A probability is computed in three steps:

1. In each series, compute the quantity the limit is defined on.
   `scenario.year_statistics` gives each year's highest daily mean, highest
   7-day moving mean (the day and the six before it) and number of days above a
   threshold, defined exactly as in the cross-validation check (§11). A year
   the dates cover only in part (the first or last year of a file that starts
   or ends part-way through a year) is left out, with a warning, unless
   `partial_years="keep"`.
   `scenario.aggregate` gives means (or sums, maxima) over consecutive fixed
   periods (blocks of N days from the first date, or calendar weeks or months).
   A period counts only if every one of its days has a simulated value: a period
   the dates cover only in part (at either end of the file) or that includes a
   gap gets no value, with a warning, since a 3-day mean is not a 7-day mean
   (`min_days=N` accepts periods with at least N simulated days;
   `return_periods=True` also returns each period's label).
   `scenario.exceedance` counts days above a threshold, optionally
   only in runs of at least k consecutive days. Days not simulated (gaps) are
   not counted as above, and it warns when there are any.
   `scenario.paired_difference` refuses two runs that simulated different days.
2. The probability of exceedance is the share of series in which that quantity
   exceeds the limit. With 1,000 series it carries a sampling error of at most
   ±0.03 (95%).
3. A range for the quantity (for example 90%) is given by the matching
   percentiles across the series.

Never compute such a quantity from the daily band: the upper edge of the daily
band is not the upper edge of a weekly mean or a yearly peak.

**Checking and correcting yearly statistics.** The model's error on the hottest
days is not always its typical error. In years not used for calibration, the
simulated yearly peak was on average 0.6–0.8 °C too high on the Mentue with
version 8, and with version 5 up to 0.9 °C too high on the Rhône and 0.5 °C too
low on the Dischmabach (V11). Random error of the typical size cannot remove
such a bias, so the ranges of yearly statistics then miss the measured value
more often than they state. Ranges for daily values and 7-day means are much
less affected (V5, V10). For a yearly statistic:

1. Run a cross-validation of the calibration years (§11) with the `threshold`
   and season of the question. `cv_yearly_statistics_summary.csv` shows how
   often the ranges held, and the mean deviation (measured minus predicted
   median) with its 95% interval; an interval that excludes zero is a bias.
2. Correct the statistic of every simulated series with
   `scenario.correct_statistic(values, deviations)`, using that statistic's
   deviations from `cv_yearly_statistics.csv`. Each value is shifted by the
   mean deviation plus a random draw of its uncertainty (its standard error
   times a Student t variable with n − 1 degrees of freedom, for n held-out
   years; at least 3). This is a bias correction estimated out of sample, as in
   model output statistics (Glahn and Lowry, 1972). With few years the shift is
   uncertain, and the corrected range is wider. A number of days cannot be
   negative, but a shifted one can: give `lower=0` for counts, and corrected
   values below it are set to 0. This changes the reported range, not the
   probability of exceeding a limit of 0 days or more.
3. Compute the probability and range from the corrected values, and report the
   check with them.

The correction assumes that the model's average bias in the statistic is the
same in the years predicted as in the years held out. It is applied always, not
only when the check finds a bias, so the procedure does not depend on the
result.

**What the validation shows** (V9, V11). On synthetic data, where the model and
its error model are exactly right, the stated probabilities for yearly
statistics came true as often as stated, and the 90% ranges contained the
measured value 83–96% of the time (V9 A). On the three Swiss rivers, over 48
held-out years per version (V11), the uncorrected 90% ranges held in 79–92% of
years for version 8 and 73–81% for version 5. After the correction they held
in 85–94% for both versions, within the range expected by chance, and the
measured value sat on average at the middle of the simulations (mean PIT
0.48–0.50, against 0.31–0.52 before). At other levels the corrected ranges held
in 77–85% of years at 80%, 92–100% at 95% and 100% at 99%, all within the range
expected by chance. The highest daily mean remained at the
low end (85%): single-day peaks are the hardest statistic to predict. Applied
as recommended to genuinely later years (cross-validation of the calibration
years, then correction of the FORWARD simulations of the validation years; V9
C, 15 river-years), the correction made the probabilities closer to what
happened for 5 of 6 version and statistic pairs (version 8's Brier skill score
against the share of past years rose from 0.09–0.42 to 0.34–0.51), but version
8's 90% ranges for the highest daily mean still held in only 11 of 15
river-years. Version 5 predicted almost the same peak every year on the Rhône,
where discharge drives summer temperature; the correction removes its bias, but
not its inability to follow the years.

**Widening the intervals to the misses of held-out years (optional conformal
margins).** Where the cross-validation shows that the intervals held less often
than stated at a site (`cv_interval_coverage.csv`, §11), they can be widened by
how far the held-out years' measurements fell outside them. This is split
conformal prediction (Vovk et al., 2005; Lei et al., 2018), in the form that
adjusts an existing interval (conformalized quantile regression; Romano et al.,
2019):

1. A cross-validation of the calibration years (§11) writes
   `cv_conformal_margins.csv`. From the simulations of item 6 of §11, each
   measured held-out value y, with central L% range [lower, upper] in its
   fold's simulations, gets the **score** s = max(lower − y, y − upper): how
   far it lay outside the range (negative inside). The **margin** at level L is
   the L% quantile of the scores, every held-out year carrying the same total
   weight (each of its n values 1/n), so a year with more measured days does not
   count more. Margins are given for days and for 7-day and 30-day moving means
   (all days measured), at 50%, 80%, 90% and 95% and at `prediction_interval`.
   With fewer than 3 held-out years no margins are written.
2. The widened interval is [lower − margin, upper + margin], never below
   `Tice_cover`. A negative margin narrows the interval (never past its
   middle). A FORWARD run with `forward_options.conformal_margins` set to the
   file adds the widened daily interval at `prediction_interval` to its
   envelope file (`Twat_mod_lower_conformal`, `Twat_mod_upper_conformal`) next
   to the unwidened one, and records the file, its SHA-256 and the margin in
   its `_meta.json`. It refuses a file made with another model version, error
   model (`noise_model`) or ρ time scale, or a run that overrides σ or ρ: a
   margin measures the misses of one model and error model. A different
   station name gives a note.
3. For 7-day or 30-day means, apply the margin of the same window and level to
   the range of the saved simulations' means: `scenario.conformal_range(means,
   L, scenario.conformal_margin(path, L, window_days))` (for calendar months,
   use the 30-day margin).

The file's column `inside_after` checks the margin out of sample: each held-out
year judged with a margin from the other years only. Quote it with the margin.

*Why it is valid, and when it is not.* Split conformal intervals contain a new
value with probability at least L if the calibration cases and the new case are
exchangeable (Vovk et al., 2005). Daily values of one year are not, so the units
here are whole years, and the misses of a predicted year are assumed to be like
those of the held-out years. For dependent data whose behaviour does not change
over time, the coverage of split conformal intervals approaches L as the
calibration record grows, at a rate set by the dependence (Oliveira et al.,
2024). It is not guaranteed for a short record: the margin from 5 years is
uncertain, and the exact finite-sample version needs at least L/(1 − L) units
(9 years for 90%, 19 for 95%), so it is not used. If the model's errors change
over time (a changing catchment, a warmer climate), past misses do not describe
future ones, as for every other method here. The margin is the same all year,
so check coverage in the season of a limit (V19 reports summer). It comes from
fold simulations without parameter uncertainty and is added to a FORWARD range
that includes it, so it errs slightly wide. It does not apply to scenario
differences (the error cancels there, below) or to yearly statistics, for which
the bias correction above is the method: within one river, a 90% margin for a
yearly value would need at least 9 held-out years.

*What the validation shows* (V18, V19). On the 23 British Columbia rivers, which
played no part in developing the error model, 90% intervals without margins
held on 86.9% of days, 87.0% of 7-day means and 84.8% of 30-day means in
2021–2022 (V18). With the margins (median 0.21 °C for days) they held on
90.7%, 90.7% and 92.1%, and 95% intervals on 95.6% of days (against 92.0%), at
a cost of 0.35 °C of width (3.13 against 2.78 °C); in summer 88.8% (83.4%
without), and on the days of the 2021 heat dome 86.0% (81.6%). In the 160
held-out years, each with a margin from the river's other years, 90% intervals
held on 89.5% of days, 89.3% of 7-day means and 88.8% of 30-day means (86.3%,
86.2% and 82.3% without). On the 3 Swiss rivers, where the intervals already
held, the margins were small (median 0.07 °C for days, −0.03 °C for 7-day
means) and kept them holding: in the later years 88.9% of days, 89.5% of 7-day
means and 89.8% of 30-day means (87.8%, 91.4% and 89.9% without); in the
held-out years 89.8%, 89.6% and 89.6%. Pooled coverage is right; single rivers
still vary. With the margins, 90% intervals held on 77–96% of the later-year
days of the converged British Columbia rivers. 99% intervals with the margins
held on 98.9% of later-year days in British Columbia but 97.0% in Switzerland:
a 99% margin rests on the few largest misses, and is uncertain. The 95%
confidence intervals of these shares, from resampling rivers and calendar
months (later years) or held-out years together, since rivers share their
weather (pigeonhole bootstrap; Owen, 2007), are given in the reports: for 90%
intervals of later-year days in British Columbia, 81.9–90.9% without margins
and 86.4–94.0% with them.

*A test fixed in advance* (V20). After V19 the method was frozen, and V20, with
its pass criteria, was written before any model was run on 30 rivers of the
north-eastern United States, chosen by a fixed rule from USGS records
(`data/usa_northeast/`). With the margins, 90% intervals held in 2021–2023 on
91.9% of days (95% confidence interval 89.7–93.9%, rivers and months
resampled), 92.4% of 7-day means and 93.0% of 30-day means, and in the held-out
years on 89.8%, 89.6% and 89.6%: every criterion was met. Without them, 90%
intervals held on 90.8% of later-year days and 87.4% of held-out days, and 95%
intervals in held-out years on 91.9% of days and 91.1% of 30-day means, short
of the accepted 92.5%.

*Single rivers* (V18–V20). Whether rivers differ by more than chance is tested
as in a meta-analysis of proportions: each river's share, with a sampling
variance from the spread of its months or years; Cochran's Q, I², the standard
deviation τ of the rivers' true shares (DerSimonian and Laird, 1986) and a 95%
prediction range for a new river (Higgins et al., 2009). Without margins, the
north-eastern United States rivers differed in their held-out years (τ = 3.8
points for days; a new river 80–96%), and the British Columbia rivers did not
(τ = 0). With the margins, a new river's 90% intervals for later-year days are
expected to hold on 88–98% of days (V20; 88–97% in British Columbia), but
83–95% on 81 Swiss rivers (CAMELS-CH, an exploratory run not judged by
criteria fixed in advance: `validation/reports/CAMELS_CH.md`). In the
held-out years the margins make the rivers alike almost by construction, since
each river's margin comes from its own other years; the later years are the
test. With months as blocks, shifts shared by the months of one year are left
out of a river's sampling variance, so the later-year differences are, if
anything, overstated.

**Comparing two scenarios** (for example observed versus naturalised flow): run
FORWARD once per scenario from the same chain with `save_ensemble: true`, and
for the second run set `forward_options.reuse_sample_indices_from` to the first
run's `Forward_Prediction_Ensemble_*_meta.json`, so both use exactly the same
parameter sets. `scenario.paired_difference_from_files()` then checks this, and
that both runs used the same error model, σ and ρ, before computing the
difference draw by draw, which gives an uncertainty band for the
*difference* itself. The random error added to a draw is generated from a seed
fixed by the chain's content and the draw's row in it, so both runs add the same
error to the same draw on the same day and it cancels in the difference: the
band is the parameter uncertainty of the effect. This assumes the model's error
on a given day would be the same under both scenarios. The cancellation is not
exact on days when a member is raised to the ice floor `Tice_cover` in one run
but not the other (near-freezing water); there the difference is smaller than
the simulated effect. In gap-tolerant mode each
run starts a segment at the equilibrium temperature A/B of its own first day's
conditions (§10), so the two runs start it at different temperatures: on a
segment's first day the difference is the equilibrium (steady-state) response
to that day's change, not the simulated, lagged one, and it settles to the
simulated response within the unscored warm-up days (`warm_up` = 1), which are
best left out of the difference. The validation checks
that the paired difference equals the exact effect where it is known (V8).

## 14. Sensitivity analysis

With `sensitivity_analysis: true`, after calibration each used parameter is
moved up and down by p% (each value in `sensitivity_perturbations`) of its
calibrated value (`sensitivity_perturbation_mode: "value"`) or of its bound range
(`"range"`), limited by the bounds, one parameter at a time. The index is the
mean absolute change in simulated water temperature over scored days, divided by
the relative size of the change: °C per 100% change of the parameter (or per one
bound range). It is local (valid near the calibrated values only) and ignores
interactions between parameters. Rows are marked `Bounded` when a bound made the
change one-sided.

## 15. Automatic checks

| Check | When | Effect |
|---|---|---|
| Missing, repeated, unordered or unreadable dates; text values; missing columns; incomplete `T_air`/`Discharge`; non-positive discharge; no `T_water` measurements; 29 February in a `noleap` file; short record (§2) | loading each file; the validation file before calibration | error |
| `T_air` or `T_water` outside a plausible range; a validation file shorter than 30 days (validation skipped); validation days that are also calibration days; 29 February rows removed with `drop_29_february` (§2) | loading each file; the validation file before calibration | warning |
| The output folder already holds files from earlier runs | start of each run | warning |
| Invalid version, run mode, integrator, objective, time resolution, `prc`, bounds; DE-MCMC with KGE (§12) | loading config | error |
| Stability of RK4, RK2 or EUL (B vs. limit, §6; CRN and EXP are not checked) | before each user-facing simulation | warning; error if >10% of days exceed it (`stability_error_fraction`), or if a difference can grow more than 100 times over a stretch of days (`stability_max_growth`) |
| Simulated temperature not finite or above `max_plausible_twat` (60 °C) | after each user-facing simulation | error |
| Negative relaxation rate B, or a daily simulation that zigzags (§7) | after calibration, before DE-MCMC sampling, FORWARD runs | warning |
| ρ at its limit of 0.99; exact likelihood with weekly or monthly scoring (§12) | DE-MCMC | warning |
| Recomputed objective matches the calibration result | after calibration | error |
| Discharge outside the calibrated range (any day, zero-flow days at `min_theta_floor` included) | FORWARD runs given `paths.calibration_metadata` (which records the range) | warning |
| Negative discharge (a missing-value code other than −999) | loading each file (versions 4, 7, 8) | error |
| Zero discharge with `min_theta_floor` set | loading each file | warning |
| Zero discharge, version 7 (simulated at θ = 0) | loading each file | note |
| Zero discharge in gap-tolerant mode, versions 4 and 8 without `min_theta_floor` (§10) | loading each file | warning (days become gaps); error in a FORWARD run |
| Calibration file shorter than 365 days; FORWARD file shorter than 30 days (§2) | loading each file | error |
| Validation or FORWARD file shorter than a year (§2, §3) | loading each file | warning |
| Segment warm-up, or the unscored start of a file shorter than a year, too short (§3, §10) | gap-tolerant runs; files shorter than a year | warning |
| MCMC convergence; draws that diverge or, with RK4/RK2/EUL, are unstable (§12) | DE-MCMC, FORWARD intervals (a chain recorded as not converged gives a warning) | warning / error |
| Chain or calibration fitted with another model version, integrator, `Qmedia`, `Tice_cover` or `min_theta_floor` (§13) | FORWARD runs | error |
| `Qmedia` zero or negative (§4) | loading data (versions 4, 7, 8) | error |

## 16. Limitations and good practice

- **Daily means only.** Inputs and outputs are daily means. The model cannot
  predict daily maxima, minima or sub-daily peaks; a criterion defined on those
  needs a separate, justified relationship.
- **Fitted, site-specific model.** Parameters describe one site and period, and
  assume the river behaves the same way in the period predicted (no new dam,
  effluent, abstraction pattern or loss of shading in between). Predictions for
  conditions outside the calibration range (air temperature, discharge) are
  extrapolations; check the θ-range warning. In validation V10, calibrating on
  the coolest (or highest-flow) third of each Swiss river's years and predicting
  the warmest (or lowest-flow) third cost at most 0.07 °C of RMSE compared with
  calibrating on the middle third, but a single extreme period can still be
  missed: in the Mentue's 2003 heatwave, the model calibrated on the three
  coolest summers put August's highest daily temperature 1.9 °C above the
  measured one.
- **Inputs are taken as exact.** The uncertainty covers the parameters and the
  model's own error, not errors in the air temperature or discharge supplied.
  Calibration, validation and cross-validation use measured inputs; a
  prediction from projected, transferred (another station) or scenario inputs
  carries their errors too. Assess those separately, for example by running
  several input series.
- **Choose a version that suits the river.** Where discharge drives the summer
  temperature (the Rhône here), versions without a discharge term (3–5) did
  hardly better than simple alternatives, and version 5's probabilities for
  yearly peaks were no better than going by past years (V5, V9, V10); on the
  hottest days its 90% intervals held on only 83–84% of days, against 91% for
  version 8 (V14). Compare
  versions on validation years or by cross-validation (§11).
- **Record length.** In V16, calibrations on 3 consecutive years of a Swiss
  river predicted the later years with a median RMSE at most 0.034 °C above
  that of the calibration on the whole record (7–21 years). Single years cost
  0.04–0.06 °C as a median and up to 0.18 °C (version 8). The later years
  tested were similar to the calibration years; for conditions outside them,
  see the bullet above and V10.
- **Compared with regression.** In V17 (3 Swiss and 23 British Columbia
  rivers), version 8's held-out daily RMSE was below that of the best of four
  regressions on air temperature (the best chosen on each river after seeing
  the held-out years) on 23 of 26 rivers: medians 0.74 against 0.89 °C
  (Switzerland) and 0.96 against 1.17 °C (British Columbia). On yearly peaks,
  the hottest 10% of days and the 2021 heat dome it was better on 13, 16 and 14
  of 23 British Columbia rivers, and on the Swiss yearly peaks on 1 of 3 (median
  error 0.58 against 0.60 °C). Version 5 beat the best regression on 18 of 26
  rivers.
- **Yearly statistics need the cross-validation check.** Their computation is
  right (V9, synthetic data), but the model can be biased on the hottest days,
  and uncorrected 90% ranges for yearly statistics held in only 73–92% of
  held-out years on the Swiss rivers. Check them by cross-validation and correct
  them (§13); corrected, they held in 85–94% (V11). Ranges for the highest
  daily mean remained the least reliable (85% in V11, 11 of 15 later years in
  V9 C). The check needs years: with fewer than about 5 held-out years it can
  say little.
- **Different parameter sets can fit equally well** (equifinality), especially
  for versions 7 and 8. Inspect the dotty plots; a parameter at a bound suggests
  the bounds are too narrow. Prefer the simplest version that validates well.
- **Prediction intervals rest on assumptions**: normally distributed errors of
  constant size, independent or AR(1). Check the residual plots (histogram,
  Q-Q, autocorrelation) and the reported coverage, ideally on validation data.
  Errors are often larger in some seasons than others, so also check coverage
  in the season a limit applies to (on the Swiss rivers, summer coverage of 90%
  intervals was 83–98%, validation V5).
- **Converged sampling.** MCMC results are only valid once converged; by
  default the run stops otherwise (§12).
- **Multi-day quantities** (7-day means, runs of days above a limit) need
  `noise_model: "ar1"` and must be computed from the saved simulations. Even
  then their intervals were somewhat narrow on real rivers (§12).
- **Intervals for new years are slightly optimistic**: σ is estimated on the
  calibration years, and errors are usually somewhat larger in other years. On
  the British Columbia rivers 90% intervals held on about 87% of days and 85%
  of 30-day means in later years (V18). Check coverage at your site by
  cross-validation; where it is short, the conformal margins (§13) widen the
  intervals by the held-out years' misses (V19), and on rivers never used to
  develop the method they then held at their stated levels (V20).
- **Choose the level knowing its record.** Any level can be set
  (`prediction_interval`, `parameter_interval`). On the Swiss rivers daily
  intervals held from 50% to 95%, but 99% daily intervals missed about twice
  as many days as stated (98.0–98.2% held, V11), and in years unlike the
  calibration years 95% intervals held 91–95% and 99% intervals 95–99.5% (V5).
  Before reporting a 95% or 99% daily interval, check it at your site with
  `cv_interval_coverage.csv` (§11) and on validation years.
- **Scenario differences** assume the model's error on a given day would be the
  same under both scenarios, so their band shows parameter uncertainty only
  (§13).
- **Metric caveats.** KGE's ratio of means is unstable when mean water
  temperature is near 0 °C. AIC/BIC assume independent errors and favour more
  complex versions when errors are autocorrelated. Gap-tolerant scores are not
  comparable to complete-record scores.
- **Record what you ran**: the config file, `random_seed`, the pyair2stream
  commit (`git rev-parse HEAD`), the Python package versions (`pip freeze`), and
  the output files `calibration_metadata.json` and any `_meta.json`.

**Evidence that the implementation is correct** is in
[validation/REPORT.md](../validation/REPORT.md), produced by
`validation/run_all.py`: identical results to the original Fortran on real
inputs for every version and Fortran integrator (to 5×10⁻⁶ °C, the precision of
its printed output), and identical calibration scores and weekly and monthly
averages, with and without gaps; all 30 published RMSE values of Piccolroaz et al. (2016)
reproduced to within 0.001 °C, and their parameters recovered by recalibration
except where the parameters trade off (4 of 15 cases: versions 7 and 8 on the
Mentue and the Rhône, where recalibration fits slightly better with different
parameters and the same predictions, and the original program's own runs do
not reproduce the published parameters either); recovery of a known truth; the coverage of intervals
on synthetic data; out-of-sample performance on three real rivers; numerical
accuracy; gaps; exact answers from the workflow and scenario tools;
probabilities of exceeding a limit, on synthetic data and real rivers (V9);
predictions for warmer and lower-flow years than those calibrated on (V10); and
the cross-validated check and correction of yearly statistics (V11); and that
the cross-validation's design does not flatter the model (V12); the 30
published errors of Toffolon and Piccolroaz (2015), computed with RK4, also
reproduced, and their parameters returned by calibration with RK4 (V13); and
prediction intervals on the hottest days (V14); and the simulations published
by an independent group for 23 rivers in British Columbia, reproduced day by day
(V15); predictions from short records (V16); a comparison with regressions on
air temperature (V17); prediction intervals on the British Columbia rivers,
which played no part in developing the error model (V18); the conformal
margins on all 26 rivers (V19); and the frozen method on 30 rivers of the
north-eastern United States, with criteria fixed in advance (V20). V5, V9,
V10, V14 and V18 do not pass all their criteria; the report says where and
why. The errors found in the published studies are documented in
[PUBLISHED_RESULTS.md](PUBLISHED_RESULTS.md). The test
suite (`pytest tests/`) also compares against the Fortran and checks each
safeguard above.

## 17. Differences from the Fortran original

These are deliberate; each is covered by tests.

- **Default integrator is `CRN`** (the choice suggested in the Fortran's example input);
  RK4/RK2/EUL are unchanged and match the Fortran exactly.
- **Default optimiser is DE + L-BFGS-B**; PSO and LATHYP are kept.
- **PSO**: the first global best is the best initial particle (the Fortran
  looks it up in a score array that is still all zero, so it always takes the
  first particle); failed (NaN) evaluations are ignored; and the early-stop
  test uses a tolerance of 1e-4 (the Fortran's test can never be met, so it
  always runs to the end).
- **`Qmedia`** leaves out zero-flow days when the model does not simulate them
  (versions 4 and 8 without `min_theta_floor`; the Fortran averages every
  non-missing value, although it cannot simulate those days), and is fixed at
  the calibration value for validation and FORWARD runs instead of being
  recomputed from each file (§4). Negative discharge is refused (§2).
- **Seasonal phase** is computed from each row's real date (equivalent for
  records starting on 1 January), so a record may start on any date, with the
  warm-up year taking the phase of the rows it copies. The Fortran takes it
  from the row number and does not check that a record starts on 1 January: a
  published calibration whose record started on 1 November was run with its
  seasonal cycle ten months out of phase (V15;
  [PUBLISHED_RESULTS.md](PUBLISHED_RESULTS.md)).
- **Checks added**: missing values, implausible values, non-positive discharge,
  unused parameters, integrator stability and divergence (§15); the Fortran
  would run on silently.
- **Time resolution**: an out-of-range index in the Fortran's weekly aggregation
  of the last, partial block is avoided; monthly aggregation accepts only `1m`
  (the Fortran ignores the number of months); a week or month without
  observations is never scored (with `prc` 0 the Fortran divides by zero); and
  `prc` applies to a month's calendar length, so a month the record covers only
  in part is not scored as a whole one (the Fortran compares it with the days
  present; the results differ only for records that start or end part-way
  through a month).
- **`0_*.csv`** records every evaluated parameter set (the Fortran's
  `mineff_index` filter is not applied).
- **Added features**, not in the Fortran, and the question each one answers:


| Feature | Question it answers | What it adds | § |
|---|---|---|---|
| `EXP` integrator | Is the result an artefact of the numerical scheme? | A second unconditionally stable scheme, to check `CRN` against | §6 |
| Stability check of explicit schemes | Can an RK4, RK2 or Euler run be trusted with these parameters and this discharge? | Stops runs in which a difference can grow more than `stability_max_growth` times, even where the output looks plausible | §6, §15 |
| Input and run checks | Are the inputs and the results physically plausible? | Clear errors and warnings instead of silently wrong numbers | §2, §15 |
| Gap-tolerant mode | Can a record with missing air temperature or discharge be used? | Simulates and scores only the stretches with complete forcing | §10 |
| Any start date; 365-day calendars; zero discharge | Can climate-model output, records not starting on 1 January, or rivers that dry up be modelled? | Seasonal phase from the real date; `calendar: noleap`; θ = 0 in version 7, `min_theta_floor` for versions 4 and 8 | §2, §4, §5 |
| Leave-one-year-out cross-validation | How well does a calibration predict years it was not fitted to? | Scores on held-out years, by month (`cv_bias_by_month`) and pooled | §11 |
| Jackknife parameter intervals | How much do the parameters change with the years used? | A second estimate of parameter uncertainty, independent of the likelihood | §11 |
| DE-MCMC with an autocorrelated error model | How precisely do the data fix each parameter, and what range of daily water temperature is plausible? | Parameter intervals and prediction bands that allow for errors persisting over days | §12 |
| FORWARD prediction intervals | What range of water temperature is expected in another period or scenario? | Intervals from the chain plus simulated model error, for any input file | §13 |
| Cross-validated interval coverage | Did the intervals hold as often as stated in years not used for calibration? | Coverage at each level, for days and 7- and 30-day means | §11 |
| Conformal margins (optional) | How much wider must the intervals be at this site to hold as stated? | Margins from the held-out years' misses, checked out of sample (`inside_after`) | §11, §13 |
| Exceedance probabilities | What is the chance that a yearly statistic (highest daily or 7-day mean, days above a threshold) exceeded a limit? | Probabilities from the saved simulations, judged by the Brier score and the PIT | §13 |
| Cross-validated correction of yearly statistics | Is the model biased in yearly peaks and counts, and by how much? | The bias measured on held-out years, and its correction with its own uncertainty | §11, §13 |
| Paired scenario comparisons | How much does an abstraction or a warmer climate change water temperature? | Differences from the same parameter draws in the same order, with a check that two runs are paired | §13 |
| Sensitivity analysis | Which parameters does the fit depend on most, locally? | A one-at-a-time index around the best fit | §14 |
| Filled series | What was the water temperature on days without a measurement? | `filled_water_temperature_*.csv`: measurements, with the model's value and range in the gaps | USER_GUIDE §8 |
| Reproducibility and records | Can the run be repeated and audited? | `random_seed`; a summary of each run (settings, versions, seed, files) in `summary.md`; checks that chains, margins and scenario runs belong together | §8, §13 |
| Python interface and figures | Can the steps be scripted and the results inspected? | `run`, `Model` (calibrate, check, predict) and `pyair2stream.plots` | USER_GUIDE §7 |

## 18. References

- Toffolon, M. and Piccolroaz, S. (2015). A hybrid model for river water
  temperature as a function of air temperature and discharge. *Environmental
  Research Letters*, 10, 114011. https://doi.org/10.1088/1748-9326/10/11/114011
- Piccolroaz, S., Calamita, E., Majone, B., Gallice, A., Siviglia, A. and
  Toffolon, M. (2016). Prediction of river water temperature: a comparison
  between a new family of hybrid models and statistical approaches.
  *Hydrological Processes*, 30, 3901–3917.
- Storn, R. and Price, K. (1997). Differential evolution. *Journal of Global
  Optimization*, 11, 341–359.
- Byrd, R. H., Lu, P., Nocedal, J. and Zhu, C. (1995). A limited memory algorithm
  for bound constrained optimization. *SIAM Journal on Scientific Computing*, 16,
  1190–1208.
- Kennedy, J. and Eberhart, R. (1995). Particle swarm optimization. *Proceedings
  of ICNN'95*, 1942–1948.
- Nash, J. E. and Sutcliffe, J. V. (1970). River flow forecasting through
  conceptual models part I. *Journal of Hydrology*, 10, 282–290.
- Gupta, H. V., Kling, H., Yilmaz, K. K. and Martinez, G. F. (2009).
  Decomposition of the mean squared error and NSE performance criteria.
  *Journal of Hydrology*, 377, 80–91.
- ter Braak, C. J. F. (2006). A Markov chain Monte Carlo version of the genetic
  algorithm Differential Evolution: easy Bayesian computing for real parameter
  spaces. *Statistics and Computing*, 16, 239–249.
- Goodman, J. and Weare, J. (2010). Ensemble samplers with affine invariance.
  *Communications in Applied Mathematics and Computational Science*, 5, 65–80.
- Foreman-Mackey, D., Hogg, D. W., Lang, D. and Goodman, J. (2013). emcee: the
  MCMC hammer. *Publications of the Astronomical Society of the Pacific*, 125,
  306–312.
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A. and
  Rubin, D. B. (2013). *Bayesian Data Analysis*, 3rd edn. CRC Press (split-R̂).
- Glahn, H. R. and Lowry, D. A. (1972). The use of model output statistics
  (MOS) in objective weather forecasting. *Journal of Applied Meteorology*, 11,
  1203–1211.
- Vovk, V., Gammerman, A. and Shafer, G. (2005). *Algorithmic Learning in a
  Random World*. Springer, New York.
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J. and Wasserman, L. (2018).
  Distribution-free predictive inference for regression. *Journal of the
  American Statistical Association*, 113, 1094–1111.
- Romano, Y., Patterson, E. and Candès, E. (2019). Conformalized quantile
  regression. *Advances in Neural Information Processing Systems*, 32,
  3543–3553.
- Owen, A. B. (2007). The pigeonhole bootstrap. *The Annals of Applied
  Statistics* 1(2), 386–411. https://doi.org/10.1214/07-AOAS122
- DerSimonian, R. and Laird, N. (1986). Meta-analysis in clinical trials.
  *Controlled Clinical Trials* 7(3), 177–188.
  https://doi.org/10.1016/0197-2456(86)90046-2
- Higgins, J. P. T., Thompson, S. G. and Spiegelhalter, D. J. (2009). A
  re-evaluation of random-effects meta-analysis. *Journal of the Royal
  Statistical Society: Series A* 172(1), 137–159.
  https://doi.org/10.1111/j.1467-985X.2008.00552.x
- Oliveira, R. I., Orenstein, P., Ramos, T. and Romano, J. V. (2024). Split
  conformal prediction and non-exchangeable data. *Journal of Machine Learning
  Research*, 25(225), 1–38.
- Gneiting, T., Balabdaoui, F. and Raftery, A. E. (2007). Probabilistic
  forecasts, calibration and sharpness. *Journal of the Royal Statistical
  Society B*, 69, 243–268.
- Bayley, G. V. and Hammersley, J. M. (1946). The "effective" number of
  independent observations in an autocorrelated time series. *Supplement to the
  Journal of the Royal Statistical Society*, 8, 184–197.
- Poppick, A., Moyer, E. J. and Stein, M. L. (2017). Estimating trends in the
  global mean temperature record. *Advances in Statistical Climatology,
  Meteorology and Oceanography*, 3, 33–53.
- Evin, G., Thyer, M., Kavetski, D., McInerney, D. and Kuczera, G. (2014).
  Comparison of joint versus postprocessor approaches for hydrological
  uncertainty estimation accounting for error autocorrelation and
  heteroscedasticity. *Water Resources Research*, 50, 2350–2375.
- McInerney, D., Thyer, M., Kavetski, D., Laugesen, R., Tuteja, N. and
  Kuczera, G. (2020). Multi-temporal hydrological residual error modeling for
  seamless subseasonal streamflow forecasting. *Water Resources Research*, 56,
  e2019WR026979.
- Ribatet, M., Cooley, D. and Davison, A. C. (2012). Bayesian inference from
  composite likelihoods, with an application to spatial extremes. *Statistica
  Sinica*, 22, 813–845.
- Box, G. E. P., Jenkins, G. M., Reinsel, G. C. and Ljung, G. M. (2015). *Time
  Series Analysis: Forecasting and Control*, 5th edn. Wiley, Hoboken, NJ.
- Granger, C. W. J. (1980). Long memory relationships and the aggregation of
  dynamic models. *Journal of Econometrics*, 14(2), 227–238.
  https://doi.org/10.1016/0304-4076(80)90092-5
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary
  observations. *The Annals of Statistics*, 17(3), 1217–1241.
  https://doi.org/10.1214/aos/1176347265
- Stone, M. (1974). Cross-validatory choice and assessment of statistical
  predictions. *Journal of the Royal Statistical Society B*, 36, 111–147.
- Klemeš, V. (1986). Operational testing of hydrological simulation models.
  *Hydrological Sciences Journal*, 31, 13–24.
- Burman, P., Chow, E. and Nolan, D. (1994). A cross-validatory method for
  dependent data. *Biometrika*, 81, 351–358.
- Hastie, T., Tibshirani, R. and Friedman, J. (2009). *The Elements of
  Statistical Learning*, 2nd edn. Springer.
- Arlot, S. and Celisse, A. (2010). A survey of cross-validation procedures for
  model selection. *Statistics Surveys*, 4, 40–79.
- Coron, L., Andréassian, V., Perrin, C., Lerat, J., Vaze, J., Bourqui, M. and
  Hendrickx, F. (2012). Crash testing hydrological models in contrasted climate
  conditions: an experiment on 216 Australian catchments. *Water Resources
  Research*, 48, W05552.
- Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012). Leakage in data
  mining: formulation, detection, and avoidance. *ACM Transactions on Knowledge
  Discovery from Data*, 6(4), 15.
- Gutiérrez, J. M., Maraun, D., Widmann, M. and others (2019). An
  intercomparison of a large ensemble of statistical downscaling methods over
  Europe: results from the VALUE perfect predictor cross-validation experiment.
  *International Journal of Climatology*, 39, 3750–3785.
- Callahan, L. and Moore, R. D. (2025). Evaluation of the hybrid air2stream
  model for simulating daily stream temperature during extreme summer heat wave
  and autumn drought conditions. *Hydrological Processes*, 39(1), e70033.
  Data: Moore, R. D. and Callahan, L. (2024), Zenodo,
  https://doi.org/10.5281/zenodo.14502248.
