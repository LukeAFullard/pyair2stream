# How pyair2stream works

This is the technical reference. It describes every step pyair2stream takes to turn your
data into results, for anyone who has to check, explain or defend a result. It assumes
some familiarity with modelling, but not with statistics.

- To *run* the software, see the [User Guide](../USER_GUIDE.md).
- For a plain-language explanation of ranges and probabilities (§11–§13), see the
  [uncertainty guide](UNCERTAINTY.md).
- For the reasons behind the statistical choices, and the alternatives considered, see
  [ERROR_MODEL.md](ERROR_MODEL.md).
- For the evidence, see the [validation summary](../validation/README.md). "V" numbers
  below refer to its checks.

Section numbers are cited by the program's own messages. Differences from the original
Fortran are listed in §17.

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
12. [Parameter and prediction uncertainty
    (DE-MCMC)](#12-parameter-and-prediction-uncertainty-de-mcmc)
13. [Forward runs and scenario comparisons](#13-forward-runs-and-scenario-comparisons)
14. [Sensitivity analysis](#14-sensitivity-analysis)
15. [Automatic checks](#15-automatic-checks)
16. [Limitations and good practice](#16-limitations-and-good-practice)
17. [Differences from the Fortran original](#17-differences-from-the-fortran-original)
18. [References](#18-references)

---

## 1. What the model is

air2stream (Toffolon and Piccolroaz, 2015) predicts the **daily mean water temperature**
of a river from **daily mean air temperature** and, optionally, **daily mean
discharge**. It is a *hybrid* model: one equation shaped by the physics of a river's
heat budget, whose 3 to 8 parameters (`a1`–`a8`) are fitted to water temperatures
measured at your site.

A run has two stages, and optionally a third:

1. **Calibrate:** search for the parameters that make the simulation match the
   measurements best (§8).
2. **Simulate:** run the model with those parameters on the calibration period, on a
   validation period (§9), or on new inputs such as a scenario (§13).
3. **Quantify uncertainty** (optional): find the range of parameter sets consistent with
   the data and the size and persistence of the model's errors (§12); use them for
   ranges, probabilities and differences between scenarios (§13); and test them on years
   the model was not calibrated on (§11).

**The uncertainty methods at a glance**

| Method | Question it answers | How to run it | Result | § |
|---|---|---|---|---|
| DE-MCMC parameter intervals | How precisely do the data fix each parameter? | `run_mode: DE-MCMC` | `parameter_significance_*.csv`, `MCMC_chain_*.csv` | §12 |
| DE-MCMC band | What range of daily temperatures is plausible in the calibration period? | the same | `MCMC_envelopes_*.csv` | §12 |
| `FORWARD` intervals | The same for any other period or scenario; probabilities; differences | `run_mode: FORWARD` with `enable_prediction_intervals` | `Forward_Prediction_*` | §13 |
| Cross-validation scores | How well are years predicted that were not used for fitting? | `cross_validation.enabled: true` | `cv_results.csv`, `cv_error_by_fold.*` | §11 |
| Cross-validated coverage | Did intervals hold in those years? | the same | `cv_interval_coverage.*` | §11 |
| Check of yearly statistics | Did ranges of yearly peaks and counts hold? Is the model biased in them? | the same | `cv_yearly_statistics*.csv` | §11 |
| Correction of yearly statistics | What is the statistic once that bias is removed? | `scenario.correct_statistic` | your script | §13 |
| Range of a season's or a year's mean | What range does such a mean have, given how far off whole years are? | cross-validation, then `scenario.correct_mean` | `cv_long_means*.csv` | §13 |
| Conformal margins | How much wider must intervals be to hold at this site? | cross-validation, then `forward_options.conformal_margins` | `cv_conformal_margins.csv` | §13 |
| Jackknife parameter intervals | A second estimate of parameter uncertainty | cross-validation | `jackknife_*` rows of `cv_results.csv` | §11 |

One error size (σ) and one persistence (ρ), estimated from the errors of the best fit,
connect them all. They set the random error added to every simulated series, and ρ also
sets how much information the data are taken to carry (§12).

## 2. Input data

Each input file is a CSV with one row per calendar day and the columns `Date`, `T_air`
(°C), `T_water` (°C) and `Discharge`.

The same function (`pyair2stream.data_checks.check_table`) checks every file a run
reads, and the report of `analyze_timeseries` uses it too. A run stops at the first
error and names the file, column and line (line 1 is the header). Warnings are printed
and the run continues. Both the calibration and the validation file are checked before
any calibration starts. A cross-validation run does not use a validation file, and says
so.

**Dates**

- Every calendar day needs exactly one row, in order. A missing, repeated, blank or
  unreadable date is an error.
- A file may start on any day: the time of year is taken from each row's date.
- With `calendar: "noleap"` (365-day climate-model years), dates are real dates without
  29 February. A row dated 29 February is an error unless `drop_29_february: true`; the
  rows are then removed, with a warning that counts them.
- A 360-day calendar is refused. Its 30 February is not a real date, and relabelling its
  rows would shift the months against the seasons by about 5 days a year. Convert such
  files first (USER_GUIDE §5).

**Values**

- A missing value is a blank cell or `-999`. Text such as `n.a.` is an error.
- `T_water` may have gaps. Days without a measurement are simulated but not scored.
  Calibration and validation files need at least one measurement; a `FORWARD` file does
  not need the column.
- `T_air` and `Discharge` must be complete unless gap-tolerant mode is used (§10).
  Versions 3 and 5 do not use discharge, so for them the column may be absent or
  incomplete.
- Implausible values (`T_air` outside −60 to 60 °C, `T_water` outside −2 to 50 °C) give
  a warning and are not changed. They usually mean a missing-value code other than
  `-999`.

**Discharge**

- Versions 4 and 8 divide by a power of discharge, so zero is an error, unless
  `min_theta_floor` is set (§5) or a calibration or validation runs in gap-tolerant
  mode, which treats those days as gaps with a warning.
- Version 7 does not divide by discharge and simulates a zero-flow day, with a note.
- Negative discharge is an error for every version that uses discharge.

**Length**

- A calibration file needs at least 365 days, because the parameters of the yearly cycle
  cannot be fitted from part of a year.
- Validation and `FORWARD` files need at least 30 days. A shorter validation file is
  skipped with a warning; a shorter `FORWARD` file is an error. A file shorter than a
  year is used with a warning and a different warm-up (§3).
- Measured days that appear in both the calibration and the validation file give a
  warning.

## 3. The warm-up year

The simulated temperature on any day depends on the day before, so the simulation needs
a starting value. To make that value irrelevant, the first 365 rows of the record are
copied, with their time of year, and run **once before** the real record. The simulation
starts from the first day's measured water temperature (or 4 °C if there is none), runs
through the copied year, and continues into the record. The warm-up year is never scored
or written to output files.

**Files shorter than a year** (validation and `FORWARD` only) have no year to copy.
Their warm-up holds the first day's conditions for 365 days instead, so the simulation
starts at the temperature that balances them. This is approximate, because water lags
behind the air, but the error fades as exp(−B·t) (§6). The first `warmup_drop_days`
(default 15) are therefore not scored and are marked `warm_up = 1`. A warning says if
the calibrated model needs longer (3/B days). In a test on a 60-day piece of a synthetic
record, the simulation was within 0.05 °C of the full one after 15 days. For statistics
of a short scenario, leave the marked days out, or start the file at least 15 days
earlier.

Gap-tolerant mode handles starting values differently (§10).

## 4. Discharge scaling (Qmedia)

The model uses discharge only as the ratio

    θ = Discharge / Qmedia

where `Qmedia` is the mean discharge of the **calibration** record, unless you set it
yourself. Missing days are left out of the mean. Zero-flow days are included if the
model simulates them (version 7, or with `min_theta_floor`) and left out otherwise.

The fitted parameters only have meaning together with the `Qmedia` they were fitted
with. Therefore:

- validation uses the calibration's `Qmedia`;
- every calibration writes it to `calibration_metadata.json`;
- a `FORWARD` run must be given it. Recalculating it from new discharge data would
  rescale θ and cancel part or all of the change being studied;
- it must be positive.

## 5. The equation and model versions

The full (8-parameter) model is

    dTw/dt = [ a1 + a2·Ta − a3·Tw + θ·( a5 + a6·cos(2π(t − a7)) − a8·Tw ) ] / θ^a4

where `Tw` is water temperature, `Ta` air temperature, `t` the time of year as a
fraction (day of the year ÷ days in that year) and θ the scaled discharge (§4). In
words:

- `a1 + a2·Ta − a3·Tw` pulls the water towards a balance with the air;
- the terms multiplied by θ grow with discharge: a constant (`a5`), a yearly cycle of
  size `a6` and timing `a7` for effects air temperature does not capture, such as
  groundwater or snowmelt, and an extra pull towards balance (`a8`);
- dividing by θ^a4 represents how discharge changes the river's thermal inertia.

Simpler versions fix some parameters at zero:

| Version | Parameters used | Discharge | Seasonal term | Equation |
|:-:|---|:-:|:-:|---|
| 3 | a1, a2, a3 | no | no | `a1 + a2·Ta − a3·Tw` |
| 4 | a1–a4 | yes | no | `(a1 + a2·Ta − a3·Tw) / θ^a4` |
| 5 | a1, a2, a3, a6, a7 | no | yes | `a1 + a2·Ta − a3·Tw + a6·cos(2π(t − a7))` |
| 7 | all except a4 | yes | yes | full equation with θ^a4 = 1 |
| 8 | a1–a8 | yes | yes | full equation |

Parameters a version does not use are forced to zero everywhere, including in
`parameters_forward`.

If `min_theta_floor` is set, θ is raised to at least that value wherever it appears, so
that a zero-flow day does not make the equation undefined. Version 7 needs no floor:
without one it simulates a zero-flow day at θ = 0, where the discharge terms drop out.

## 6. Solving the equation

The equation is linear in water temperature. It can be written

    dTw/dt = A − B·Tw,   with B = (a3 + a8·θ) / θ^a4 for version 8

`B` is how fast the water returns to balance (per day), and A/B is the temperature at
which it is in balance. The equation is stepped forward one day at a time by one of five
methods (`integrator`):

| Integrator | Method | Stable |
|---|---|---|
| `CRN` (default) | Crank–Nicolson (semi-implicit, 2nd order) | for any B ≥ 0 |
| `EXP` | exponential, with A and B averaged over the two days of the step | for any B ≥ 0 |
| `RK4` | Runge–Kutta, 4th order | only while B < 2.785 |
| `RK2` | Heun (Runge–Kutta, 2nd order) | only while B < 2.0 |
| `EUL` | explicit Euler, Fortran variant (inputs of the next day) | only while B < 2.0 |

`CRN` is the method recommended by the original authors. `RK4`, `RK2` and `EUL`
reproduce the Fortran exactly and are mainly useful for that.

**Stability.** Because B depends on discharge, `RK4`, `RK2` and `EUL` can become
unstable on flows different from those of the calibration and then give wrong numbers
without any sign. Before a simulation with one of them, the package checks two things,
including zero-flow days that are simulated:

- the share of days with B above the method's limit;
- how much a small difference in temperature can grow over any stretch of days. One step
  multiplies a difference by a factor that follows from B (`step_amplification`); the
  growth over a stretch is the product of these factors (`largest_growth`).

§15 gives the limits. A negative B is physically impossible, because the water would
move away from balance; §7 explains how it can arise and the warning about it.

After every step, water temperature is kept at or above `Tice_cover` (default 0 °C), as
in the Fortran.

**Accuracy.** With one-day steps, no method follows the equation exactly when water
responds within a day. Compared with a fine-step solution on the Swiss rivers, `CRN`
differs by 0.04–0.10 °C (RMS), and `EUL` by 0.7–0.9 °C even where it is stable (V6).
This is not an error in the predictions, because the parameters are calibrated together
with the method and absorb its behaviour. It does mean that **parameters belong to the
method they were calibrated with**. Those published by Piccolroaz et al. (2016) are
`CRN` parameters; those of Toffolon and Piccolroaz (2015) are `RK4` parameters (V2,
V13). Calibrating with `EXP` instead of `CRN` changed the validation RMSE by less than
0.03 °C.

[Example 09](../examples/09_integrator_stability/README.md) derives the limits and shows
what happens beyond them.

## 7. Measuring the fit

**Scored days.** A day is scored if it has a measured water temperature and is not part
of a warm-up (§3, §10).

**Time resolution.** With `time_resolution: "1d"`, daily values are compared. With
`"Nw"` the record is cut into blocks of N weeks from its first day, and with `"1m"` into
calendar months. A block is used only if the share of its days with a scored measurement
is at least `prc` (default 1.0: every day). The share is of the block's full length, so
a month that the record covers only in part is not scored as a whole one. The simulated
value is averaged over the same days as the measured one.

*Weekly or monthly scoring needs care.* It cannot see what happens from one day to the
next. A parameter set whose daily simulation zigzags, for example with a negative `a3`,
can score as well as the true one. With the original authors' bounds, 7 of 30
weekly-scored calibrations on synthetic data ended on such a set; with the minimum of
`a2` and `a3` at 0, none did (V4, cases J and K). After every calibration and `FORWARD`
run, a warning appears if B (§6) is negative on any day, or if successive daily changes
of the simulation are correlated below −0.5 (sensible fits give about +0.5).

**Objective function** (`objective_function`), computed over the n scored values:

- **NSE** (Nash–Sutcliffe efficiency) = 1 − Σ(sim − obs)² / Σ(obs − mean obs)². 1 is
  perfect; 0 is no better than always predicting the mean.
- **KGE** (Kling–Gupta efficiency) = 1 − √[(r − 1)² + (α − 1)² + (β − 1)²], with r the
  correlation, α the ratio of standard deviations (sim/obs) and β the ratio of means
  (sim/obs). 1 is perfect.
- **RMS** = root-mean-square error in °C. Internally its negative is maximised.

**Other reported measures**, on the same values: N, NSE, R² (squared correlation), RMSE,
MAE, and

    AIC = n·ln(SSE/n) + 2(k+1)      BIC = n·ln(SSE/n) + (k+1)·ln(n)

with SSE the sum of squared errors and k the number of fitted parameters (the +1 is the
error variance). AIC and BIC assume independent errors, which model errors are not
(§16).

**Mean error by month and season** (`bias_by_month_*`, `cv_bias_by_month.*`). For each
month, season and the whole year:

1. The daily errors (simulated − measured) are averaged within each year, leaving out
   unscored warm-up days. A period counts in a year only if the record covers all of it
   and enough days have both values: 10 for a month, 30 for a season, 120 for a year.
   December is counted with January and February of the same year.
2. The bias is the mean of these yearly values. Its 95% interval is mean ± t₀.₉₇₅,ₙ₋₁ ·
   sd/√n over the n years (none with fewer than two).

Years, not days, are treated as independent, because errors can last a whole season. An
interval that excludes zero means a consistent bias.

## 8. Calibration

Parameters are searched within `parameter_bounds`, maximising the objective function
(§7).

- **`DE` (recommended).** Differential Evolution (SciPy's `best1bin` strategy, mutation
  0.5–1.0, crossover 0.7, Latin-hypercube start) with `n_particles` × 8 candidates for
  up to `n_run` generations. It stops earlier once the spread of the population's scores
  is below `tol` (0.001) times their mean. SciPy's own default, 0.01, is too loose here:
  it stopped some calibrations a third of the way through, on a worse fit. The best
  candidate is then refined by a local L-BFGS-B search within the bounds, and the
  refined result is kept only if it is better. Parameter sets whose simulation runs away
  get a large finite penalty. If the local search stops early, the run says so.
- **`PSO`.** Particle Swarm Optimisation as in the Fortran: `n_particles` particles,
  `n_run` iterations, inertia falling linearly from `wmax` to `wmin`, attraction weights
  `c1` and `c2`. A particle that reaches a bound stops there and is not scored in that
  iteration. The search stops once 90% of particles have converged.
- **`LATHYP`.** `n_run` Latin-hypercube samples of the bounds; the best is kept. This
  explores rather than optimises.

Every parameter set tried is written to `0_*.csv`. After the search, the model is run
again with the best parameters; if the score does not match, the run stops with an
error.

**Repeatability.** With `random_seed` set, every mode gives identical results on every
run. A `FORWARD` run's only random choice is the draw of parameter sets for its
intervals. It uses `forward_options.random_seed`, else `random_seed`. `summary.md`
states which seed decided the run.

## 9. Validation

If `paths.validation_data` is given, the calibrated parameters are run on that record,
with its own warm-up (§3) and the calibration's `Qmedia` (§4), and scored as in §7. This
shows how well the model predicts data it was not fitted to, which is the better guide
to its reliability.

## 10. Gap-tolerant mode

With `gap_tolerant: true`, `T_air` and `Discharge` may have gaps.

1. **Segments.** The record is split into runs of consecutive days with valid `T_air`
   and, for versions that use it, discharge (positive for versions 4 and 8 unless
   `min_theta_floor` is set). Segments shorter than `min_segment_days` (30) are dropped.
   Zero-flow days left out this way are reported. In a `FORWARD` run they are an error,
   because the scenario's results would silently leave them out.
2. **Start of a segment.** In a calibration or validation, each segment starts from the
   measured water temperature of its first day. If there is none, it starts from the
   average measured on that calendar date in the calibration record, interpolated where
   a date has no measurements. A `FORWARD` run starts each segment at the balance
   temperature A/B of its first day (§6), or at the air temperature if B is not
   positive. The start then needs no measurements and does not depend on conditions
   other than the scenario's own.
3. **Warm-up.** The first `warmup_drop_days` (15) of every segment are simulated but not
   scored, and marked `warm_up = 1`. A difference in the start value decays as exp(−∫B
   dt), so after 3/B days about 95% of it is gone. The program warns if the warm-up is
   shorter than this (using the median B). If it is longer, and a shorter one would
   score at least 30 more measurements and 5% more, it prints those settings.
4. There is no separate 365-day warm-up, and measurements inside a gap are not used.

`gaps_summary.txt` lists the segments and the number of measurements scored. Scattered
gaps can exclude much more data than their share: on the Dischmabach, removing 5% of
days at random left 781 of 2,197 measurements usable with the default settings.

[Example 05](../examples/05_gaps/README.md) tests this mode against filling the gaps, in
about 130 calibrations.

## 11. Cross-validation

With `cross_validation.enabled: true` and `run_mode` `DE`, `PSO` or `LATHYP`:

1. **Folds.** Years are calendar years, or water years starting in
   `water_year_start_month`. Every year is held out once (or blocks of
   `n_years_per_fold`), the first one included. A year the record covers only in part is
   used for calibration but not held out. Folds with fewer than `min_valid_obs` (10)
   measurements are skipped. `skip_first_year` and `min_train_years` can exclude first
   years from being held out.
2. **What is hidden.** The held-out year's water temperatures are hidden, including
   their copy in the warm-up year. Its air temperature and discharge are kept, because
   it is predicted from them. In gap-tolerant mode they are also hidden during
   calibration, so the year becomes a gap, and restored for the simulation that is
   scored.
3. **What is repeated in each fold.** `Qmedia` (unless set), the calibration, σ and ρ,
   and the day-of-year averages of gap-tolerant mode are recomputed without the held-out
   year. For versions 4, 7 and 8, set `Qmedia` so that every fold uses the same scaling.
4. **Scores** (`cv_results.csv`). NSE, KGE and RMSE on the held-out days only, always of
   daily values, for each fold, then their mean and standard deviation, and "pooled"
   scores over all held-out days. `cv_bias_by_month.*` gives the mean error by month
   over the held-out days. `cv_parameters_by_fold.*` draws each fold's parameters as a
   difference from their mean, in %; a parameter whose interval includes zero is listed,
   not drawn.
5. **Check of yearly statistics** (`cv_yearly_statistics*.csv`). For each held-out year,
   1,000 series are made from the fold's simulation plus random errors with the fold's
   own σ and ρ. In each series and in the measurements, over the measured days, the
   program computes the highest daily mean, the highest 7-day moving mean and the number
   of days above `threshold`. A year counts if at least 80% of its `season_months` was
   measured. The files give:
   - the predicted percentiles;
   - the share of series below the measured value (the *probability integral transform*,
     PIT);
   - the **deviation**: measured value minus predicted median;
   - in the summary, the share of years inside each range, the share expected by chance
     (95% binomial range), and the mean deviation with its 95% interval.

   Set `threshold` and `season_months` to those of your question. Their defaults (the
   90th percentile of the measured temperatures and the four warmest months) are taken
   from the held-out measurements themselves. That changes no prediction, but a question
   fixed in advance is easier to defend.
6. **Coverage** (`cv_interval_coverage.csv`): the share of held-out days, and of 7-day
   moving means, inside the central 50%, 80%, 90% and 95% ranges and at
   `prediction_interval`.
7. **Season and yearly means** (`cv_long_means*.csv`). The same simulations and
   measurements give the mean of each held-out season (`season_months`) and year, over the
   measured days, if at least 80% of its days were measured. The files give the range of
   the simulations, the deviation (measured minus median), and the range that
   [`correct_mean`](#the-mean-of-a-season-or-a-year) gives from the other folds'
   deviations, with the share of years inside each.
8. **Conformal margins** (`cv_conformal_margins.csv`): see
   [§13](#widening-intervals-conformal-margins). `cv_interval_coverage.*` also draws the
   coverage with and without them. It shows no band for chance, because the days of a
   year are not independent.

Each fold has a single parameter set, so parameter uncertainty is not included, and
these ranges are slightly narrower than a `FORWARD` run's. A cross-validation run does
not also produce a final calibration.

**Limits.** Cross-validation uses measured inputs, so it does not test errors in
projected or borrowed ones. It calibrates on later as well as earlier years. For
predictions of the future, also test on your latest years: in V12, calibrating on
earlier years only was as accurate, but its 90% intervals held on 87.1% of days instead
of 89.6%. [ERROR_MODEL.md §9](ERROR_MODEL.md#9-the-design-of-the-cross-validation) gives
the reasons for this design and the tests of alternatives.

### Jackknife parameter intervals

With θᵢ the parameters fitted without block i (m folds), θ̄ their mean, and n the number
of whole years (or groups of years) in the record:

    SE² = (n − 1)² / [n · (m − 1)] · Σᵢ (θᵢ − θ̄)²
    interval = θ̄ ± t_(1+L)/2,m−1 · SE

with L the level `parameter_interval` as a fraction (0.90 by default). When every block
is held out (m = n), this is the standard delete-one-block jackknife, SE² = (n − 1)/n ·
Σᵢ (θᵢ − θ̄)². The rows are `jackknife_se`, `jackknife_90_lower` and
`jackknife_90_upper`.

- **The row `std` is not an uncertainty.** It is the spread between folds, which share
  most of their data. In V4 it contained the true values only 40–55% of the time; the
  jackknife intervals did so 83–95% of the time.
- **`a7` is a time of year,** so 0.99 and 0.01 are a week apart. Its fold values are
  first moved to the same side of New Year. Its interval can run past 0 or 1 (0.95 to
  1.04 is mid-December to mid-January) and is at most a year wide.
- **For poorly fixed parameters the intervals depend on the random seed.** Repeat the
  run with a second one.

## 12. Parameter and prediction uncertainty (DE-MCMC)

`run_mode: DE-MCMC` first calibrates with `DE` (§8) and then samples parameter sets by
Markov chain Monte Carlo (MCMC). It needs `objective_function` NSE or RMS. Both are
least squares, so the best fit is also the most likely value below. A KGE fit is a
different point, and is refused.

**Step 1: prior.** Every value inside the bounds is equally plausible beforehand, and
values outside are impossible. Results therefore depend on the bounds.

**Step 2: likelihood** (how well a parameter set explains the data), on the scored
values (§7), assuming normally distributed errors of constant size. The default is

    log L = −(n_eff/2)·ln(SSE/n),   n_eff = n/F,   F = 1 + (2/n)·Σ_{i<j} ρ^|tᵢ − tⱼ|

where ρ is the persistence of the daily errors and tᵢ the scored days. Persistent errors
carry less information than independent ones, so n days count as only n_eff. For
complete daily data, n_eff is close to n(1 − ρ)/(1 + ρ). For sparse measurements it is
closer to n. The best value is the least-squares fit, and the spread is widened to allow
for persistence.

Two alternatives exist, neither recommended ([ERROR_MODEL.md
§7](ERROR_MODEL.md#7-the-choice-of-likelihood)):

- `likelihood: "exact"`, the exact AR(1) density. The first scored error enters as
  e₀·√(1−ρ²), and each later one, d days after the one before, as (eₜ −
  ρ^d·eₜ₋d)·√[(1−ρ²)/(1−ρ^2d)]. Then log L = −(n/2)·ln(SSE of these/n) + Σ ln(scale
  factors).
- `noise_model: "iid"`, which treats every day's error as independent: log L =
  −(n/2)·ln(SSE/n).

*Weekly or monthly scoring.* Block means are much less related to each other than days
are. F then uses the correlations of block means: blocks k apart have correlation
r_b·ρ^(m(k−1)), with m the days in a block and r_b the correlation of adjacent blocks
(the function g_m in [ERROR_MODEL.md §3](ERROR_MODEL.md#3-how-ρ-is-estimated)). Using
the daily n_eff instead would make the intervals 1.6–4.4 times too wide for ρ =
0.5–0.95. The exact likelihood treats blocks as independent, with a warning.

The size of the errors is replaced by its best estimate in each likelihood. This gives
the same result as treating it as unknown with the standard non-informative prior (∝
1/σ) and averaging over it.

**Step 3: sampling.** `mcmc_walkers` (32) chains start close to the best fit (spread
0.1% of each bound range) and advance together using `emcee`'s ensemble sampler with the
differential-evolution move (ter Braak, 2006), which suits strongly related parameters.

**Step 4: convergence.** The sampler runs in blocks of 1,000 steps, at least 2,000,
until both conditions hold for every parameter, or `mcmc_steps` (20,000) is reached:

- the steps after burn-in are at least 50 times the longest autocorrelation time (the
  number of steps needed for a new independent sample);
- split-R̂, which compares walkers and halves of the run, is below 1.01.

Burn-in is the larger of 30% of the steps and 5 autocorrelation times (or
`burnin_fraction`). After it, every k-th step is kept, with k half the shortest
autocorrelation time. A chain that has not converged stops the run with an error
(`strict_convergence: true`); with `false`, every output is marked as not converged.

**Step 5: prediction band.** Up to 1,000 parameter sets are drawn from the chain. Each
is run, and a random error series is added, with that set's daily root-mean-square error
as its size: independent (`iid`) or persistent with ρ (`ar1`). Each series is kept at or
above `Tice_cover`. The band is the range between the matching percentiles on each day.
The program reports the **coverage**, the share of measured days inside it. This band is
for the calibration period; for any other period, use a `FORWARD` run (§13).

**Step 6: divergent draws.** A draw whose simulation is not finite, exceeds
`max_plausible_twat` or, with `RK4`, `RK2` or `EUL`, is unstable (§6), is excluded and
reported. If more than `max_divergent_fraction` (10%) diverge, the run stops.

**Outputs**

| File | Contents |
|---|---|
| `MCMC_chain_*.csv` | the parameter sets kept after burn-in |
| `MCMC_chain_*_meta.json` | σ, ρ, the settings the parameters were fitted with, diagnostics, coverage, excluded draws |
| `MCMC_envelopes_*.csv` | the daily band and median |
| `MCMC_ensemble_*.npz` | every simulated series (`save_ensemble: true`) |
| `parameter_significance_*.csv` | mean, standard deviation, central interval at `parameter_interval`, and `Significantly_Diff_From_Zero` |

`Significantly_Diff_From_Zero` says whether zero lies outside the central 95% interval,
whatever the level of the reported one. It is the Bayesian counterpart of a test at the
5% level, not a p-value. Read it only where zero means "no effect" (`a2`, `a4`, `a8`).
It is blank for `a7`, for parameters that are unused or fixed, and for parameters whose
bounds do not extend to both sides of zero (`a5` and `a6` with the usual bounds),
because the answer would then not depend on the data.

**What the validation shows**

- On synthetic data, 90% bands contained 89–91% of new daily values for versions 5 and 8
  with every likelihood, and coverage was within 1.5 points at every level from 50% to
  99%. With the default likelihood, 90% parameter intervals contained the true values
  93–98% of the time (V4).
- On three Swiss rivers in later years, 90% bands contained 84.8–90.0% of daily values
  and 87–93% of 7-day means (V5).
- With the default likelihood, the centre of the band stayed within 0.01 °C of the best
  fit's (V5).
- On rivers that played no part in developing the error model, 90% bands contained 87%
  (British Columbia, V18) and 91% (north-eastern United States, V20) of days in later
  years.

### Error persistence: how it is estimated, and why the weekly scale

The error model has one persistence parameter, ρ, estimated once from the daily errors
of the best fit:

- **Daily estimate:** the correlation of consecutive days' errors. It needs at least 30
  pairs; with fewer, ρ = 0, with a warning.
- **Weekly estimate** (the default, `rho_timescale: "weekly"`): the ρ for which an AR(1)
  process would show the measured correlation between the mean errors of consecutive
  7-day windows. The larger of the two estimates is used. It needs at least 140 pairs of
  complete windows; with fewer, the daily estimate is used, with a warning.

ρ is limited to 0–0.99. On the Swiss rivers the daily estimate is 0.70–0.86 and the
weekly one 0.86–0.95.

Real errors have a fast part that fades in a day or two and a slow part that lasts
weeks. The daily estimate sees only the fast part, and ranges for periods beyond about
two weeks are then too narrow. The weekly estimate keeps the slow part. For a single day
the two give the same range.

The `_meta.json` files record `rho`, `rho_measured`, `rho_timescale`, `rho_likelihood`,
`scoring_block_days` and `likelihood_variance_factor` (F). `rho_measured: false` means
that ρ fell back to 0; parameter ranges and all ranges longer than a day are then too
narrow.

**[ERROR_MODEL.md](ERROR_MODEL.md) gives the formulas, the reasons, the evidence and
answers to likely criticisms.**

## 13. Forward runs and scenario comparisons

`run_mode: FORWARD` runs the model with known parameters on any input file, without
calibrating. Given `paths.calibration_metadata`, it takes `Qmedia` and the parameters
from the calibration (unless `parameters_forward` is given) and:

- refuses a different model version, integrator, `Tice_cover`, `min_theta_floor` (for
  versions that use discharge) or `Qmedia`;
- warns if any day has θ outside the range seen in calibration, with the number of days,
  the first one, the extremes, and the number of zero-flow days;
- warns if the run goes more than 5 calendar years past the calibration's last measured
  water temperature (`last_measured_day` in the file). The 5 years come from an exploratory
  look at 77 Swiss rivers ([report](../validation/reports/CAMELS_CH_LATER_YEARS.md)).

If the file has measured water temperatures, the fit is reported as in §7.

### Prediction intervals

With `forward_options.enable_prediction_intervals: true`, `n_samples` (1,000) parameter
sets are drawn from a DE-MCMC chain without replacement, each is run, and a random error
series is added. Each series is kept at or above `Tice_cover`.

| Quantity | Taken from |
|---|---|
| error model (`ar1` or `iid`) | the chain's `_meta.json`, unless the run's settings name another |
| σ | `forward_options.residual_sigma`, else the daily root-mean-square error of the calibration's best fit, from `_meta.json`; the same for every draw |
| ρ | `uncertainty_options.ar1_rho`, else `_meta.json`, else this run's own errors |

A value set in the run's settings instead of the chain's is reported as a note. The
interval therefore normally does not depend on the measurements it is checked against.
The uncertainty of σ and ρ themselves is not added.

The run refuses a chain fitted with another model version, integrator, `Qmedia` (by more
than 0.1%), `Tice_cover` or `min_theta_floor`. If the chain file does not exist, it
warns and gives no intervals.

### Probability that a limit was exceeded

With `save_ensemble: true`, every simulated series is kept.

1. In each series, compute the quantity the limit is defined on:
   - `scenario.year_statistics`: each year's highest daily mean, highest 7-day moving
     mean (the day and the six before it) and number of days above a threshold. Years
     the dates cover only in part are left out, with a warning, unless
     `partial_years="keep"`.
   - `scenario.aggregate`: means, sums or maxima of consecutive fixed periods. A period
     counts only if every day has a simulated value (`min_days=N` relaxes this;
     `return_periods=True` also returns the labels).
   - `scenario.exceedance`: days above a threshold, optionally only in runs of at least
     k days. Days not simulated are not counted as above, with a warning.
2. The probability is the share of series in which the quantity exceeds the limit. With
   1,000 series its sampling error is at most ±0.03 (95%).
3. A range for the quantity is given by the matching percentiles across the series.

Never compute such a quantity from the daily band: the upper edge of the daily band is
not the upper edge of a weekly mean or a yearly peak.

### Checking and correcting yearly statistics

The model's error on the hottest days is not always its typical error. In years not used
for calibration, the simulated yearly peak was on average 0.6–0.8 °C too high on the
Mentue (version 8), up to 0.9 °C too high on the Rhône and 0.5 °C too low on the
Dischmabach (version 5; V11). For a yearly statistic:

1. Run a cross-validation (§11) with the `threshold` and season of the question.
2. Correct every simulated value with `scenario.correct_statistic(values, deviations)`,
   using that statistic's deviations from `cv_yearly_statistics.csv`. Each value is
   shifted by the mean deviation plus a random draw of its uncertainty: its standard
   error times a Student t variable with n − 1 degrees of freedom, for n held-out years
   (at least 3). For counts of days, give `lower=0`: corrected values below zero are set
   to 0.
3. Compute the probability and range from the corrected values, and report the check
   with them.

This is a bias correction estimated from years not predicted, as in model output
statistics (Glahn and Lowry, 1972). It assumes that the bias is the same in the years
predicted as in those held out. It is always applied, so that the procedure does not
depend on the result.

*Evidence.* Where the model is exactly right (synthetic data), stated probabilities came
true as often as stated, and 90% ranges held in 86–94% of cases (V9 A). On three Swiss
rivers, 90% ranges held in 73–92% of held-out years before the correction and 85–94%
after it, within what chance allows (V11). Used as recommended on later years, corrected
90% ranges held in 73–93% of 15 river-years, and the Brier skill score rose from
−0.03–0.42 to 0.11–0.51 (V9 B and C). The highest daily mean remained the hardest to
predict. On the Rhône, version 5 predicts almost the same peak every year; the
correction removes its bias, but not its inability to follow the years.

On 77 further Swiss rivers (CAMELS-CH), corrected 90% ranges held for the yearly peaks in
88–91% of held-out and later years. For days above the threshold they held in 85% of
held-out and 76% of later years. Taking the spread of these counts from the held-out years,
as for season means below, was tested there with criteria fixed in advance and rejected: it
held in 90% and 75%, and its interval score in held-out years was slightly worse
([report](../validation/reports/CAMELS_CH_DAY_COUNTS.md)).

### The mean of a season or a year

The error model's correlation dies out within weeks, but real errors also shift from one
year to the next. The mean of a long period therefore varies more than the simulations
allow (V18 and V20, part C), and its range must not be taken from them. For the mean of a
season or a year:

1. `scenario.season_means` gives the mean of each year's season (`months`) or whole year in
   every simulation.
2. Run a cross-validation with the same `season_months`. `cv_long_means.csv` holds the
   deviations d₁ … dₙ of the held-out years (measured mean minus the simulations' median).
3. `scenario.held_out_range` gives the central L% range

       m + d̄ ± t(L, n − 1) · s_d · √(1 + 1/n)

   where m is the median of the simulations for the year predicted, d̄ and s_d are the mean
   and standard deviation of the deviations, and t is the Student t quantile with n − 1
   degrees of freedom. `scenario.correct_mean` draws values from the same distribution, for
   probabilities of exceeding a limit. At least 3 held-out years are needed.

This is the textbook prediction interval for one more value of a normal sample. If the
deviations are normal and years are exchangeable, it holds exactly as often as stated for
any n, which a conformal margin cannot do with one value per year. The simulations'
spread is not used: the held-out errors already contain the model's errors, the
year-to-year shifts and the uncertainty of the parameters. It does not allow for more
uncertain parameters under conditions unlike those of calibration.

*Evidence.* The mean error of a held-out year was more than two standard deviations of the
error model in 43 of 160 years in British Columbia (V18) and 31 of 260 in the
north-eastern United States (V20), where about 5% would be expected. The corrected range is
tested on rivers of all three regions, with criteria fixed before the check was run (V21):

| 90% range contained the measured mean | Season, as simulated | Season, corrected | Year, as simulated | Year, corrected |
|---|---|---|---|---|
| held-out years (397–419 river-years) | 79% | 90% | 74% | 90% |
| later years (134–140 river-years) | 87% | 96% | 84% | 96% |

V21 misses its criterion (85–95%) by less than one point: in later years the corrected
ranges were slightly too wide (95.7% and 95.5%). The method was not adjusted afterwards.
The corrected ranges are 1.6–1.8 times as wide as those of the simulations. The figures as
simulated leave out parameter uncertainty, which would raise them slightly.

On 77 further Swiss rivers (CAMELS-CH), reported but not judged, the corrected 90% ranges
held in 89% (season) and 90% (year) of held-out years, but in 84% and 85% of later years.
Years are then not exchangeable: these rivers warmed more than the model predicts from air
temperature and flow, and coverage fell with the time since calibration (season: 88–89% of
the first five years, 71–80% after them;
[report](../validation/reports/CAMELS_CH_LATER_YEARS.md)).

### Widening intervals: conformal margins

Where intervals held less often than stated in cross-validation, they can be widened by
how far the held-out measurements fell outside them. This is split conformal prediction
applied to an existing interval (Romano et al., 2019).

1. **Score.** Each measured held-out value y, with central range [lower, upper] in its
   fold's simulations, gets s = max(lower − y, y − upper): how far it lay outside
   (negative if inside).
2. **Margin.** The margin at level L is the L% quantile of the scores, with every
   held-out year given the same total weight. Margins are given for days and for 7-day
   and 30-day moving means, at 50%, 80%, 90%, 95% and `prediction_interval`. At least 3
   held-out years are needed.
3. **Use.** The widened interval is [lower − margin, upper + margin], never below
   `Tice_cover`. A negative margin narrows it. A `FORWARD` run with
   `forward_options.conformal_margins` adds the widened daily interval to its envelope
   file and records the margin and the file's SHA-256. For 7-day or 30-day means, use
   `scenario.conformal_range(means, L, scenario.conformal_margin(path, L,
   window_days))`.
4. **Check.** The column `inside_after` judges each held-out year with a margin made
   from the other years only. Quote it with the margin.

The run refuses margins made with another model version, error model or ρ time scale, or
combined with a σ or ρ set by hand. The margins do not apply to scenario differences or
yearly statistics.

*Evidence.* On rivers that played no part in developing the method, 90% intervals with
margins held on 90.7% of days in British Columbia (86.9% without; V19) and 91.9% in the
north-eastern United States (90.8% without; V20). [ERROR_MODEL.md
§10](ERROR_MODEL.md#10-when-the-conformal-margins-are-valid) explains when the method is
valid.

### Comparing two scenarios

Run `FORWARD` once per scenario from the same chain with `save_ensemble: true`. In the
second run, set `forward_options.reuse_sample_indices_from` to the first run's
`_meta.json`, so that both use the same parameter sets in the same order.
`scenario.paired_difference_from_files()` checks this, and that both used the same error
model, σ and ρ, and then subtracts draw by draw.

The random error added to a draw comes from a seed fixed by the chain's content and the
draw's row in it. Both runs therefore add the same error to the same draw on the same
day, and it cancels. What remains is the parameter uncertainty of the *effect*, assuming
that the model's error on a given day would be the same in both scenarios. The paired
difference equals the exact effect where that is known (V8).

Two cases where the cancellation is not exact:

- days on which a series is raised to the ice floor `Tice_cover` in one run but not the
  other: the difference is then smaller than the simulated effect;
- the first days of a segment in gap-tolerant mode, because each run starts at its own
  balance temperature (§10). Leave out the days marked `warm_up = 1`.

## 14. Sensitivity analysis

With `sensitivity_analysis: true`, each used parameter is moved up and down by p% (each
value in `sensitivity_perturbations`) of its calibrated value
(`sensitivity_perturbation_mode: "value"`) or of its bound range (`"range"`), within the
bounds, one at a time. The index is the mean absolute change in simulated water
temperature over scored days, divided by the relative size of the change: °C per 100%
change of the parameter, or per bound range. It is valid only near the calibrated values
and ignores interactions. Rows are marked `Bounded` when a bound made the change
one-sided.

## 15. Automatic checks

| Check | When | Effect |
|---|---|---|
| **Settings** | | |
| Invalid version, run mode, integrator, objective, time resolution, `prc` or bounds; DE-MCMC with KGE (§12) | loading the settings | error |
| The output folder already holds files from earlier runs | start of a run | warning |
| **Input files** (§2) | | |
| Missing, repeated, unordered or unreadable dates; text values; missing columns; incomplete `T_air` or `Discharge`; no `T_water` measurements; 29 February in a `noleap` file | loading each file | error |
| Calibration file shorter than 365 days; `FORWARD` file shorter than 30 days | loading each file | error |
| Validation file shorter than 30 days (skipped); any validation or `FORWARD` file shorter than a year | loading each file | warning |
| Implausible temperatures; validation days that are also calibration days; 29 February rows removed | loading each file | warning |
| A run more than 5 calendar years past the calibration's last measured water temperature (§13) | `FORWARD` runs given `paths.calibration_metadata` | warning |
| **Discharge** (§2, §4, §5; versions that use it) | | |
| Negative discharge; `Qmedia` zero or negative | loading each file | error |
| Zero discharge, versions 4 and 8 | loading each file | error; with `min_theta_floor`, a warning; in gap-tolerant mode, a warning (error in a `FORWARD` run) |
| Zero discharge, version 7 | loading each file | note |
| Discharge outside the calibrated range | `FORWARD` runs given `paths.calibration_metadata` | warning |
| **Simulation** | | |
| `RK4`, `RK2` or `EUL` above the stability limit (§6) | before each simulation | warning; error if on more than 10% of days (`stability_error_fraction`), or if a difference can grow more than 100 times (`stability_max_growth`) |
| Simulated temperature not finite or above `max_plausible_twat` (60 °C) | after each simulation | error |
| Negative B, or a daily simulation that zigzags (§7) | after calibration, before MCMC sampling, `FORWARD` runs | warning |
| Unscored start too short for the model to settle (§3, §10) | gap-tolerant runs; files shorter than a year | warning |
| Recomputed score does not match the calibration's | after calibration | error |
| **Uncertainty** (§12, §13) | | |
| MCMC not converged | DE-MCMC | error (warning with `strict_convergence: false`, or when a `FORWARD` run uses such a chain) |
| Too many divergent draws | DE-MCMC, `FORWARD` intervals | error above 10% (`max_divergent_fraction`), otherwise reported |
| ρ at its limit of 0.99, or not measurable; exact likelihood with weekly or monthly scoring | DE-MCMC | warning |
| Chain or calibration made with another model version, integrator, `Qmedia`, `Tice_cover` or `min_theta_floor` | `FORWARD` runs | error |
| Margins made with other settings; two scenarios that are not paired | using them | error |

## 16. Limitations and good practice

**What the model can and cannot say**

- **Daily means only.** It cannot predict daily maxima, minima or shorter peaks. A
  criterion defined on those needs a separate, justified relationship.
- **It is specific to your site and period.** It assumes the river behaves in the same
  way in the years predicted: no new dam, effluent, abstraction pattern or loss of
  shading.
- **Conditions outside the calibration are extrapolation.** Calibrating on the coolest
  or highest-flow third of the years and predicting the warmest or lowest-flow third
  cost at most 0.07 °C of RMSE compared with calibrating on the middle third (V10). A
  single extreme period can still be missed: in the Mentue's 2003 heatwave, the model
  calibrated on the three coolest summers put August's highest daily temperature 1.9 °C
  too high.
- **Inputs are taken as exact.** Errors in air temperature or discharge are not part of
  the uncertainty. Assess them separately, for example by running several versions of
  the inputs.

**Calibrating**

- **Choose a version that suits the river.** Where discharge drives summer temperature
  (the Rhône here), versions 3 and 5 did hardly better than simple alternatives (V5, V9,
  V10), and on the hottest days version 5's 90% intervals held on only 83–84% of days,
  against 91% for version 8 (V14). Compare versions on years not used for calibration,
  and prefer the simplest that predicts well.
- **Different parameter sets can fit equally well** (equifinality), especially for
  versions 7 and 8. Do not interpret single parameters too literally. A parameter at a
  bound suggests that the bound is too narrow.
- **Record length.** Three years of data predicted later years with an RMSE at most
  0.034 °C (median) above that of the whole record of 7–21 years. Single years cost
  0.04–0.06 °C as a median and up to 0.18 °C (V16, version 8).
- **Compared with regression.** Version 8's daily RMSE in held-out years was below that
  of the best of four regressions on air temperature on 23 of 26 rivers (medians 0.74
  against 0.89 °C in Switzerland, 0.96 against 1.17 °C in British Columbia). For yearly
  peaks, the hottest 10% of days and the 2021 heat dome it was better on 13, 16 and 14
  of 23 British Columbia rivers, and for yearly peaks on 1 of 3 Swiss rivers. Version 5
  beat the best regression on 18 of 26 rivers (V17).
- **Metrics.** KGE's ratio of means is unstable when the mean water temperature is near
  0 °C. AIC and BIC assume independent errors and so favour complex versions.
  Gap-tolerant scores are not comparable with complete-record scores.

**Uncertainty**

- **Intervals for new years are slightly too narrow,** because σ is measured on the
  calibration years and errors are usually somewhat larger in others. In British
  Columbia, 90% intervals held on 87% of days and 85% of 30-day means in later years
  (V18). Check coverage at your site by cross-validation, and widen the intervals (§13)
  where needed.
- **Check coverage in the season of your limit.** The error model assumes normally
  distributed errors of the same size all year. On the Swiss rivers, 90% intervals held
  on 83–98% of summer days (V5). Look at the residual plots too.
- **Multi-day quantities** need `noise_model: "ar1"` and must be computed in each saved
  simulation.
- **Yearly statistics need the cross-validated correction** (§13), and at least about 5
  held-out years to check it. The highest daily mean is the least reliable: its
  corrected 90% ranges held in 85% of held-out years in V11 and 73% of later river-years
  in V9 C (version 8).
- **Choose the level knowing its record.** Daily intervals held from 50% to 95% over
  many held-out years, but 99% intervals missed about twice as many days as they should
  (98.0–98.2% held, V11). In later years, 95% intervals held on 91–95% and 99% intervals
  on 95–99.5% of days (V5).
- **Scenario differences** cover parameter uncertainty only (§13).
- **Unconverged MCMC results are not valid.**

**Keep a record** of the settings file with `random_seed`, the pyair2stream version or
commit (`git rev-parse HEAD`), the package versions (`pip freeze`), and the output
folder.

**Evidence.** [validation/README.md](../validation/README.md) summarises the 21 checks,
including the five (V5, V9, V10, V14 and V18) that do not meet all their criteria.
Errors found in published studies are documented in
[PUBLISHED_RESULTS.md](PUBLISHED_RESULTS.md).

## 17. Differences from the Fortran original

These are deliberate, and each is covered by tests.

**Changed behaviour**

- **Default integrator:** `CRN`, as suggested in the Fortran's example input. `RK4`,
  `RK2` and `EUL` match the Fortran exactly.
- **Default optimiser:** `DE` with a local search. `PSO` and `LATHYP` are kept.
- **`PSO`:** the first global best is the best initial particle. (The Fortran looks it
  up in an array that is still all zero, so it always takes the first particle.) Failed
  evaluations are ignored. The early-stop test uses a tolerance of 1e-4; the Fortran's
  test can never be met, so it always runs to the end.
- **`Qmedia`** stays at the calibration value for validation and `FORWARD` runs instead
  of being recalculated from each file. It leaves out zero-flow days that the model does
  not simulate.
- **Time of year** comes from each row's date, so a record may start on any day. The
  Fortran counts rows and does not check that a record starts on 1 January. A published
  calibration whose record started on 1 November was run with its seasonal cycle ten
  months out of phase ([PUBLISHED_RESULTS.md](PUBLISHED_RESULTS.md)).
- **Checks:** missing or implausible values, zero discharge, unused parameters,
  instability and divergence are reported (§15). The Fortran runs on silently.
- **Weekly and monthly scoring:** an out-of-range index in the last, partial week is
  avoided. Monthly scoring accepts only `1m` (the Fortran ignores the number of months).
  A period without measurements is never scored (with `prc` 0 the Fortran divides by
  zero). `prc` applies to a month's calendar length, so a month the record covers only
  in part is not scored as a whole one; results differ only for records that start or
  end part-way through a month.
- **`0_*.csv`** records every parameter set tried; the Fortran's `mineff_index` filter
  is not applied.

**Added features**

| Feature | Question it answers | § |
|---|---|---|
| `EXP` integrator | Is the result an artefact of the numerical method? | §6 |
| Stability check | Can an `RK4`, `RK2` or `EUL` run be trusted? | §6, §15 |
| Input and run checks | Are the inputs and results physically plausible? | §2, §15 |
| Gap-tolerant mode | Can a record with missing air temperature or discharge be used? | §10 |
| Any start date, 365-day calendars, zero discharge | Can climate-model output, or a river that dries up, be modelled? | §2, §4, §5 |
| Leave-one-year-out cross-validation | How well are years predicted that were not used for fitting? | §11 |
| Jackknife parameter intervals | How much do the parameters depend on the years used? | §11 |
| DE-MCMC with a persistent error model | How precisely do the data fix each parameter, and what range of temperature is plausible? | §12 |
| `FORWARD` prediction intervals | What range is expected in another period or scenario? | §13 |
| Cross-validated coverage | Did the intervals hold as often as stated? | §11 |
| Conformal margins (optional) | How much wider must they be here to hold as stated? | §13 |
| Exceedance probabilities | How likely is it that a limit was exceeded? | §13 |
| Correction of yearly statistics | Is the model biased in yearly peaks and counts, and by how much? | §11, §13 |
| Paired scenario comparisons | How much does a change in flow or climate change water temperature? | §13 |
| Sensitivity analysis | Which parameters does the fit depend on most? | §14 |
| Filled series | What was the temperature on days without a measurement? | USER_GUIDE §8 |
| Records of each run | Can the run be repeated and audited? | §8, §13 |
| Python interface and figures | Can the steps be scripted and the results inspected? | USER_GUIDE §7 |

## 18. References

These cover this document, [UNCERTAINTY.md](UNCERTAINTY.md) and
[ERROR_MODEL.md](ERROR_MODEL.md).

- Arlot, S. and Celisse, A. (2010). A survey of cross-validation procedures for model
  selection. *Statistics Surveys*, 4, 40–79.
- Bayley, G. V. and Hammersley, J. M. (1946). The "effective" number of independent
  observations in an autocorrelated time series. *Supplement to the Journal of the Royal
  Statistical Society*, 8, 184–197.
- Beven, K. (2006). A manifesto for the equifinality thesis. *Journal of Hydrology*,
  320, 18–36.
- Box, G. E. P., Jenkins, G. M., Reinsel, G. C. and Ljung, G. M. (2015). *Time Series
  Analysis: Forecasting and Control*, 5th edn. Wiley, Hoboken, NJ.
- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability.
  *Monthly Weather Review*, 78, 1–3.
- Burman, P., Chow, E. and Nolan, D. (1994). A cross-validatory method for dependent
  data. *Biometrika*, 81, 351–358.
- Byrd, R. H., Lu, P., Nocedal, J. and Zhu, C. (1995). A limited memory algorithm for
  bound constrained optimization. *SIAM Journal on Scientific Computing*, 16, 1190–1208.
- Callahan, L. and Moore, R. D. (2025). Evaluation of the hybrid air2stream model for
  simulating daily stream temperature during extreme summer heat wave and autumn drought
  conditions. *Hydrological Processes*, 39(1), e70033. Data: Moore, R. D. and Callahan,
  L. (2024), Zenodo, https://doi.org/10.5281/zenodo.14502248.
- Coron, L., Andréassian, V., Perrin, C., Lerat, J., Vaze, J., Bourqui, M. and
  Hendrickx, F. (2012). Crash testing hydrological models in contrasted climate
  conditions: an experiment on 216 Australian catchments. *Water Resources Research*,
  48, W05552.
- Daubert v. Merrell Dow Pharmaceuticals, Inc., 509 U.S. 579 (1993).
- Dawid, A. P. (1984). Statistical theory: the prequential approach. *Journal of the
  Royal Statistical Society A*, 147, 278–292.
- DerSimonian, R. and Laird, N. (1986). Meta-analysis in clinical trials. *Controlled
  Clinical Trials* 7(3), 177–188. https://doi.org/10.1016/0197-2456(86)90046-2
- Efron, B. and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman &
  Hall.
- Evin, G., Thyer, M., Kavetski, D., McInerney, D. and Kuczera, G. (2014). Comparison of
  joint versus postprocessor approaches for hydrological uncertainty estimation
  accounting for error autocorrelation and heteroscedasticity. *Water Resources
  Research*, 50, 2350–2375.
- Foreman-Mackey, D., Hogg, D. W., Lang, D. and Goodman, J. (2013). emcee: the MCMC
  hammer. *Publications of the Astronomical Society of the Pacific*, 125, 306–312.
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A. and Rubin, D. B.
  (2013). *Bayesian Data Analysis*, 3rd edn. CRC Press (split-R̂).
- Glahn, H. R. and Lowry, D. A. (1972). The use of model output statistics (MOS) in
  objective weather forecasting. *Journal of Applied Meteorology*, 11, 1203–1211.
- Gneiting, T., Balabdaoui, F. and Raftery, A. E. (2007). Probabilistic forecasts,
  calibration and sharpness. *Journal of the Royal Statistical Society B*, 69, 243–268.
- Gneiting, T., Raftery, A. E., Westveld, A. H. and Goldman, T. (2005). Calibrated
  probabilistic forecasting using ensemble model output statistics and minimum CRPS
  estimation. *Monthly Weather Review*, 133, 1098–1118.
- Goodman, J. and Weare, J. (2010). Ensemble samplers with affine invariance.
  *Communications in Applied Mathematics and Computational Science*, 5, 65–80.
- Granger, C. W. J. (1980). Long memory relationships and the aggregation of dynamic
  models. *Journal of Econometrics*, 14(2), 227–238.
  https://doi.org/10.1016/0304-4076(80)90092-5
- Gupta, H. V., Kling, H., Yilmaz, K. K. and Martinez, G. F. (2009). Decomposition of
  the mean squared error and NSE performance criteria. *Journal of Hydrology*, 377,
  80–91.
- Gutiérrez, J. M., Maraun, D., Widmann, M. and others (2019). An intercomparison of a
  large ensemble of statistical downscaling methods over Europe: results from the VALUE
  perfect predictor cross-validation experiment. *International Journal of Climatology*,
  39, 3750–3785.
- Hamill, T. M. (2001). Interpretation of rank histograms for verifying ensemble
  forecasts. *Monthly Weather Review*, 129, 550–560.
- Hastie, T., Tibshirani, R. and Friedman, J. (2009). *The Elements of Statistical
  Learning*, 2nd edn. Springer.
- Higgins, J. P. T., Thompson, S. G. and Spiegelhalter, D. J. (2009). A re-evaluation of
  random-effects meta-analysis. *Journal of the Royal Statistical Society: Series A*
  172(1), 137–159. https://doi.org/10.1111/j.1467-985X.2008.00552.x
- Jakeman, A. J., Letcher, R. A. and Norton, J. P. (2006). Ten iterative steps in
  development and evaluation of environmental models. *Environmental Modelling &
  Software*, 21, 602–614.
- Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012). Leakage in data mining:
  formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from
  Data*, 6(4), 15.
- Kennedy, J. and Eberhart, R. (1995). Particle swarm optimization. *Proceedings of
  ICNN'95*, 1942–1948.
- Klemeš, V. (1986). Operational testing of hydrological simulation models.
  *Hydrological Sciences Journal*, 31, 13–24.
- Kuczera, G. and Parent, E. (1998). Monte Carlo assessment of parameter uncertainty in
  conceptual catchment models: the Metropolis algorithm. *Journal of Hydrology*, 211,
  69–85.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary
  observations. *The Annals of Statistics*, 17(3), 1217–1241.
  https://doi.org/10.1214/aos/1176347265
- Laio, F. and Tamea, S. (2007). Verification tools for probabilistic forecasts of
  continuous hydrological variables. *Hydrology and Earth System Sciences*, 11,
  1267–1277.
- Law, A. M. (2015). *Simulation Modeling and Analysis*, 5th edn. McGraw-Hill.
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J. and Wasserman, L. (2018).
  Distribution-free predictive inference for regression. *Journal of the American
  Statistical Association*, 113, 1094–1111.
- McInerney, D., Thyer, M., Kavetski, D., Laugesen, R., Tuteja, N. and Kuczera, G.
  (2020). Multi-temporal hydrological residual error modeling for seamless subseasonal
  streamflow forecasting. *Water Resources Research*, 56, e2019WR026979.
- Nash, J. E. and Sutcliffe, J. V. (1970). River flow forecasting through conceptual
  models part I. *Journal of Hydrology*, 10, 282–290.
- Oliveira, R. I., Orenstein, P., Ramos, T. and Romano, J. V. (2024). Split conformal
  prediction and non-exchangeable data. *Journal of Machine Learning Research*, 25(225),
  1–38.
- Owen, A. B. (2007). The pigeonhole bootstrap. *The Annals of Applied Statistics* 1(2),
  386–411. https://doi.org/10.1214/07-AOAS122
- Pauli, F., Racugno, W. and Ventura, L. (2011). Bayesian composite marginal
  likelihoods. *Statistica Sinica*, 21, 149–164.
- Piccolroaz, S., Calamita, E., Majone, B., Gallice, A., Siviglia, A. and Toffolon, M.
  (2016). Prediction of river water temperature: a comparison between a new family of
  hybrid models and statistical approaches. *Hydrological Processes*, 30, 3901–3917.
- Poppick, A., Moyer, E. J. and Stein, M. L. (2017). Estimating trends in the global
  mean temperature record. *Advances in Statistical Climatology, Meteorology and
  Oceanography*, 3, 33–53.
- Refsgaard, J. C., van der Sluijs, J. P., Højberg, A. L. and Vanrolleghem, P. A.
  (2007). Uncertainty in the environmental modelling process – a framework and guidance.
  *Environmental Modelling & Software*, 22, 1543–1556.
- Renard, B., Kavetski, D., Kuczera, G., Thyer, M. and Franks, S. W. (2010).
  Understanding predictive uncertainty in hydrologic modeling: the challenge of
  identifying input and structural errors. *Water Resources Research*, 46, W05521.
- Ribatet, M., Cooley, D. and Davison, A. C. (2012). Bayesian inference from composite
  likelihoods, with an application to spatial extremes. *Statistica Sinica*, 22,
  813–845.
- Romano, Y., Patterson, E. and Candès, E. (2019). Conformalized quantile regression.
  *Advances in Neural Information Processing Systems*, 32, 3543–3553.
- Schoups, G. and Vrugt, J. A. (2010). A formal likelihood function for parameter and
  predictive inference of hydrologic models with correlated, heteroscedastic, and
  non-Gaussian errors. *Water Resources Research*, 46, W10531.
- Sorooshian, S. and Dracup, J. A. (1980). Stochastic parameter estimation procedures
  for hydrologic rainfall-runoff models: correlated and heteroscedastic error cases.
  *Water Resources Research*, 16, 430–442.
- Stone, M. (1974). Cross-validatory choice and assessment of statistical predictions.
  *Journal of the Royal Statistical Society B*, 36, 111–147.
- Storn, R. and Price, K. (1997). Differential evolution. *Journal of Global
  Optimization*, 11, 341–359.
- ter Braak, C. J. F. (2006). A Markov chain Monte Carlo version of the genetic
  algorithm Differential Evolution: easy Bayesian computing for real parameter spaces.
  *Statistics and Computing*, 16, 239–249.
- Toffolon, M. and Piccolroaz, S. (2015). A hybrid model for river water temperature as
  a function of air temperature and discharge. *Environmental Research Letters*, 10,
  114011. https://doi.org/10.1088/1748-9326/10/11/114011
- US EPA (2009). *Guidance on the Development, Evaluation, and Application of
  Environmental Models*. EPA/100/K-09/003. US Environmental Protection Agency.
- Vovk, V., Gammerman, A. and Shafer, G. (2005). *Algorithmic Learning in a Random
  World*. Springer, New York.
- Vrugt, J. A., ter Braak, C. J. F., Diks, C. G. H., Robinson, B. A., Hyman, J. M. and
  Higdon, D. (2009). Accelerating Markov chain Monte Carlo simulation by differential
  evolution with self-adaptive randomized subspace sampling. *International Journal of
  Nonlinear Sciences and Numerical Simulation*, 10, 273–290.
- Wilks, D. S. (2011). *Statistical Methods in the Atmospheric Sciences*, 3rd edn.
  Academic Press.
- Zwiers, F. W. and von Storch, H. (1995). Taking serial correlation into account in
  tests of the mean. *Journal of Climate*, 8, 336–351.
