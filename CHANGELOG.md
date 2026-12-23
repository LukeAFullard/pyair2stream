# Changelog

What changed in each version, newest first. **⚠ marks a change that can alter results
you already have:** if you used an earlier version, check those items against your runs.
The full reasoning behind older entries is in the git history of this file.

## [Unreleased]

## [0.6.0] - 2026-12-23

The first version on PyPI: `pip install pyair2stream`.

### Added

- **Validation V20:** the final method, frozen, on 30 rivers of the north-eastern United
  States that it had never seen, with the criteria written first. With the conformal
  margins, 90% ranges held on 91.9% of days and 93.0% of 30-day means in later years.
  V20 passes. The data are in `data/usa_northeast/`.
- **An exploratory check on 81 Swiss rivers (CAMELS-CH),** outside the suite and not
  judged: median held-out RMSE 0.87 °C, and 90% ranges held on 87.5% (85.7–89.2%) of
  days. Rivers differ more than in V20. `validation/camels_ch_regional.py` makes the
  report.
- **Confidence intervals for coverage** in V5, V18, V19 and V20, and tests of whether
  rivers differ by more than chance.
- **V4 cases L and M:** errors that shift from one year to the next, and scenario
  differences with a known answer. Parameter ranges and paired differences held; 90%
  ranges of 30-day means held 83–85% of the time.
- **The paper** is split into an article and a supplement
  ([paper/README.md](paper/README.md)).
- **[docs/ERROR_MODEL.md](docs/ERROR_MODEL.md):** the reasons, derivations and evidence
  for the error model, and answers to likely criticisms, for reviewers and
  statisticians.
- **A range for the mean of a season or a year:** `scenario.season_means` and
  `scenario.correct_mean`, and the cross-validation files `cv_long_means*.csv`. Such ranges
  were too narrow when taken from the simulations, because whole years run warmer or colder
  than the error model allows. `scenario.aggregate` now says so for means over more than
  about a month. **Validation V21** tests it: such 90% ranges held in 90% of held-out
  years (74–79% as simulated), and in 96% of later years. That is just above the accepted
  95%, so V21 is reported as failed: the ranges are slightly too wide.
- **A test on 77 Swiss rivers (CAMELS-CH) new to the methods,** outside the suite. A
  different range for counts of warm days failed its criteria and was not adopted. The test
  also showed that ranges hold less often from about 6 years after the calibration, because
  the rivers warmed more than predicted; the User Guide now advises on this.
- **A warning when a prediction goes more than 5 calendar years past the calibration's last
  measured water temperature.** Calibrations now record that day in
  `calibration_metadata.json`; for older calibrations nothing is checked.

### Removed

Three choices that did worse than the default, or were easy to misread
([why](docs/ERROR_MODEL.md#7-the-choice-of-likelihood)):

- ⚠ **`noise_model: "iid"`,** which treated each day's error as unrelated to the last. Every
  run now uses persistent errors. `ar1_rho: 0` in a FORWARD run still shows what
  independent errors would give.
- ⚠ **`likelihood: "exact"`.** Every DE-MCMC run now uses the least-squares likelihood.
- ⚠ **The column `Significantly_Diff_From_Zero`.** The file that held it is now called
  `parameter_ranges_*.csv` (was `parameter_significance_*.csv`).

A settings file that names one of the removed values stops with a message, and so does a
FORWARD run from a chain made with one. Lines that name the old defaults
(`noise_model: "ar1"`, `likelihood: "least_squares"`) still work and can be deleted.

### Changed

- **Documentation rewritten for scientists who are not statisticians.** Each document
  now has one purpose, starts with the answer, and is much shorter: README, User Guide,
  uncertainty guide, methods, validation summary, published results, examples and data
  notes. Section numbers of the User Guide and of METHODS are unchanged. The technical
  case for the error model moved to its own document. The numbers from checks V4 and V9
  now match the current validation report; some had come from an earlier run.
- **MCMC convergence counts only the steps after burn-in** (at least 50 autocorrelation
  times, split-R̂ below 1.01). No chain in the validation suite was affected.
- ⚠ **Jackknife standard errors when not every year is held out** (`skip_first_year`,
  `min_train_years`, or years with too few measurements) were slightly too small. They
  widen by up to 6% in the validation. Nothing changes when every year is held out, the
  default.
- **Validation:** all 21 checks come from one commit (844943b, 23 December 2026). V4 passes,
  because its synthetic measurements are now kept at or above 0 °C, as real water is.

### Fixed

- ⚠ **The seasonal timing `a7` is treated as a time of year,** so 0 and 1 are the same
  day. Before, intervals were far too wide for a river whose best values fall on both
  sides of New Year. Other rivers are unaffected, including every published interval.
- **Corrected day counts are never negative** with `scenario.correct_statistic(...,
  lower=0)`. A warning appears when values look like counts and `lower` is not set.
- **Scores of earlier runs in the same output folder** are no longer reported as this
  run's.
- **`largest_growth`** gives an infinite growth for an infinite step, instead of ending
  the stretch.
- **`scored_error_variance_factor`** no longer divides by zero when ρ is close to 0 with
  weekly or monthly scoring.
- **`Model` and `forward_options`.** `forward_options.residual_sigma` can no longer be
  changed in a single step (`changes`), as was intended, and the `forward_options` of the
  Model's own settings now reach every `predict`. Before, they were dropped silently.
- **DE-MCMC says so when `uncertainty_options.ar1_rho` is set.** That setting applies
  only to FORWARD runs, and was ignored silently.
- **Oldest accepted dependencies** are now numpy 1.21 and matplotlib 3.5. The versions
  accepted before did not work. CI tests the oldest versions.
- **PyPI page:** correct licence expression (`CC-BY-SA-3.0`), full links, and install
  instructions that start with `pip install pyair2stream`. CI builds the package and
  runs the quickstart from it.
- **CAMELS-CH notebook:** the DE generation limit is applied, and days without flow in
  the validation years are left out as gaps instead of stopping the run.

### Housekeeping

- Publishing a GitHub release uploads the package to PyPI ([RELEASING.md](RELEASING.md)).
- `openpyxl` is no longer installed with the package. Example 09, the gap study of
  example 05 and the validation suite need it: `pip install ".[examples]"`.
- `pyproject.toml` uses the standard `[project]` table, `.dayofyear` is replaced by
  `.day_of_year`, and test files are named by subject.

## [0.5.1] - 2026-10-09

### Added

- **`pyair2stream.Model`:** calibration, cross-validation and predictions from one
  settings file, passing each step's files to the next (USER_GUIDE §7.3).
- **Optional conformal margins** widen prediction ranges that held too rarely in
  cross-validation (`forward_options.conformal_margins`, `cv_conformal_margins.csv`,
  `scenario.conformal_margin`, `conformal_range`, `widen_range`; METHODS §13). Off
  unless set.
- **Cross-validation figures:** errors by year, parameters by fold and coverage by
  level, also through `pyair2stream.plots` (`cv_by_fold`, `cv_parameters`, `coverage`).
  `plots.prediction_range` gains `outside=True` and `margin=`.
- **Figures readable without colour:** marker shapes, line styles and hatching differ as
  well.
- **`summary.html`:** the run summary as one web page, with its figures.
- **`drop_29_february`** removes 29 February rows from a file with `calendar: "noleap"`.
  Off by default.
- **ρ that could not be measured is flagged** (`rho_measured`) in the metadata and the
  summary.
- **Validation V18 and V19.** On 23 British Columbia rivers, 90% ranges held on 86.9% of
  days and 84.8% of 30-day means in later years (V18, does not pass), and on 90.7% and
  92.1% with the conformal margins (V19, passes).
- **`validation/v15_long_chain.py`:** a longer uncertainty run for station 08KH006.

### Fixed

*Input data and dates*

- ⚠ **Negative discharge stops the run.** With `min_theta_floor` set, a code such as
  −9999 had been run as zero flow.
- ⚠ **Any file may start on any date.** Calibration and validation files no longer have
  to start on 1 January.
- ⚠ **`calendar: "noleap"` takes the time of year from the dates.** A file starting on
  another date had run with its seasons out of phase.
- ⚠ **`Qmedia` includes zero-flow days when the model simulates them,** as the Fortran
  does. Recalibrating a river that dries up gives other parameters (METHODS §4).
- **`Qmedia` must be positive** for versions 4, 7 and 8 in every mode.
- **Validation and scenario files may be shorter than a year** (at least 30 days). A
  calibration still needs a year.
- **Version 7 accepts zero discharge.** It never divides by it.

*Partial years, months and periods*

- ⚠ **A year, season or month counts only if the record covers all of its days,** in
  cross-validation, yearly statistics, the bias by month, monthly scoring and
  `plots.change`. Partial ones had been treated as whole.
- ⚠ **`scenario.aggregate` gives no value for a partial week or month,** or one with
  missing days, instead of using the days it had. `min_days=N` relaxes this.
- **Cross-validation tests every whole year.** By default it had never held out the
  first two.

*Predictions and uncertainty*

- ⚠ **A FORWARD run uses the settings the parameters were fitted with.** It stops if
  `Tice_cover` or `min_theta_floor` differ from the calibration's.
- ⚠ **A FORWARD run uses the calibration's error model** (`noise_model`). It had used
  its own default.
- ⚠ **Zero-flow days in gap-tolerant mode are no longer skipped silently.** A scenario
  in which the river dries up could show fewer warm days than the baseline. Calibrations
  now warn, and FORWARD runs stop and explain the choices.
- ⚠ **DE-MCMC refuses `objective_function: KGE`,** because its uncertainty describes a
  least-squares fit.
- ⚠ **DE-MCMC uses the real spacing of the measured days.** With measurements every
  other day, its ranges had been about 1.4 times too wide.
- **DE-MCMC uses exactly the values that are scored,** also with weekly or monthly
  scoring and gaps.
- **Prediction ranges no longer go below the ice floor** (`Tice_cover`).
- **Unstable parameter sets are excluded from ranges** made with `RK4`, `RK2` or `EUL`.
- **The top-level `random_seed` also seeds FORWARD runs,** and the summary states the
  seed used.
- **`scenario.paired_difference_from_files` refuses** two runs with different error
  settings.
- **Flows outside the calibrated range** are always reported, with their number,
  including zero-flow days.
- **Gap-tolerant FORWARD runs no longer need water temperature.**

*Reports and calibration*

- **The summary describes only its own run** when several share an output folder.
- **The bias by month leaves out the unscored warm-up days.**
  `filled_water_temperature_*.csv` marks them (`warm_up`).
- **The local search after DE** no longer stops at a parameter set whose simulation runs
  away.
- **LATHYP** keeps the best finite score, and stops if there is none.
- **The stability checks** include simulated zero-flow days.
- **The day-of-year average** used to restart after a gap is made by calendar date (up
  to 0.15 °C off before, in unscored days).
- **A run no longer changes the caller's matplotlib settings,** and warnings about ρ
  appear in `summary.md`.

### Removed

- ⚠ **`calendar: "360_day"`.** It never worked correctly. Convert such files first
  (USER_GUIDE §5).
- Six wheel files committed by mistake.

### Documentation

- Example 04 compares model versions 4, 7 and 8, and other changes in flow. Examples
  01–08 run from Python.
- "Differs from zero" is described as what it is: zero lies outside the central 95%
  credible interval. It is not a p-value.
- An error size that varies with the season was tested on the Swiss rivers and not
  adopted (METHODS §12).

## [0.5.0] - 2026-10-05

### Added

- **`pyair2stream.run(config)`:** run from Python with a settings file or a dict, and
  get the results back (USER_GUIDE §7.2).
- **`summary.md` in every output folder:** settings, data, scores, parameters,
  uncertainty, warnings and files on one page.
- **`pyair2stream.plots`:** figures of prediction ranges, scenario changes and yearly
  statistics (USER_GUIDE §12).
- **`filled_water_temperature_<period>.csv`:** the measured record with gaps filled by
  the model, and a `source` column.
- **A cross-validated check of yearly statistics** (highest daily mean, highest 7-day
  mean, days above a threshold), and `scenario.correct_statistic` to correct them.
  Without the correction, 90% ranges held in 73–92% of held-out years on the Swiss
  rivers; with it, in 85–94% (V11).
- **Any interval level,** checked at 50%, 80%, 90% and 95%. ⚠ The MCMC parameter table
  now gives 90% intervals by default (95% before).
- ⚠ **A stricter stability check for `RK4`, `RK2` and `EUL`.** A run stops if a
  difference could grow more than `stability_max_growth` times (default 100). The share
  of days above the limit had let through runs up to 0.99 °C wrong ([example
  09](examples/09_integrator_stability/README.md)).
- **Validation V11 to V17:** yearly statistics, the design of the cross-validation, the
  results of Toffolon and Piccolroaz (2015) and of Callahan and Moore (2025), the
  hottest days, the record length needed, and comparison with regressions.
- [docs/UNCERTAINTY.md](docs/UNCERTAINTY.md) and
  [docs/PUBLISHED_RESULTS.md](docs/PUBLISHED_RESULTS.md).
- **Examples 07** (preparing data), **08** (climate) and **09** (integrator stability).
  Example 05 now tests when gap-tolerant mode works.

### Changed

- ⚠ **Data checks.** One checker examines every file, and the validation file is checked
  before the calibration starts. Messages name the file, column and line. New errors
  include a calibration or validation file without any water temperature.
- **`analyze_timeseries`** makes the same checks as a run, and says whether a run would
  accept the data.
- **`merge_timeseries`** reports what it cannot use, treats `-999` as missing (it had
  been averaged in), and has `na_values` and `min_readings_per_day`.
- ⚠ **A FORWARD run refuses an MCMC chain** fitted with another model version,
  integrator or `Qmedia`.
- **Gap-tolerant runs suggest a shorter warm-up** where the model needs less.
- CI also tests Python 3.14.

### Fixed

- ⚠ **DE calibration could stop too early, on a worse fit.** With SciPy's default
  stopping rule, 4 of 125 calibrations of the Mentue with gaps, and 12 of 23 British
  Columbia rivers (by up to 0.09 °C in RMSE), ended short of the best fit. Jackknife
  intervals were about twice too wide. The rule is now `optimization.tol` (default
  0.001), and calibrations take about twice as long.
- Monthly scoring of a 360-day calendar record longer than about 60 years stopped with
  `IndexError`.
- Several errors in examples and documentation.

## [0.4.2] - 2026-10-05

### Changed

- ⚠ **ρ, the persistence of the model's errors, is estimated from week to week by
  default** (`uncertainty_options.rho_timescale: "weekly"`). The estimate from
  consecutive days, still available as `"daily"`, missed the slow part of the errors, so
  ranges for weekly means, yearly peaks and probabilities were too narrow. Daily ranges
  barely change. Rerun DE-MCMC and FORWARD runs. The reasons are in
  [docs/ERROR_MODEL.md](docs/ERROR_MODEL.md).
- With `likelihood: "exact"`, the likelihood always uses the consecutive-day ρ.

### Fixed

- ⚠ **DE-MCMC with weekly or monthly scoring** gave parameter intervals 1.6 to 4.4 times
  too wide. Daily scoring is unchanged.
- A settings section left empty now means the defaults, instead of an error.

### Added

- ⚠ **A warning for physically implausible simulations** (a negative B, or a daily
  zigzag), which weekly or monthly scores cannot see. If you calibrated on weekly or
  monthly means, check your parameters, and set the minimum of `a2` and `a3` to 0
  (METHODS §7).
- **The mean error by month, season and year** (`bias_by_month_*`,
  `cv_bias_by_month.*`).
- Warnings when ρ reaches its limit of 0.99, and when a chain's ρ was estimated at
  another time scale.
- Validation V1 part B, V9 and V10.

## [0.4.1] - 2026-10-04

### Changed

- ⚠ **DE-MCMC uses a least-squares likelihood by default,** widened for the persistence
  of the errors. The exact AR(1) likelihood (`likelihood: "exact"`) moved the parameters
  away from the best fit on real rivers. Rerun DE-MCMC and FORWARD runs.

### Fixed

- `prc: 0` stopped weekly or monthly scoring with `ZeroDivisionError`. `prc` must be
  above 0 and at most 1.
- ⚠ Gap-tolerant cross-validation scored warm-up days that the calibration does not.

### Added

- Warnings for air or water temperatures outside a plausible range.
- One full report per validation check.

## [0.4.0] - 2026-09-25

A correctness review found several defects that gave wrong results **without any
error**.

### Fixed

- ⚠ **`-999` in `T_air` was used as an air temperature.** It is now missing everywhere.
- ⚠ **FORWARD runs used values given for parameters the version does not use,** changing
  results by up to several °C.
- ⚠ **FORWARD runs not starting on 1 January** began with a wrongly phased warm-up year
  (2–3 °C error in the first days).
- ⚠ **Validation plots showed the calibration's prediction band.**
- ⚠ **`R2` was actually NSE.** Both are now reported.
- ⚠ **Gap-tolerant cross-validation** gave an NSE slightly too high.
- ⚠ **Prediction ranges with weekly or monthly scoring** used too small an error.
- ⚠ **Paired scenario differences contained two independent sets of random error,** so
  their ranges were much too wide.
- ⚠ In FORWARD runs, ρ was estimated from the observations being predicted. It now comes
  from the calibration.
- DE-MCMC was not reproducible with `random_seed` set.
- A `validation_data` path that does not exist now stops the run, as do invalid
  settings.
- FORWARD runs no longer overwrite `calibration_metadata.json`, gap days in saved
  ensembles are NaN, the unit in the sensitivity plot is right, and DE keeps its own
  result if the local search ends worse.

### Added

- **The validation suite** (`validation/run_all.py`).
- **A coverage check:** the share of measured days inside the prediction range is
  printed and saved.
- **Jackknife confidence intervals for the parameters** from cross-validation.
- FORWARD runs can take the parameters from `paths.calibration_metadata`.
- `N` and `NSE` in `goodness_of_fit_*.csv`, and warnings for a short warm-up, for an
  ignored cross-validation block and for explicit integrators.

### Changed

- ⚠ **The default `noise_model` is `"ar1"`** (was `"iid"`). With `"iid"`, 90% ranges for
  7-day means held only 39–62% of measured values on the Swiss rivers.
- ⚠ **MCMC runs until it has converged,** or stops with an error at `mcmc_steps` (now a
  maximum, default 20,000). Ranges from earlier default runs were often based on too
  short a chain.
- PSO is about 4 times faster, with unchanged results.
- New examples, documentation and `data/switzerland/`.

### Removed

- **`run_mode: "DE-CV-MCMC"`.** It gave the same intervals as `DE-MCMC`, and took
  longer.

## [0.3.0] - 2026-08-28

### Fixed

- ⚠ **Zero discharge** could stop a run with an unclear error, or silently pull the
  simulated temperature towards zero (versions 4, 7 and 8). It now stops with a clear
  message. `min_theta_floor` allows such days.
- ⚠ **Parameter sets whose simulation diverges** are left out of prediction ranges and
  counted (`on_divergent_draw`, `max_divergent_fraction`). They had been included
  without a check.
- ⚠ **Paired scenarios must use the same parameter sets.**
  `forward_options.reuse_sample_indices_from` reuses another run's, and
  `scenario.paired_difference_from_files` checks them.

## [0.2.0] - 2026-08-27

The version number is now read from the installed package. An earlier heading `[1.0.0]`
was relabelled `[0.1.0]`, which is what was released.

### Changed

- ⚠ **The default integrator is `CRN`** (was `RK4`). Explicit methods can become
  unstable without any error at flows unlike the calibration's. Set `integrator: "RK4"`
  for the old behaviour.
- ⚠ **`Qmedia` stays at the calibration's value** in validation and FORWARD runs.
  Recomputing it could cancel a scenario's change in flow.
- ⚠ **Scores and the MCMC likelihood use only days that should be scored.** The warm-up
  year had been counted twice in DE-MCMC. NSE, KGE, R², AIC and BIC change in
  gap-tolerant mode, and MCMC results in every mode.
- ⚠ **The MCMC likelihood can allow for persistent errors** (`noise_model: "ar1"`).
- ⚠ **FORWARD runs take σ from the calibration,** and stop if there is none. It had
  silently been 0.
- Output files no longer contain the 365-day warm-up block.
- FORWARD runs work without water temperature.
- A validation period shorter than a year no longer scores the calibration data again.
- MCMC starting points, burn-in and convergence checks are improved.
- Dotty plots, PSO history, sensitivity analysis and the residual autocorrelation plot
  are corrected. `sensitivity_perturbation_mode` is new.

### Added

- `pyair2stream/scenario.py` and saved ensembles (`save_ensemble`), for questions about
  several days.
- The `EXP` integrator, stability and divergence checks, and
  `calibration_metadata.json`.
- `random_seed`, so that calibrations can be repeated.
- `calendar`, for climate-model output.
- Comparison with the Fortran for every version and integrator, and tests of weekly and
  monthly scoring.

### Fixed

- Weekly scoring could stop with `IndexError` when the record was not a whole number of
  weeks.
- Invalid `time_resolution` values are refused with a clear message.

### Removed

- An unused fallback for old column names.

## [0.1.0] - 2026-07-09

### Added

- Python version of the air2stream model for river water temperature.
- YAML settings, and CSV input and output.
- Gap-tolerant mode for missing data.
- Calibration by DE, PSO, LATHYP and DE-MCMC.
- Uncertainty by MCMC and AR(1) prediction ranges.
- Leave-one-year-out cross-validation.
