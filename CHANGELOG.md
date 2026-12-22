# Changelog

## [Unreleased]

### Added
- **An exploratory regional check on 81 Swiss rivers (CAMELS-CH).**
  `validation/camels_ch_regional.py` summarises a run of the CAMELS-CH
  notebook (`reports/CAMELS_CH.md`, `results/CAMELS_CH_*.csv`,
  `figures/CAMELS_CH_regional.png`). Not part of the suite and not judged.
  Held-out RMSE 0.87 °C (median), 77 of 81 chains converged in 20,000 steps;
  90% intervals held on 87.5% (85.7–89.2%) of held-out days with the margins,
  but rivers differ more than in V20 (a new river 83–95%, against 88–98%).
  The paper has a new subsection on it.
- **The paper is split into an article and a supplement.** `paper/main.tex`
  keeps the argument and the main evidence (4 figures); `paper/supplement.tex`
  (Sects. S1–S6) holds the derivations and detail: the B-series derivation of
  each integrator's stability limit, with Butcher tableaux and the growth
  bound for CRN; the likelihood and DE-MCMC; cross-validation and conformal
  margins; each validation check; the CAMELS-CH check in full; the software
  (11 figures). Both share `paper/preamble.tex`, cite each other through
  `xr-hyper`, and build with TeX Live. Their figures are copies in
  `paper/figures/`, made and checked by `paper/collect_figures.py`.
  `paper/README.md` explains the layout and the build.
- **Validation V20: the final method, once, on 30 rivers it has never seen.**
  After V19 the method was frozen, and V20, with its pass criteria (V19's), was
  written before any model was run on 30 USGS gauges of the north-eastern
  United States (`data/usa_northeast/`: water temperature and discharge from
  the USGS, air temperature from Daymet, stations chosen by the rule in its
  `download.py`). With the conformal margins, 90% intervals held on 91.9% of
  days, 92.4% of 7-day means and 93.0% of 30-day means in 2021–2023, and on
  89.8%, 89.6% and 89.6% in held-out years. V20 passes. Without the margins,
  95% intervals in held-out years held on 91.9% of days and 91.1% of 30-day
  means, short of the accepted 92.5%.
- **Confidence intervals on coverage.** V18, V19 and V20 now give a 95%
  confidence interval for each pooled coverage, resampling rivers and
  calendar months (later years) or held-out years together, since rivers
  share their weather (pigeonhole bootstrap), and V5 one for each river,
  resampling years. On the British Columbia rivers, 90% intervals of
  later-year days held on 86.9% (81.9–90.9%) without margins and 90.7%
  (86.4–94.0%) with them.
- **Do single rivers differ?** V18, V19 and V20 give each river's coverage
  with its own interval, and test whether rivers differ by more than chance
  (Cochran's Q, I², the SD of the rivers' true coverage and a 95% prediction
  range for a new river). With the margins, a new river's 90% intervals for
  later-year days are expected to hold on 88–98% of days (V20).
- **V4: errors that shift from one year to the next, and scenario
  differences.** Cases L and M add a random offset to each year's errors (as
  V18 found on real rivers). Parameter intervals still held (99% and 100% at
  90%), and so did the ranges of paired scenario differences, whose true
  effect is known here; 90% intervals of 30-day means held only 83–85%, which
  the conformal margins address.

### Changed
- **V4 passes.** Its synthetic measurements are now kept at or above 0 °C, as
  real water temperatures and every prediction range are. Before, about 3% lay
  below the ice floor, where no range reaches, and V4 failed for that reason
  alone. Every level from 50% to 99% now holds to within 1.5 points. V9's
  synthetic data are made the same way.
- **One validation run for every check.** All 20 checks now come from the same
  full run, at one commit (4 to 5 hours on 4 cores).
- **README and documentation** quote the coverages of this run with their
  confidence intervals, and V20.
- **MCMC convergence counts only the steps after burn-in.** A DE-MCMC run now
  stops as converged when the steps kept after burn-in (not all steps) are at
  least 50 times the longest autocorrelation time, with split-R̂ below 1.01.
  Runs therefore need about 70 autocorrelation times in all instead of 50.
  `convergence_rule` in `MCMC_chain_*_meta.json` says "post-burn-in steps".
- **Jackknife standard errors when not every year is held out.** With m of
  the record's n years held out (`skip_first_year`, `min_train_years`, or years
  with too few observations), SE² is now (n − 1)² / [n (m − 1)] · Σ (θᵢ − θ̄)²,
  the spread of the m folds with the usual m − 1 correction, instead of
  (n − 1)/m · Σ (θᵢ − θ̄)², which was slightly too small. When every year is
  held out (m = n, the default) nothing changes. `jackknife_rows` raises
  `ValueError` for fewer than 2 folds or for `n_blocks` smaller than the number
  of folds.
- **Validation re-run after these two changes** (commit 156559e,
  `validation/REPORT.md`). Every check gives the same result as the run at
  commit 0f7b994, and the same summary except for V2 D (below). Every
  DE-MCMC result is identical to the earlier run's: in each converged run
  (632 kept), split-R̂ fell below 1.01 only when the post-burn-in steps were
  already at least 76 autocorrelation times, so the stricter step rule
  stopped no chain later, and every run that did not converge failed on
  split-R̂. The jackknife intervals that hold out only some years widen by
  up to 6% (V15) and 2% (V2 F); none moves a value from inside to outside.
  V2 D, the original program's clock-seeded PSO, reproduced the published
  parameters in all three runs in 7 of 15 cases (8 before).

### Fixed
- **"Differs from zero" is blank where it could not come out both ways.** In
  `parameter_significance_*.csv`, `Significantly_Diff_From_Zero` was always
  `True` for a parameter whose bounds start at 0 (`a5` and `a6` with the usual
  bounds), whatever the data said, and the documentation called it meaningful
  for them. It is now blank for a parameter whose `parameter_bounds` do not
  extend to both sides of zero, one the version does not use, and `a7`.
  `parameter_summary` takes the bounds (`parmin`, `parmax`).
- **The seasonal timing `a7` is treated as a time of year.** 0 and 1 are the same
  day, but the jackknife rows and the `mean` and `std` of `cv_results.csv`, the
  figure of the parameters by fold, and the DE-MCMC parameter table and
  correlations took 0.99 and 0.01 as almost a year apart. On synthetic data
  with a7 = 0.995 the 90% jackknife interval ran from -0.84 to 2.51; it now
  runs from 0.99 to 1.01. Rivers whose folds do not cross New Year are
  unaffected, which includes every published interval.
- **Corrected day counts below zero.** `scenario.correct_statistic` takes `lower`
  and `upper`: with `lower=0`, a corrected number of days above a threshold is
  never negative. Without it, values that look like counts give a warning.
  Examples 03 and 08 and checks V9, V11 and V18 use it. Their results are
  unchanged, except in V18 for the 80% range of corrected counts, which held in
  64.4% of held-out years instead of 65.2% (63.0% instead of 63.7% with the
  daily rho); V18 fails that criterion either way. The committed report is from
  the run before this change.
- **Oldest accepted dependencies.** numpy 1.20 failed on `import pyair2stream`,
  and matplotlib below 3.5 drew figures without their tick labels. The minimums
  are now numpy 1.21 and matplotlib 3.5, and a CI job runs the test suite on the
  oldest version of every dependency.
- **PyPI page.** The license is given as an SPDX expression (`CC-BY-SA-3.0`); a
  build used to add the classifier "Other/Proprietary License". Links in
  `README.md` are full addresses, so they work on PyPI, and the install
  instructions start with `pip install pyair2stream`. A CI job builds the
  package, checks its metadata and runs the quickstart from the wheel.
- **Scores of earlier runs are no longer reported as this run's.** `run()`
  and the summary read `goodness_of_fit_*.csv` and `cv_results.csv` only if
  this run wrote them, as already for the other files of a shared output
  folder.
- **`largest_growth` with an infinite step.** A step that multiplies a
  difference by an infinite factor now gives an infinite growth; before, it
  was treated like a factor of 0 and ended the stretch.
- **`scored_error_variance_factor` at rho near 0.** Weekly or monthly scoring
  with a residual correlation of 0, or very small, no longer divides by zero;
  the result is unchanged otherwise.
- **DE-MCMC notes when `uncertainty_options.ar1_rho` is set.** It applies only
  to FORWARD runs; DE-MCMC estimates rho from the calibration residuals, and
  now says so instead of ignoring the setting silently.
- **CAMELS-CH notebook.** The DE generation limit is passed as
  `optimization.n_run` (it was silently ignored), KGE is no longer read where
  the package does not compute it, the comments list the real choices, and
  zero-flow days in a river's held-out years are left out as gaps
  (`val_zero_flow_days`), as calibration does, instead of stopping its
  validation (versions 4 and 8).

### Housekeeping
- `openpyxl` is no longer installed with the package, which does not use it. Example
  09, the gap study of example 05 and the validation suite need it:
  `pip install ".[examples]"`.
- `pyproject.toml` uses the standard `[project]` table.
- Test files named after audit reports renamed by subject
  (`test_report08_aggregation.py` → `test_aggregation.py`,
  `test_report08_e2e_cli.py` → `test_e2e_cli.py`,
  `test_report06_diagnostics_and_plots.py` → `test_diagnostics_and_plots.py`,
  `test_report04_uncertainty_and_mcmc.py` → `test_mcmc_and_ensembles.py`,
  `test_report07_reproducibility.py` → `test_reproducibility.py`,
  `test_correctness_fixes.py` → `test_run_correctness.py`), and comments
  pointing to the removed `docs/audit/` reports rewritten.
- `.dayofyear` replaced by `.day_of_year` (pandas ≥ 1.1).
- METHODS §17 lists each feature added to the Fortran with the question it
  answers and the section that describes it.

## [0.5.1] - 2026-10-09

### Added
- **`pyair2stream.Model`: several steps from one settings file.**
  `calibrate()`, `check()` and `predict(data, name=...)` run the calibration,
  the cross-validation and FORWARD runs, and pass the calibration metadata, the
  MCMC chain, the conformal margins and the paired parameter sets from step to
  step. `data` can be a file or a DataFrame. Each step's settings are written
  to `<output_dir>/<step>.yaml` and the step runs from that file, so it can be
  rerun from the command line. Settings the parameters depend on cannot be
  changed in one step. `ensemble`, `difference` and `margins` read the results
  (USER_GUIDE §7.3). Examples 02, 03, 04 and 08 use it, with one
  `settings.yaml` instead of one settings file per step.
- **Cross-validation figures.** A cross-validation run now also draws
  `cv_error_by_fold.png` (the RMSE on each held-out year),
  `cv_parameters_by_fold.png` (the parameters fitted without each year, with
  their jackknife intervals) and `cv_interval_coverage.png` (how often the
  intervals held at each level, without and with the conformal margins), each
  also as `.pdf`. `pyair2stream.plots.cv_by_fold`, `plots.cv_parameters` and
  `plots.coverage` draw them from the csv files, for one run or to compare
  several. `plots.prediction_range` gains `outside=True` (marks the measurements
  outside the range) and `margin=` (draws the range widened by a conformal
  margin). Examples 02 and 06 draw their figures with them.
- **Figures readable without colour.** In `pyair2stream.plots`, several
  scenarios, windows or runs now differ in marker shape, line style or hatching
  as well as in colour, and measurements outside a range are crosses, not only
  red points. The titles say "Marker: median" instead of "Dot: median".
- **Optional conformal margins for prediction intervals.** Where the
  cross-validation shows that intervals held less often than stated at a site,
  they can now be widened by how far the held-out years' measurements fell
  outside them (split conformal prediction, each held-out year weighted
  equally; docs/METHODS.md §13). A cross-validation run writes
  `cv_conformal_margins.csv` (margins for days, 7-day and 30-day means at each
  level, with an out-of-sample check of each margin, `inside_after`). A FORWARD
  run with `forward_options.conformal_margins` adds the widened daily interval
  to its envelope file (`Twat_mod_lower_conformal`, `Twat_mod_upper_conformal`),
  to `filled_water_temperature_forward.csv` and to its figure, and records the
  margin in its `_meta.json`; it refuses a file made with another model version,
  error model or ρ time scale. `scenario.conformal_margin`,
  `scenario.conformal_range` and `scenario.widen_range` apply the margins to
  7-day and 30-day means. Off unless set: results without it are unchanged.
- **Validation V18: prediction intervals on 23 independent rivers.** On the
  British Columbia rivers, which played no part in developing the error model,
  90% intervals held on 86.9% of days, 87.0% of 7-day means and 84.8% of
  30-day means in 2021–2022, and on 86.3%, 86.2% and 82.3% in 160 held-out
  years: too narrow, because the errors of new years were larger than those of
  the calibration years. V18 does not pass. The default weekly ρ did better over
  30 days than ρ from consecutive days (84.8% against 81.9%).
- **Validation V19: conformal margins on 26 rivers.** With the margins, 90%
  intervals on the British Columbia rivers held on 90.7% of days, 90.7% of
  7-day means and 92.1% of 30-day means in 2021–2022, and on 89.5%, 89.3% and
  88.8% in held-out years. On the 3 Swiss rivers, where they already held, the
  margins were small and the intervals kept holding (88.9–89.8%). V19 passes.
- **`summary.html`.** Every run now also writes its summary as a web page, with
  the figures inside it (at screen size), so it opens in any browser and can be
  sent as one file. `summary.md` now also shows the figures and links each
  output file.
- **`drop_29_february`.** With `calendar: "noleap"`, a file with 29 February
  rows was refused; `drop_29_february: true` removes those rows instead, with a
  warning that counts them and the water-temperature measurements they held.
  It is off by default.
- **ρ that could not be measured is flagged.** With too few pairs of
  consecutive measured days (measurements every other day or weekly, for
  example), the error persistence ρ falls back to 0 and the parameter ranges
  and multi-day ranges are too narrow. Until now only a console warning said
  so. The chain's and the FORWARD run's `_meta.json` now record
  `rho_measured`, and `summary.md` marks ρ as not measured in its uncertainty
  table. A FORWARD run carries the flag over from the chain.
- **Validation: a longer DE-MCMC run for one British Columbia station.**
  `validation/v15_long_chain.py` reruns V15's sampler for one station with a
  higher step limit. Station 08KH006, not converged within V15's 100,000
  steps, converged after 127,000; 7 of its 8 published parameter values lie
  outside the 90% intervals, as the unconverged run suggested
  (`validation/reports/V15_long_chain.md`).

### Fixed
- **A run no longer changes the caller's matplotlib settings.** The run's own
  figures set a serif font through `matplotlib.rcParams`, so a script that called
  `pyair2stream.run` drew its own figures in that font afterwards. The fonts are
  now set for the run's figures only (`plt.rc_context`).
- **Prediction ranges no longer go below the ice floor.** The random error
  was added to each simulated series without the floor (`Tice_cover`) that the
  simulation itself applies, so in winter the lower edge of a 90% band could
  reach about −1 °C. Each series is now kept at or above `Tice_cover`, in the
  DE-MCMC band, FORWARD runs and the cross-validation checks. In validation
  V4, about 3% of the synthetic measurements are below 0 °C, where no range
  can now reach, so its coverage fell by up to 3 points, to below the stated
  levels, and V4 no longer passes. Real water does not go below freezing, and
  V5, on real rivers, shows no such drop.
- ⚠ **Zero-flow days in gap-tolerant mode are no longer skipped silently.**
  Versions 4, 7 and 8 cannot simulate a day without flow, and gap-tolerant mode
  treated such days as gaps without a message: the output marked them as not
  missing, and `scenario.exceedance` counted them as not above the threshold.
  A scenario in which the river dries up could therefore show fewer warm days
  than the baseline. Now:
  - a calibration or validation run warns, with the number of days and the
    first one, and marks them in `Q_gap` of its output file (a calibration also
    counts them in `gaps_summary.txt`);
  - a FORWARD run stops with an error that explains the choices;
  - with `min_theta_floor` set, the days are simulated (they were gaps even
    then);
  - `scenario.exceedance` and `scenario.aggregate` warn about days without a
    simulated value, and `scenario.paired_difference` refuses two runs that
    simulated different days.
- **FORWARD runs use the calibration's error model.** A FORWARD run took the
  error model (`noise_model`) from its own settings, so after a calibration
  with `noise_model: "iid"` it used the default `"ar1"` unless the setting was
  repeated, with a ρ the calibration had not used: its prediction ranges were
  wider than the calibration's, without a message. It now takes the error model
  from the chain's `_meta.json`; a different one set in the FORWARD settings is
  used with a note, as are `residual_sigma` and `ar1_rho` set there (notes
  appear in `summary.md`).
- **The summary describes only its own run.** When runs shared an output
  folder (as a calibration and its FORWARD runs may), `summary.md` took its
  uncertainty section from the first record in the folder, so a FORWARD run's
  summary could show the calibration's coverage, σ and convergence as its own;
  it listed every file and figure in the folder as the run's outputs; and the
  gap-filled series could take a prediction range left by an earlier run. Now a
  run records the folder's files when it starts, warns if there are any, and
  its summary, gap-filled series and `RunResult.files` use only the files it
  wrote. The summary counts the others and names those it replaced.
- **A FORWARD run's seed.** The draw of parameter sets for its prediction
  intervals used only `forward_options.random_seed`, so a run with the
  top-level `random_seed` alone was not repeatable, and `summary.md` reported
  the top-level seed whether or not it had been used (it said "not repeatable"
  for every example, which are). The draw now uses
  `forward_options.random_seed`, else `random_seed` (a note says so if both are
  set and differ), and `summary.md` states the seed used and where it was set,
  that the parameter sets were reused from another run, or that the run has no
  random choices.
- **A paired difference checks the error settings.**
  `scenario.paired_difference_from_files` now refuses two runs with a different
  error model, σ or ρ: the error added to each draw then does not cancel, and
  the difference's spread would include it.
- **Extrapolation to zero flow is reported.** A FORWARD run warned about flows
  outside the calibrated range only when more than 1% of days were outside, and
  left out zero-flow days run at `min_theta_floor` (the furthest extrapolation
  possible): a scenario with 11% dry days gave no warning. It now reports every
  day outside the range, with the count, the first date, the lowest and highest
  θ and the number of zero-flow days. The calibrated range also includes days
  run at the floor, so they warn only when the calibration had none.
- ⚠ **Negative discharge is an error.** With `min_theta_floor` set, a negative
  value (for example a missing-value code such as -9999) was silently run as
  zero flow. Negative discharge now always stops the run, and zero discharge
  with `min_theta_floor` gives a warning with the number of days.
- ⚠ **A FORWARD run uses the settings the parameters were fitted with.**
  `Tice_cover` and `min_theta_floor` change what the model computes, but were
  not recorded with the calibration, so a FORWARD run with different ones used
  the parameters under different physics without a message.
  `calibration_metadata.json` and the MCMC chain's `_meta.json` now record them
  (with `calendar`, `gap_tolerant` and `time_resolution`, which describe the
  fit), and a FORWARD run that loads either file stops if they differ. Files
  written by earlier versions give a note asking you to check them.
- **Validation and scenario files may be shorter than a year.** Every file had
  to be at least 365 days long, only because the model's warm-up copies the
  first year: a validation file covering one summer was skipped, and a short
  scenario was refused. Validation and FORWARD files now need at least 30 days
  (a warning recommends a year or more). A file shorter than a year starts from
  its first day's conditions; its first `warmup_drop_days` are not scored and
  are marked `warm_up = 1` in the output, and a warning says if the model needs
  longer to forget its start. A calibration still needs a year, and the error
  now gives the reason: the parameters of the yearly cycle cannot be fitted from
  part of a year. Files of a year or more are unchanged.
- **Cross-validation tests every whole year.** By default the first two years
  were never held out, on the belief that the model needed earlier data to
  start from; it does not (the held-out year keeps its forcing and has the
  warm-up year before it, or in gap-tolerant mode restarts like any segment).
  With 5 years, only 3 were tested. The defaults are now `skip_first_year:
  false` and `min_train_years: 0`, and the error that refused them is gone;
  both settings can still exclude first years. When the first year is held out,
  the warm-up's copy of its measurements is hidden too, so they play no part
  (the model then starts at 4 °C, a year before the record). Examples 03, 06
  and 08 were rerun with the new defaults.
- **Version 7 accepts zero discharge.** It was refused, like versions 4 and 8,
  because those divide by θ^a4, which is undefined at zero flow; version 7
  fixes a4 = 0 and never divides by θ. A zero-flow day is now simulated at
  θ = 0 (its discharge terms drop out) in every mode, with a note giving the
  number of days; in gap-tolerant mode it is no longer a gap. A FORWARD run
  counts such days as outside the calibrated flows unless the calibration had
  them too. Versions 4 and 8 are unchanged; negative discharge stays an error.
- **Gap-tolerant FORWARD runs no longer need water temperature.** Each segment
  started from the measured water temperature, or from the day-of-year average
  of the run's own file, so a scenario file without water temperature (a
  climate scenario, for example) stopped with an error, and one with it started
  each segment from measurements made under other conditions. A FORWARD run now
  starts each segment from the temperature at which the equation is at rest
  under its first day's conditions; measured water temperature is used only to
  report the fit. Calibration and validation are unchanged. Gap-tolerant output
  files gain a `warm_up` column marking the unscored first days of each
  segment.
- **`Qmedia` must be positive.** A `Qmedia` of zero or below was refused only in
  gap-tolerant mode; otherwise every simulated temperature was NaN and the run
  stopped with an error that blamed the integrator. It is now refused for
  versions 4, 7 and 8 in every mode, with a message that says why.
- **Partial years and months are no longer counted as whole ones.** A record
  that starts or ends part-way through a year has a partial first or last year
  and month, which five places treated as whole. One rule now applies
  throughout: a year, season or month counts only if the record covers all of
  its days (unmeasured days inside it are fine, as before).
  - Cross-validation does not hold out a partial year (it is still used for
    training), with a warning; such a winter-only "year" scored far worse
    than whole years and pulled the mean scores down. The jackknife counts only
    whole years as blocks.
  - The cross-validation check of yearly statistics leaves out a year the
    held-out dates cover only in part: its season could pass the 80% rule on
    the few days inside the record, biasing the correction applied to FORWARD
    results.
  - `plots.change(by="year")` leaves out partial years, with a warning.
  - `bias_by_month` counts a month, season or year only if the record covers
    all of its days (13 days of July counted as a July).
  - Monthly scoring applies `prc` to the month's calendar length, so a few days
    of a month at either end of the record are no longer scored as a monthly
    mean (as in the Fortran, which compared them with the days present; METHODS
    §17).
- **Yearly statistics leave out partial years.** `scenario.year_statistics`
  gave a "highest 7-day mean" and a count of warm days for the first and last
  year of a file even when the file covered only part of them (for example a
  record ending in March, whose "yearly peak" was a winter value). Such years
  are now left out, with a warning; `partial_years="keep"` includes them. The
  cross-validation check is unchanged: it keeps a year only if its season was
  measured.
- ⚠ **Any file may start on any date.** The 1 January start, which the
  Fortran assumed (it counted the time of year from the row number), is no
  longer required for calibration and validation files: the time of year comes
  from each row's date, and the warm-up year copies the phase of the rows it
  repeats. Before, a record starting on 2 January had to wait for the next
  1 January, losing almost a year of measurements. Records starting on
  1 January give exactly the same results as before.
- **`calendar: "noleap"` takes the time of year from the dates.** It counted
  it from the row position with the first row as 1 January, so a FORWARD or
  gap-tolerant file starting on another date (for example 1 October, a water
  year) ran with its seasonal term out of phase, without a message. A `noleap`
  file now has real dates without 29 February, checked for missing and
  repeated days like standard dates (METHODS §2).
- **Ensemble draws that are unstable with RK4, RK2 or EUL are excluded.** In
  the DE-MCMC band and FORWARD intervals a draw now also counts as divergent
  when a difference can grow more than `stability_max_growth` times
  (`largest_growth`), as the best-fit run already did; such a run can stay below
  `max_plausible_twat` and still be wrong. `CRN` and `EXP` are not affected.
- **DE-MCMC likelihood: exactly the scored values.** With weekly or monthly
  scoring, `prc` below 1 and gap-tolerant mode, a block whose middle day was
  itself unscored, or fell in a gap between segments, was scored by the
  objective but left out of the likelihood (in one test, 8 of 123 blocks). The
  likelihood now uses every block the objective scores. Daily scoring and
  `prc: 1` are unchanged.
- **DE-MCMC likelihoods use the spacing of the scored days.** Errors d days
  apart have correlation ρ^d, but both likelihoods assumed the scored days
  were consecutive. With gappy or sparse measurements the default
  (`least_squares`) counted too few independent values, so its ranges were too
  wide (for measurements every other day at ρ = 0.86, about 1.4 times), and
  `likelihood: "exact"` treated the days on either side of a gap as unrelated,
  so its ranges were too narrow. Both now use the actual spacing (METHODS §12).
  For complete daily data the effective number of values changes only by an
  end-of-record term of about 0.3%.
- **The mean error by month leaves out the unscored warm-up days.** In
  gap-tolerant mode and for files shorter than a year, the first
  `warmup_drop_days` of each segment or file are not scored, but
  `bias_by_month_*` included them. A segment that starts on a measured day
  starts at that measurement, so these days pulled the reported seasonal
  error towards zero. They are now left out, as from the scores. The
  calibration's table also no longer drops a month that the record covers
  but whose first days are unscored. `filled_water_temperature_*.csv` gets
  the `warm_up` column, so the model's still-settling values are marked.
- **The local search after DE no longer stops on a runaway parameter set.** A
  simulation that ran away scored minus infinity; L-BFGS-B's finite-difference
  slope was then undefined (SciPy's "invalid value encountered in subtract")
  and it stopped, keeping the DE result without a message. Such sets now get
  the same large finite penalty as a set without a score, and an early stop is
  reported.
- **The stability checks include simulated zero-flow days.** With
  `min_theta_floor`, versions 4 and 8 divide by the floor raised to a4 on
  zero-flow days, so B can be hundreds of times larger there. The growth
  check already included them; the share of days above the integrator's
  limit and the reported largest B left them out. Both now include them.
- ⚠ **`scenario.aggregate` gives no value for a partial period.** A week or
  month that the dates covered only in part (at either end of the file), or
  that included days without a simulated value (gaps), was computed from the
  days it had, without a message: a 10-day file gave a 7-day and a 3-day
  "week", and a monthly sum over 12 days of July. Such a period is now NaN,
  with a warning. `min_days=N` accepts periods with at least N days with a
  value, and `return_periods=True` also returns each period's label (METHODS
  §13).
- ⚠ **Qmedia includes zero-flow days when the model simulates them.** It
  averaged only the days with discharge above zero; the original Fortran
  averages every day with a value. With zero-flow days (version 7, or
  `min_theta_floor`), Qmedia was larger than the mean discharge (25% for a
  river dry a fifth of the time). It now matches the Fortran. Each earlier
  calibration was self-consistent, and FORWARD runs keep the Qmedia recorded
  in `calibration_metadata.json`; calibrating such a record again gives a
  different Qmedia and different parameters (METHODS §4).
- **The day-of-year water temperature is averaged by calendar date.** In
  gap-tolerant mode a segment that starts without a measurement starts from
  the average for that date. After 29 February a leap year's day numbers are
  one ahead, so it averaged, for example, 1 March of leap years with 2 March
  of other years (up to about 0.15 °C off in spring and autumn, within the
  unscored warm-up days). 1 March is now averaged with 1 March, and
  29 February has its own value (METHODS §10).
- ⚠ **DE-MCMC refuses `objective_function: KGE`.** It found the best fit by
  KGE but sampled the uncertainty with a least-squares likelihood, so the
  reported best parameters and their ranges described two different fits,
  without a message. It now stops with an error suggesting NSE or RMS (which
  are least squares and agree with the likelihood). KGE remains available for
  DE, PSO, LATHYP and cross-validation.
- **LATHYP** started from a best score of −999, so if every sample scored
  lower (NSE can be far below −999), it returned the all-zero start
  parameters. It now keeps the best finite score, and stops with an error if
  no sample has one.
- The warnings about ρ (too few pairs, ρ at its limit of 0.99) are printed like
  every other warning, so they now appear in `summary.md` and
  `RunResult.messages`.

### Removed
- Six Python wheel files committed to the repository root by mistake (about
  29 MB); `*.whl` is now ignored.
- ⚠ **`calendar: "360_day"`.** It never worked: a file with genuine 360-day
  dates (30 February) was refused when its dates were read, and relabelling
  the rows with ordinary dates put months and years out of step with the
  model's seasons by about 5 days a year, so monthly scoring, cross-validation
  years and monthly or yearly results described the wrong part of the year,
  without a message. It is now refused with an explanation. Convert such files
  to the standard calendar first; USER_GUIDE §5 shows how with xarray.

### Documentation
- Example 04: "Does the model version matter?" repeats the abstraction with
  versions 4, 7 and 8 (`compare_versions.py`). Versions 7 and 8 agree; version
  4, in which discharge changes only the response speed, gives no change in
  the seasonal means. The section explains why, and what it means for a
  scenario's uncertainty.
- Example 04: "Other flow changes" (`flow_regimes.py`) adds 30% of the flow,
  and adds or takes 30% on the lowest or highest 10% of flows only. Corrected
  the README: the largest single-day warming is in winter and spring at
  above-median flows, not on low-flow days.
- "Differs from zero" (`Significantly_Diff_From_Zero`) is described as what it
  is: zero lies outside the central 95% credible interval, the Bayesian
  counterpart of a 5%-level test, not a p-value.
- Paired scenario differences: the random error does not cancel exactly on days
  a series is held at `Tice_cover` in one run only (METHODS §13, User Guide §12).
- METHODS §11: the yearly-statistics summary reports the 50%, 80%, 90% and 95%
  ranges and `prediction_interval`, not only 50% and 90%. METHODS §8: a PSO
  particle at a bound is not scored in that iteration.
- Corrected the 60-day row of the ρ table in METHODS §12 (0.61–0.68) and the
  weekly-ρ summary in UNCERTAINTY §5 (within 17%, not 10–15%).
- README: the Fortran comparison tests need `gfortran` and the submodule.
- Validation suite rerun on 0.5.1: 12 of 17 checks pass (V4, V5, V9, V10 and
  V14 do not). README, USER_GUIDE, METHODS, UNCERTAINTY, PUBLISHED_RESULTS and
  validation/README quote the new numbers.
- METHODS §12: a seasonal error size was tested by cross-validation on the
  Swiss rivers and not adopted (worse on the hottest days for version 8).
- Validation: V6 writes `noleap` dates without 29 February, and V8 calibrates
  with the ice floor of its scenario runs, as the new checks require.
- METHODS §7 and USER_GUIDE §8: the scores in `goodness_of_fit_*.csv` are
  computed on the scored values (daily values, or weekly or monthly means).
- METHODS §10 and §13: how a gap-tolerant FORWARD run starts each segment
  (at rest under its first day's conditions), and what that means for a
  paired difference in the first days of a segment.
- Examples 01–08 run their steps from Python with `pyair2stream.run` instead
  of starting the command line, and use the result it returns (scores, output
  folder; example 05 catches the `ValueError` of a run that stops on bad data).
  Their READMEs show the Python calls; the command line still does the same.

## [0.5.0] - 2026-10-05

### Added
- ⚠ **A stricter stability check for RK4, RK2 and EUL.** Before simulating, the
  package now also works out from the B series how much a difference in the
  simulated temperature (from the start value, rounding or the inputs) can grow
  over a stretch of days, and stops the run if it can grow more than
  `stability_max_growth` times (new setting, default 100). The equation is
  linear in water temperature, so this follows exactly from B:
  `model.step_amplification` gives what one step of each integrator does to a
  difference, and `model.largest_growth` the largest product over a stretch of
  days; `stability_report` returns it (`max_growth`, `growth_stretch`) and the
  warning names the stretch. Why: the share of days above the limit (stop
  above 10%) let through runs that went wrong. With the Swiss rivers' published
  parameters, `RK2` on the Rhône (version 7, 2015 parameters) was 0.99 °C off
  the equation with B above its limit on 4.2% of days (a difference could grow
  800,000 times), and `RK4` with the Mentue's flows doubled 0.50 °C off; the
  0 °C floor kept both below the 60 °C divergence check
  ([example 09](examples/09_integrator_stability/README.md)). `CRN` and `EXP`
  are not affected.
- **`pyair2stream.run(config)`: run from Python** exactly as the command line
  does, with a settings file or a dict, and get the results back: the best
  parameters, the scores, the warnings and notes, the output folder and its
  files (USER_GUIDE §7.2). `verbose=False` runs silently; errors raise
  exceptions. The command line now calls it.
- **`summary.md` in every output folder**: one page with the settings, the
  data used, the scores, the parameters (flagging any on a bound), the
  uncertainty, every warning and note the run printed, and what each output
  file is.
- **`pyair2stream.plots`: ready-made figures** for simulation ensembles
  (USER_GUIDE §12). `prediction_range` draws the median and range of the
  simulations day by day, optionally as 7-day means (computed in each
  simulation first), with the measurements and a limit. `change` draws the
  difference between scenarios by day, month or year. `yearly_statistic` draws
  a yearly statistic year by year against a limit, with the chance of
  exceeding it. Examples 03, 04 and 08 now make their figures with them.
- **`filled_water_temperature_<period>.csv`**: the measured water temperature
  with the model's values on the days without a measurement, a `source` column
  saying which, and the prediction range after DE-MCMC or a FORWARD run with
  intervals.
- ⚠ **A cross-validated check of yearly statistics**, written by every
  cross-validation run (`cv_yearly_statistics.csv`,
  `cv_yearly_statistics_summary.csv`; docs/METHODS.md §11). For each held-out
  year it simulates the highest daily mean, the highest 7-day mean and the
  number of days above a threshold 1,000 times, from that fold's calibration and
  error model, and records where the measured value fell. The summary gives how
  often the 50% and 90% ranges held and the model's mean error in each
  statistic, with a 95% interval. New options: `cross_validation.threshold` and
  `cross_validation.season_months`. Why: in years not used for calibration, the
  model's error on the hottest days is not always its typical error (on the
  Mentue, version 8's simulated yearly peaks were 0.6–0.8 °C too high), and
  uncorrected 90% ranges for yearly statistics held in only 73–92% of 48 held-out
  years per version on the Swiss rivers (validation V11).
- `scenario.correct_statistic`: corrects a simulated yearly statistic by the mean
  cross-validated error, with that mean's uncertainty (docs/METHODS.md §13). With
  it, the 90% ranges held in 85–94% of held-out years (V11). Example 03 now uses
  the check and the correction.
- `scenario.year_statistics` (the three yearly statistics, defined as in the
  check), `scenario.pit`, `scenario.central_range` and `scenario.inside_range`.
- **Any interval level, checked at every level.** `uncertainty_options.prediction_interval`
  (default 90) now also sets the ranges of the cross-validation check, whose
  summary reports coverage at 50%, 80%, 90% and 95% as well;
  `cv_interval_coverage.csv` gives the share of held-out days and 7-day means
  inside the interval at each of these levels. New
  `uncertainty_options.parameter_interval` (default 90) sets the level of the
  parameter intervals: the jackknife rows of `cv_results.csv` (90% before) and
  the MCMC summary `parameter_significance_*.csv` (⚠ 95% before; its columns are
  now named after the level). Its "differs from zero" column stays a test at the
  5% level. The validation tests coverage at 50%, 80%, 90%, 95% and 99% (V4, V5,
  V9, V10, V11): on synthetic data intervals hold at every level; on the Swiss
  rivers daily intervals hold from 50% to 95% over 48 held-out years per version,
  but ⚠ 99% daily intervals held only 98.0–98.2% of days (real errors have
  heavier tails than the normal distribution assumed), and in the later
  validation years 95% intervals held 91–95% (V5).
- Validation V11 (the check and the correction over 48 held-out years per
  version), and part C of V9 (the correction from cross-validation of the
  calibration years, applied to the later years).
- [docs/UNCERTAINTY.md](docs/UNCERTAINTY.md): every uncertainty statistic and
  test explained for water quality scientists (what, when, why, how, what it
  rests on in the literature, and how to defend it), with figures drawn by
  `docs/figures/make_uncertainty_figures.py`. A test checks that every link in
  the documentation resolves.
- Validation V12: does the cross-validation's design flatter the model? It
  hides a held-out year's water temperatures and predicts the year from its own
  air temperature and discharge, the standard design (docs/METHODS.md §11 now
  explains why, with references). Over 96 held-out river-years, hiding the
  inputs from the calibration too changed no year's RMSE by more than
  0.007 °C (against gap-tolerant mode with the inputs kept), and a 60-day
  buffer around the year by no more than 0.008 °C.
  Calibrating on earlier years only was as accurate, but its 90% intervals held
  on 87.1% of days against 89.6%: for predictions of future years, quote the
  later-years tests (V5, V10) as well. Jackknife parameter intervals depend a
  little on the optimizer: another seed alone changed their typical width by a
  factor of 0.65–1.06 (0.35–1.55 before the DE stopping rule was fixed); check
  poorly determined parameters with a second `random_seed`. `validation/run_all.py --only` now keeps the other
  checks in `REPORT.md`.
- Validation V13: the parameters and errors of the first air2stream paper
  (Toffolon and Piccolroaz, 2015), transcribed to
  `data/switzerland/published/Toffolon_Piccolroaz_ERL2015.csv`. With RK4 all
  30 published errors are reproduced within their rounding (with
  Crank-Nicolson they are missed by up to 0.32 °C: the 2015 results used RK4,
  the 2016 results Crank-Nicolson), and DE calibration with RK4 returns the
  published parameters in all 15 cases. The paper's stated Rhône periods
  (1984–2003 / 2004–2013) are a misprint for the distributed split.
- Validation V15 and `data/british_columbia/`: the dataset of Callahan and
  Moore (2025, *Hydrological Processes* 39(1), e70033; Zenodo,
  https://doi.org/10.5281/zenodo.14502248, CC BY 4.0), with the parameters,
  inputs and simulated water temperatures of air2stream for 23 rivers in
  British Columbia. Given their parameters and inputs, pyair2stream computes 45
  of the 46 published simulated series to within 0.00013 °C on every day, and
  its calibration fits every station at least as well. The 46th, a
  calibration record starting on 1 November 2012, was run by its authors as if
  it started on 1 January (the original program reads records by row); read
  that way, it is reproduced to 0.00001 °C. The published parameters are not
  where pyair2stream's calibration lands (same values at none of 23 stations),
  but where its DE-MCMC sampler converged (16 stations, with chains of up to
  100,000 steps), 115 of 128 published values lie inside its 90% intervals.
  The exceptions are stations 08HA002 and 08KH006, whose published
  calibrations are far from the best fit: recalibrated, they predict
  2021–2022 with RMSE 0.75 °C instead of 1.09 °C, and 1.10 °C instead of
  1.18 °C.
- Validation V16: how many years of data a calibration needs. Each Swiss
  river was calibrated on 1, 2, 3, 5 and 10 consecutive years (up to six
  placements of each) and on its whole record, and every calibration predicted
  the same later years. With 3 or more years, version 8's median RMSE was
  within 0.034 °C of the whole record's; a single unusual year cost up to
  0.17 °C.
- Validation V17: air2stream against four regressions of water temperature on
  air temperature (the day's, averaged, an S-curve, and averaged with
  discharge), all fitted on the same years, on the 3 Swiss and 23 British
  Columbia rivers. In held-out years, version 8's daily RMSE was below the
  best regression's on 23 of 26 rivers (medians 0.74 against 0.89 °C, and 0.96
  against 1.17 °C). On yearly peaks, the hottest days and the 2021 heat dome
  its lead was smaller (better on 14 of 23 British Columbia rivers).
- [docs/PUBLISHED_RESULTS.md](docs/PUBLISHED_RESULTS.md): the published
  air2stream results pyair2stream reproduces (Toffolon and Piccolroaz, 2015;
  Piccolroaz et al., 2016; Callahan and Moore, 2025), the errors found in each
  publication, and the conventions of the original program behind them.
- Validation V14: prediction intervals on the hottest days of held-out years.
  On the 10% of days predicted to be hottest, version 8's 90% intervals held
  on 91% of days; ⚠ version 5's on 84%, because it predicted those days about
  0.5 °C too warm. Checking intervals only on the days with the highest
  measurements is a biased test: there even a correct 90% interval is exceeded
  on 14.5–21.4% of days.

### Changed
- ⚠ A FORWARD run with prediction intervals refuses a DE-MCMC chain fitted with
  another model version, integrator or `Qmedia`. DE-MCMC now records them in the
  chain's `_meta.json`; chains from 0.4.2 or earlier cannot be checked, and a note
  says so.
- The README, the User Guide and the example READMEs are rewritten in plain
  language for new users, with shorter sentences and a clear path: prepare the
  data, write the settings, run, read the results. New: what to check first in
  the outputs (USER_GUIDE §8), how to choose calibration and validation years
  and how to build a daily file from raw data (§5), and where to get help. The
  README's summary of the validation is shorter; the evidence is unchanged in
  `validation/REPORT.md`.
- The weekly error persistence (`rho_timescale: "weekly"`) is documented in
  full: what it is, why it is used, how it is estimated and used, what it
  changes, the evidence, when to use the alternative, and answers to likely
  questions and criticisms (docs/UNCERTAINTY.md §5; docs/METHODS.md §12, "Error
  persistence"). Five new figures (`docs/figures/U15`–`U19`, drawn by
  `make_uncertainty_figures.py --rho`) show how the two estimates are made, the
  conversion from week-to-week correlation to ρ, simulated errors with each ρ,
  how four single-ρ choices reproduce the real errors from 1 to 90 days on the
  three Swiss rivers, and the validation evidence. The later figures of
  UNCERTAINTY.md are renumbered. METHODS no longer quotes a fast/slow split of
  the error variance that a reproducible fit did not confirm for version 5 on
  two rivers; it quotes the measured week-to-week correlation instead (0.52–0.81,
  against 0.25–0.51 implied by the daily ρ).
- Continuous integration also tests Python 3.14, the newest stable release
  (3.9, 3.12 and 3.14).
- ⚠ **Data checks: one checker for every file, and the validation file before
  calibrating.** `pyair2stream.data_checks.check_table` now checks every file a
  run reads (the calibration file, a FORWARD scenario file and the validation
  file), and the pre-analysis report uses it too. The validation file is checked
  right after the calibration file, before any calibration: a problem in it used
  to stop the run only after the calibration and MCMC had finished (103 s in a
  test with example 02; hours with long chains), with no plots written. Every
  message names the file, the column and the first line concerned: a date with
  no row, a repeated date, dates out of order, a blank or unreadable date, text
  that is not a number (with a hint for decimal commas), a column name with a
  space, and the first missing day of a gap. New errors: a calibration or
  validation file without a `T_water` column or without any measurement (before:
  "n_dat is 0 after aggregation", for validation only after the calibration). A
  FORWARD file shorter than a year is now named as a scenario file (the 365-day
  minimum is now documented). New warnings: measured validation days that are
  also measured calibration days (the validation score is then not independent),
  and a validation file in a cross-validation run, which does not use it.
- `analyze_timeseries` makes exactly the checks a run makes, with the same
  settings, and its report starts with "A run would accept this data" or "A run
  would STOP on this data" and the reasons. It counts dates with no row as
  missing days (it used to report "0 missing" for a file with 10 rows deleted).
  Its default is now `gap_tolerant=False`, as in a run. New arguments: `period`,
  `calendar`, `min_theta_floor`, `source`; new summary keys: `errors`,
  `warnings`, `run_would_stop`, `missing_dates`.
- `merge_timeseries` and `read_and_resample` report what they cannot use: rows
  whose time cannot be read (they used to be dropped silently), values of `-999`
  (now treated as missing; they used to be averaged in), and days with fewer than
  half the usual number of readings. Text that is not a number stops them with a
  message naming the file, column and line. New options: `na_values` (per file)
  and `min_readings_per_day` (days with fewer readings are left blank).
- Gap-tolerant runs now also say when `warmup_drop_days` is much longer than
  the fitted model needs. The note gives a warm-up of about three relaxation
  times, and how many more measured days it would score (USER_GUIDE §10).
- **Examples.** Example 05 (gaps) is expanded, with six figures: checking the
  data first; missing water temperature filled by the model (July-August 2006
  hidden: RMSE 0.44 °C against the hidden measurements); interpolation across a
  three-week air temperature gap; and the stretches gap-tolerant mode scores.
  Its new `gap_study.py` tests when gap-tolerant mode works (about 130
  calibrations). For gaps of a month to a year, gap-tolerant mode changed the
  calibrated model least (at most 0.07 °C in the predictions for other years,
  against up to 1.5 °C for a straight-line fill and 0.16 °C for the seasonal
  average). For scattered one-day gaps, a warm-up of about three relaxation
  times (4 days on the Mentue, 2–11 days on 26 rivers) doubles the days scored
  with 5–10% of days missing; a 0-day warm-up flatters the reported fit. New
  example 07 prepares input files from
  raw logger files (merge, check, fill, split, run). New example 08 projects a
  warmer climate (+2 °C air, with and without 20% less summer flow), with paired
  changes and checked and corrected yearly peaks. Example 06 adds a sensitivity
  analysis. The examples index maps tasks to examples.
- **Example 09: integrator stability.** The B series (`compute_B_series`) of
  every model version with the 30 published parameter sets of the three Swiss
  rivers; each integrator's amplification factor, measured through the package;
  the B-series (Butcher trees) behind the limits 2 and 2.785; every integrator
  with every parameter set against a fine-step solution, with the package's
  checks; scenario flows from 0.1 to 3 times the record. It shows that a run
  can be unstable without blowing up (the 0 °C floor holds it, and only the B
  check stops it), that some wrong runs are only warned about, that the RK4
  calibration of the Dischmabach's version 5 (2015) relies on RK4's behaviour
  just under its limit, and how to compute, from the B series, how much a
  difference can grow over a stretch of days.

### Fixed
- ⚠ **DE calibration could stop a third of the way through, on a worse fit.**
  It used SciPy's default stopping rule: stop once the population's scores
  agree to within 1% of their mean. For NSE (about 0.98) that allows a spread of
  0.01, ten times the difference between a good and a poor fit. The local polish
  then ended at the best member's nearest optimum, which could be a worse fit
  with very different parameters. In 125 calibrations of the Mentue with gaps,
  4 ended worse by 0.0009–0.0029 in NSE, with `a5` = 5–11 instead of 2.5,
  after about 30 of 100 generations. On the 23 British Columbia rivers of
  validation V15 it cost more: 12 calibrations had ended on a worse fit, by up
  to 0.09 °C in RMSE. Fold calibrations that stopped early at scattered points
  had also made the cross-validation (jackknife) parameter intervals about
  twice as wide as they are. The rule is now `optimization.tol` (default
  0.001), which found the best fit in all 125 Mentue calibrations.
  Calibrations take about twice as long. DE-MCMC (its starting fit) and
  cross-validation folds use the same rule. In the eight examples, which had
  converged, best-fit parameters moved by at most 0.007 and simulated
  temperatures by at most 0.008 °C. Results drawn from MCMC samples moved
  slightly more, because the chain starts from the fit: example 03's
  corrected probabilities went from 0.59/0.33/0.12 to 0.57/0.34/0.14. The
  examples and their figures are rerun. The whole validation suite is rerun
  with the fix: the same 11 checks pass and the same 4 (V5, V9, V10, V14)
  miss some criteria, for the same reasons. Most numbers moved by a few
  tenths of a percentage point. The exceptions show how much the early stop
  had cost: in V12, the design differences it had seemed to show were mostly
  optimizer scatter (hiding a held-out year's inputs changed no year's RMSE by
  more than 0.007 °C, against 0.034 °C before), and in V15 the jackknife
  intervals are half as wide. The full suite now takes several hours; run it
  in parts with `--only` where jobs are limited in length.
- Monthly scoring (`time_resolution: "1m"`) of a 360-day-calendar record longer
  than about 60 years stopped with `IndexError`.
- Documentation errors: example 02 gave the parameter ranges as 95% ranges
  with old values (they are 90% ranges: `a5` 2.02 to 4.24); the code in
  examples 03 and 04 and in USER_GUIDE §12 used paths and names that did not
  run as written; `full_simulation_*` outputs were described as covering the
  whole record (they cover the calibration file, on every day);
  docs/METHODS.md §6 and USER_GUIDE §9.1 called all published parameters
  Crank–Nicolson parameters (those of Toffolon and Piccolroaz, 2015, are RK4
  parameters); example run times are updated.

## [0.4.2] - 2026-10-05

### Fixed
- ⚠ DE-MCMC with weekly or monthly scoring (`time_resolution` `Nw` or `1m`) and
  the least-squares likelihood (the default since 0.4.1) applied the daily
  effective sample size n(1 − ρ)/(1 + ρ) to the weekly or monthly means. Means
  of blocks of days are much less correlated from block to block than days are,
  so parameter intervals and prediction bands were too wide (parameter
  intervals by a factor of 1.6–4.4 for ρ = 0.5–0.95). The likelihood now uses
  the exact factor for block means of AR(1) errors, n/n_eff = 1 + 2·r_b/(1 − ρ^m)
  (docs/METHODS.md §12), recorded as `likelihood_variance_factor` in the
  chain's `_meta.json`. Daily scoring is unchanged. The methods documentation
  said ρ played no part with weekly or monthly scoring; that held only for the
  exact AR(1) likelihood, which now warns that it treats block errors as
  independent.
- A configuration section left empty, for example `uncertainty_options:` with
  every line under it commented out, stopped with `AttributeError`. It now
  means the defaults, as when the section is absent.

### Changed
- ⚠ **ρ, the error persistence behind DE-MCMC intervals and FORWARD
  probabilities, is now estimated from week-to-week persistence by default**
  (`uncertainty_options.rho_timescale: "weekly"`). The previous estimate, the
  correlation of consecutive days' errors, is still available as
  `rho_timescale: "daily"`. Model errors have a fast part (days) and a slow part
  (weeks to a season); matched to consecutive days, ρ ignores the slow part, so
  bands for weekly to seasonal quantities (a 7-day mean, a yearly peak, the
  probability a limit was exceeded) were too narrow and the interval for the
  seasonal timing parameter `a7` was about 1.5 times too narrow in the
  known-truth test. On the Swiss rivers, in years not used for calibration,
  90% bands for 7-day means now held 89–94% of observed values (83–88% before),
  and version 8's 90% ranges for yearly statistics 73–93% of river-years
  (67–87% before). The weekly estimate is the larger of the consecutive-day ρ and the ρ
  that reproduces the correlation of 7-day mean errors one week apart. It falls
  back to the consecutive-day ρ when fewer than 20 weeks of scored errors are
  available. The reasons, in theory and in the validation, are in
  docs/METHODS.md §12.
  Daily bands barely change. Bands for weekly and longer quantities, and
  intervals for the parameters, widen where the errors have a slow part; the
  intervals of the fast-acting parameters (`a2`, `a3`) are wider than they need
  to be, as they were with the daily ρ. Prediction intervals and probabilities
  from DE-MCMC and FORWARD runs change; rerun them. A FORWARD run that reuses a
  0.4.1 chain keeps that chain's ρ, recorded in its `_meta.json`.
- The exact AR(1) likelihood (`likelihood: "exact"`) always uses the
  consecutive-day ρ, which is what it models; `rho_timescale` then sets only the
  ρ of the error added to predictions. The chain's `_meta.json` records both
  (`rho`, `rho_likelihood`) and `rho_timescale`.

### Added
- ⚠ A warning when a simulation is physically implausible in a way its score
  may not show: the relaxation rate B is negative on some day, or the daily
  simulation zigzags from one day to the next (checked after calibration,
  before DE-MCMC sampling and in FORWARD runs). Weekly or monthly means cannot
  see a zigzag: with the authors' bounds, which allow a negative `a2` and `a3`,
  9 of 30 weekly-scored calibrations of version 5 on synthetic data ended on
  such a parameter set, with daily errors of about 11 °C and weekly means that
  fit (validation V4, case J). **If you calibrated on weekly or monthly means,
  check your parameters**, and set the minimum of `a2` and `a3` to 0
  (docs/METHODS.md §7).
- A warning when ρ reaches its limit of 0.99, which usually means a systematic
  error such as a seasonal bias; and a note when a FORWARD run reuses a chain
  whose ρ was estimated at another time scale than the run's `rho_timescale`
  (for example a 0.4.1 chain, whose ρ came from consecutive days).
- `bias_by_month_<period>_*.csv`/`.png` (calibration and validation) and
  `cv_bias_by_month.csv`/`.png` (cross-validation, held-out years): the mean
  error by calendar month, season and year with a 95% interval from the
  year-to-year spread, to show a bias in one season that a whole-year score
  hides (docs/METHODS.md §7). Cross-validation folds now keep their dates
  (`FoldResult.dates_held_out`), and `cross_validate(..., return_folds=True)`
  also returns the folds.
- Validation V1 part B: the calibration score (RMS, NSE, KGE) and the weekly and
  monthly averages it uses agree with the original Fortran, with and without
  gaps in the record and for two values of `prc`.
- Validation V9: probabilities that a yearly statistic exceeded a limit. They
  come true as often as stated on synthetic data; on the Swiss rivers version 8's
  beat going by past years, but their 90% ranges held in only 73–93% of years,
  and version 5's did no better than past years for the yearly peaks.
- Validation V10: calibrating on the coolest (or highest-flow) years and
  predicting the warmest (or lowest-flow) ones cost at most 0.07 °C of RMSE;
  version 5 does not suit the Rhône whichever years it is calibrated on.

## [0.4.1] - 2026-10-04

### Fixed
- Weekly or monthly scoring (`time_resolution` `Nw` or `1m`) with `prc: 0` stopped
  with `ZeroDivisionError` when a week or month had no observation. `prc` must
  now be above 0 and at most 1, and a block without observations is never scored.
- Gap-tolerant cross-validation scored the first `warmup_drop_days` of a segment
  that starts inside a held-out year (after a real gap in the forcing), which
  calibration and validation do not score. These days are now excluded, and
  `n_obs_held_out` counts the days actually scored. Runs without gaps are
  unchanged.

### Changed
- ⚠ **DE-MCMC now uses the least-squares likelihood by default**
  (`uncertainty_options.likelihood: "least_squares"`), widened for the
  autocorrelation of the errors by the effective sample size n(1 − ρ)/(1 + ρ).
  The previous exact AR(1) likelihood is still available as `likelihood:
  "exact"`. On real rivers the exact AR(1) likelihood moved the parameters away
  from the best fit, so its prediction bands were centred on slightly worse
  predictions (validation V5: band centres up to 0.11 °C from the best fit's,
  against 0.01 °C with the new default). The new default stays on the best
  fit, its parameter intervals contained the truth at least 90% of the time for
  versions 5 and 8 in the known-truth test (version 8: about 75% before), and
  its 7-day mean bands held better on real rivers (83–88% against 76–88%).
  Prediction intervals and probabilities from DE-MCMC and FORWARD runs change;
  rerun them.

### Added
- A warning when `T_air` is outside −60 to 60 °C or `T_water` outside −2 to
  50 °C, which usually means a missing-value code other than `-999` (such as
  `-99` or `-9999`) or a unit error. The values are still used as given.
- A clearer message when a gap-tolerant run's file has no water temperatures.
- Validation: one full report per check (`validation/reports/`), with figures;
  V2 compares the published parameters with 90% intervals around the same
  least-squares estimator (part F); V4 and V5 test both likelihoods.

## [0.4.0] - 2026-09-25

A correctness review found several defects that gave wrong results **without
any error**. If you used an earlier version, check the items marked ⚠ against
your runs.

### Fixed
- ⚠ **`-999` in `T_air` was used as an air temperature of −999 °C** in the
  default (non-gap-tolerant) mode, pulling water temperature to 0 °C. `-999` is
  now treated as missing everywhere, like an empty cell (so an incomplete `T_air`
  or `Discharge` now stops with an error, as documented).
- ⚠ **FORWARD runs used non-zero values of unused parameters** in
  `parameters_forward` with the default `CRN` integrator (e.g. `a6` for version
  3), changing results by up to several °C. Unused parameters are now always zero.
- ⚠ **Validation plots showed the calibration period's prediction band**,
  titled as a prediction interval. Bands are now matched by date and drawn only
  where they were computed; a FORWARD run uses its own band.
- ⚠ **`R2` in `goodness_of_fit_*.csv` and plot titles was actually NSE.** Both
  are now reported: `NSE`, and `R2` as the squared correlation.
- ⚠ **FORWARD runs not starting on 1 January** began with a wrongly phased
  warm-up year (2–3 °C error in the first days, fading over weeks).
- ⚠ **Gap-tolerant cross-validation** computed the NSE denominator from slightly
  more days than it scored, inflating NSE.
- ⚠ **Prediction intervals with weekly/monthly `time_resolution`** added daily
  noise with the (smaller) spread of weekly/monthly means. They now use the
  daily residual spread (no change at `1d`).
- **DE-MCMC was not reproducible** with `random_seed` set (the sampler's random
  generator was not seeded).
- DE calibration no longer prints `RuntimeWarning: overflow encountered in
  square`. It came from SciPy's convergence test when some trial parameters make
  the simulation run away; the search itself is unchanged.
- Saved ensembles (`save_ensemble`) held values near −999 on gap days; now NaN.
- A FORWARD run overwrote `calibration_metadata.json` when it shared the
  calibration's output folder; FORWARD runs no longer write this file.
- The sensitivity plot's unit label was wrong by a factor of 100 (the index is
  °C per 100% change in the parameter).
- DE now keeps its own best result if the L-BFGS-B polish ends worse.
- Invalid `version`, `run_mode`, `integrator`, `objective_function`, bounds that
  are not 8 values or have min > max, and `time_resolution` values such as `2m`
  (silently treated as monthly) are now rejected with a clear message. The
  optimizers refuse to run when no parameter is free (e.g. bounds missing).
- Messages no longer point to documents that do not exist.
- ⚠ **Paired scenario differences carried two independent sets of random
  error**, one from each run, so the band of a difference was much too wide
  (for two identical scenarios on the Mentue, which should differ by exactly
  zero, the difference had a standard deviation of about 0.7 °C). Each parameter draw now gets the same error in both runs, and it
  cancels.
- In AR(1) FORWARD runs, ρ was re-estimated from the observations being
  predicted when there were any. It now comes from the calibration, like σ.
- A `validation_data` path that does not exist (for example a typo) silently
  skipped validation; it now stops with an error.

### Added
- Prediction-interval **coverage check**: the share of observed days inside the
  band is printed and saved in the `_meta.json` sidecar.
- Gap-tolerant runs warn when `warmup_drop_days` is too short for the calibrated
  model to forget each segment's approximate start value.
- `goodness_of_fit_*.csv` now also reports `N` and `NSE`.
- A `DE-MCMC` run with `cross_validation.enabled` now warns that the block is ignored.
- **Validation suite** (`validation/run_all.py`, results in
  `validation/REPORT.md`): Fortran equivalence on real inputs, the published
  results and parameters of Piccolroaz et al. (2016) (including runs of the
  original program's own calibration, with Crank–Nicolson and with RK4),
  known-truth recovery, interval
  calibration, real-river prediction, numerical accuracy, gaps, and exact
  workflow and scenario answers.
- **Parameter confidence intervals from cross-validation**: `cv_results.csv`
  now includes delete-one-year jackknife rows (`jackknife_se`,
  `jackknife_90_lower`, `jackknife_90_upper`). In validation (V4) they contained
  the true parameters 83–94% of the time for every model version; the plain
  spread between folds (`std`), by contrast, is far too small to use as an
  uncertainty (35–56%).
- FORWARD runs without `parameters_forward` use the calibrated parameters in
  `paths.calibration_metadata`, so they need not be copied by hand.
- The FORWARD ensemble's `_meta.json` records the noise model, σ and ρ used.
- A note is printed when `RK4`, `RK2` or `EUL` is selected: with a one-day step
  they can be inaccurate even when stable.
- The Fortran comparison tests now include discharge that varies from day to day.

### Removed
- **`run_mode: "DE-CV-MCMC"`.** It ran a cross-validation only to choose where
  the MCMC sampler starts, and gave the same parameter and prediction intervals
  as `DE-MCMC` (to within 1.5% of their width on the Mentue; validation report
  at commit b48b6dc) while taking longer. A config that asks for it now stops
  with a message pointing to `DE-MCMC`. Cross-validation itself is unchanged;
  note that the spread of its parameters is not a confidence interval.

### Changed
- **PSO calibration is about 4 times faster.** The data were sent to a worker
  process with every particle evaluation, which cost more than the model run
  itself; each worker now receives them once. Results are unchanged. A
  500-particle, 500-iteration calibration of the Mentue takes about 30 s on 4
  cores (the original Fortran: about 40–70 s on one core, depending on how it
  is compiled).
- ⚠ **The default `noise_model` is now `"ar1"`** (was `"iid"`). Real model
  errors persist from day to day; with `"iid"`, 90% intervals for 7-day means
  contained only 39–62% of observed values on the Swiss rivers, against 76–88%
  with `"ar1"` (validation V5). Daily intervals are about the same width
  either way. Set `noise_model: "iid"` to get the previous behaviour.
- ⚠ **DE-MCMC sampling.** The sampler uses the differential-evolution move
  instead of emcee's default stretch move (3–4 times faster on air2stream's
  correlated parameters). It runs until converged (at least 50 autocorrelation
  times and split-R̂ below 1.01) or until `mcmc_steps`, which is now a maximum
  with default 20,000 (was a fixed 1,000, usually far too short). If it has not
  converged it stops with an error (`strict_convergence: true`, new default)
  instead of warning. The saved chain is thinned. Intervals from earlier
  versions' default runs were often based on unconverged chains.
- **Examples replaced** by six worked examples on the Mentue (quickstart,
  uncertainty, compliance, scenario, gaps, cross-validation). The old examples
  were removed: several no longer matched the code, and the Hopelands data had
  no recorded source or licence.
- The Swiss river data moved to `data/switzerland/`, with their source, licence
  and checksums.
- Documentation rewritten for clarity: README, USER_GUIDE, and a single
  step-by-step methods description, `docs/METHODS.md`, which replaces the five
  separate topic documents in `docs/`.

Entries below cite review reports under `docs/audit/`, which have since been
removed from the repository (they remain in the git history).

## [0.3.0] - 2026-08-28

Three defects found during a follow-up audit targeting the water-abstraction and
climate-projection scenario studies: running a fitted model on discharge different
from calibration, and propagating parameter uncertainty into a paired scenario
comparison.

### Fixed
- **`Q == 0` no longer crashes or silently mis-simulates, in every integrator**
  (`model.py`, `model_numba.py`, `io.py`, `config.py`). For versions 4, 7, and 8,
  discharge only enters the ODE through `theta = Q/Qmedia`, with `theta ** a4` as a
  divisor. At `Q == 0` this either raised a bare, uncaught `ZeroDivisionError`
  (`a4 > 0`) or silently evaluated to `inf`, collapsing that day's (and every
  subsequent day's, in the same segment) simulated temperature towards zero with no
  error, no NaN, and no warning (`a4 < 0`, the sign optimizers empirically tend to
  select) -- undetectable by `check_numerical_divergence`, since the resulting value
  stays inside the plausible temperature range. This affected both a naturally-
  occurring zero-flow day in the calibration record (crashing DE calibration the
  first time it sampled a positive `a4`) and a `FORWARD`-mode scenario discharge
  file (naturalised flow, climate projection). `read_Tseries` now raises a clear
  `ValueError` naming the offending index/date and count for both the calibration
  and scenario record, before any parameter vector or integrator is involved. A new
  opt-in `min_theta_floor` config key clamps `theta` away from zero by a small,
  documented epsilon instead, applied consistently across every integrator
  (`CRN`/`RK2`/`RK4`/`EUL`/`EXP`) and between calibration and `FORWARD`/scenario
  runs. Versions 3/5 (which never evaluate `theta`) are unaffected; no new
  restriction was added for them. Gap-tolerant mode's existing (heavier) handling
  of `Q <= 0` days -- excluding them from every segment -- is unchanged.
- **Posterior/prediction-interval ensemble loops are now covered by a per-draw
  divergence guard** (`optimization.py`, `model.py`). `check_numerical_divergence`
  previously ran only on the single deterministic best-fit simulation --
  `optimization.forward_mode()`'s prediction-interval loop and
  `optimization._run_mcmc_uncertainty()`'s envelope loop (used by
  `DE-MCMC`/`DE-CV-MCMC`) each call `call_model()` once per posterior draw
  (hundreds to ~1000 times) with no divergence check at all. A single bad draw
  either crashed the whole batch with no context, or -- if it stayed finite -- was
  silently written into the percentile envelope CSV and the raw `.npz` ensemble
  that `scenario.paired_difference` consumes, with nothing flagging it. A new
  lightweight per-draw check (`model.is_numerically_divergent`) now runs inside
  both loops: by default (`uncertainty_options.on_divergent_draw: "drop"`) a
  divergent draw is excluded from the ensemble and the exclusion is reported on the
  console and in the run's sidecar metadata (`MCMC_chain_*_meta.json` /
  `Forward_Prediction_Ensemble_*_meta.json`, a new sidecar for `FORWARD` mode);
  setting `on_divergent_draw: "raise"` fails loudly on the first divergent draw
  instead. If the excluded fraction exceeds `uncertainty_options.
  max_divergent_fraction` (default 10%, mirroring `stability_error_fraction`), or
  every draw diverges, the run raises rather than silently proceeding with a
  depleted (or empty) ensemble. The saved `.npz` ensemble already excludes flagged
  rows (rather than requiring a separate validity mask), so it always matches the
  reported percentile envelope. Existing well-behaved `forward_mode`/`DE_MCMC_mode`/
  `DE_CV_MCMC_mode` runs are unaffected.
- **Paired scenario ensembles now require matched posterior draws, enforced rather
  than merely documented** (`optimization.py`, `scenario.py`).
  `scenario.paired_difference(ens_a, ens_b)` is documented as requiring both
  ensembles to have been generated from the SAME parameter draws in the SAME order,
  but only ever checked `.shape` -- two ensembles built from unrelated draws (e.g.
  because `forward_options.random_seed` was omitted, or set differently in two
  config files) passed silently and produced a plausible-shaped but statistically
  meaningless "paired" difference. `forward_mode()` (and `_run_mcmc_uncertainty()`,
  for consistency) now persists the resolved seed, requested sample count, a
  content hash + row count identifying the source chain, the drawn
  `sample_indices`, and the `valid_draw_indices` that actually survived per-draw
  divergence filtering, into the ensemble's sidecar JSON. A new
  `forward_options.reuse_sample_indices_from: <path to prior sidecar>` config key
  lets a second `forward_mode()` call reuse a prior run's exact indices --
  byte-identical regardless of global random state -- instead of drawing fresh
  ones, cross-checking the source chain and erroring on mismatch. A new
  `scenario.paired_difference_from_files(path_a, path_b)` loads both ensembles'
  provenance and raises `ValueError` if the source chain, requested sample count,
  requested indices, or surviving indices do not match exactly; this is now the
  documented recommended path. The existing shape-only `paired_difference()`
  remains available unchanged for advanced/same-process callers.

## [0.2.0] - 2026-08-27

Version numbers previously disagreed three ways: `pyproject.toml`/`__init__.py`
stayed at `0.1.0` while this file's newest heading said `[1.0.0]` and the CLI
banner printed `0.1.0` (docs/audit/07_reproducibility_and_provenance.md, Defect
D). `pyproject.toml` was in fact never bumped for that `1.0.0` heading, and
given the P0 findings fixed by audit reports 01 and 02 above, a `1.0.0` release
at that point would have been premature regardless. The `[1.0.0]` heading below
has been relabelled `[0.1.0]` to match what was actually shipped, and this
release -- everything above it in this file -- is `0.2.0`. `pyair2stream.__version__`
is now read from installed package metadata (`importlib.metadata.version`)
rather than duplicated as a literal string, so it cannot drift from
`pyproject.toml` again.

### Changed
- **Default integrator changed from `RK4` to `CRN`** (audit report 02). Explicit
  schemes (`RK4`/`RK2`/`EUL`) are only conditionally stable and can diverge silently
  -- with no NaN, no error -- at discharge different from calibration (e.g. scenario
  runs). `CRN` (Crank-Nicolson) is unconditionally stable and matches the new `EXP`
  (exponential/integrating-factor) integrator to well under 0.1 °C on every case
  tested. This changes results for any run that relied on the previous `RK4` default;
  set `integrator: "RK4"` explicitly to keep the old behaviour.
- **Qmedia is no longer silently recomputed for validation or FORWARD runs** (audit
  report 01). `Qmedia` is now frozen across the calibration/validation split within a
  run and persisted to `calibration_metadata.json`; `FORWARD` mode requires an
  explicit `Qmedia:` or `paths.calibration_metadata` instead of recomputing it from
  whatever discharge is loaded, which previously could cancel a scenario's discharge
  signal entirely. This changes validation-period objective values for existing
  non-gap-tolerant configurations that relied on the old (unfitted) recomputed
  `Qmedia`.
- **`eval_mask` is now always built, and the calibration objective/MCMC likelihood
  are aligned with it** (audit report 03). Previously `eval_mask` was only built in
  gap-tolerant mode, so the DE-MCMC likelihood's own daily mask double-counted the
  warm-up block (a verbatim copy of year one) as real observations in every
  non-gap-tolerant run. Separately, in gap-tolerant mode, `statis()` computed
  `mean_obs`/`TSS_obs` over every window with a valid observation while `funcobj()`
  additionally excluded windows outside `eval_mask` (warm-up plus each segment's
  `warmup_drop_days`) -- a different, larger sample than the one actually scored.
  This changes every reported NSE/KGE/R²/AIC/BIC in gap-tolerant mode, and the
  MCMC posterior in every mode.
- **Output CSVs no longer contain the 365-day warm-up block** (audit report 05,
  Defect C). `2_*.csv`, `3_*.csv`, `MCMC_envelopes_*.csv`, and
  `Forward_Prediction_Envelopes_*.csv` previously started with 365 rows of
  `Year=-999` junk (a verbatim copy of year one used internally as a numerical
  spin-up); reading these files directly broke `pd.to_datetime` and row-count
  expectations. Row count now equals the input file's row count.
- **`FORWARD` mode with no `T_water` at all no longer crashes** (audit report 05,
  Defect A). `main()` called `aggregation()`/`statis()` unconditionally before
  dispatching to any run mode; a pure climate-projection run (no observations to
  calibrate against) crashed with `n_dat is 0` before reaching `forward_mode()`'s
  own correct handling of that case.
- **A validation period shorter than one year no longer silently re-scores the
  calibration data as "validation"** (audit report 05, Defect B). `read_Tseries`
  returned before overwriting `data.n_tot` for a too-short validation period, so
  it silently retained the calibration value and passed the length guard in
  `main.forward()`.
- **The DE-MCMC/DE-CV-MCMC likelihood can now account for residual autocorrelation**
  (audit report 04, Defect A). Setting `uncertainty_options.noise_model: "ar1"` now
  also selects an AR(1)-whitened concentrated log-likelihood for the sampler itself
  (previously the AR(1) noise model was applied only to the downstream predictive
  envelope, never to the likelihood the posterior was actually sampled from). Daily
  residuals with `rho` in the 0.8-0.95 range typically understate posterior/interval
  width by a factor of `sqrt((1+rho)/(1-rho))` (~4x at `rho=0.9`) under the unchanged
  `iid` default. `rho` is estimated once at the DE optimum and held fixed for the
  likelihood.
- **`forward_mode()` now falls back to the MCMC sidecar for `residual_sigma`, and
  raises instead of warning if none is available** (audit report 04, Defect C).
  Previously an omitted `residual_sigma` silently defaulted to `0.0` behind a
  `print`, producing a "prediction interval" with parameter uncertainty only and no
  residual term. It now mirrors the existing `rho` sidecar carry-forward, and raises
  `ValueError` if `enable_prediction_intervals` is set with no usable sigma from
  either source.
- **MCMC walker initialisation now reflects off parameter bounds instead of
  clipping to them, and is scaled to each parameter's bound width** (audit report
  04, Defect D). Clipping collapsed the ensemble's spread to a single point in any
  dimension where the DE optimum sat exactly on a bound (observed for `a5`/`a6` on
  some validation datasets), which `emcee`'s stretch move cannot recover from.
  Initialisation now asserts non-degenerate spread and raises rather than proceeding
  silently.
- **MCMC burn-in is now adaptive by default, and convergence diagnostics are
  computed on the post-burn-in chain** (audit report 04, 4.6). Burn-in defaults to
  `max(0.3*mcmc_steps, 5*max(tau))` (previously a flat 30%), overridable via
  `uncertainty_options.burnin_fraction`. Autocorrelation time is now recomputed
  after discarding burn-in rather than on the full chain. A new split-Rhat
  (Gelman-Rubin) diagnostic is reported per parameter and recorded in the sidecar.
  `uncertainty_options.strict_convergence: true` promotes the existing
  chain-too-short warning to a hard `RuntimeError`.
- **`docs/MCMC_uncertainty.md`'s `DE-MCMC` vs. `DE-CV-MCMC` comparison reframed**
  (audit report 04, 4.5) as a non-convergence diagnostic rather than evidence that
  `DE-CV-MCMC` finds a wider/better posterior -- two converged chains sampling the
  same posterior must agree on spread as well as point estimate.
- **Dotty plots select parameter/efficiency columns by name, not position**
  (audit report 06, Defect A). The optimizer history CSV has 12 columns
  (`par_1..par_8, eff_index, NSE, R2, MAE`); the previous positional `[:-1]`/`[-1]`
  split treated `NSE`/`R2` as parameter columns and `MAE` as the plotted
  "efficiency", mislabeling the y-axis and marking the highest-error parameter set
  as best. Visible in the previously-committed
  `examples/Hopelands/output/dottyplots_DE-MCMC_NSE_Hopelands.png` (y-axis labelled
  "NSE" with values 1-4.3, impossible for NSE). Committed example dotty plots have
  not been regenerated in this change -- doing so requires re-running each
  example's full (often multi-hour) calibration; treat any committed dotty plot as
  stale until its example is next re-run.
- **The dotty-plot `par_8` panel is no longer blanked on every run** (audit report
  06, Defect B). A stray `for...else` (same indentation as the plotting loop, not
  inside an `if`) ran unconditionally after normal loop completion and called
  `axes[7].axis('off')`.
- **PSO history now records each particle's own NSE/R2/MAE** (audit report 06,
  Defect C). `eval_particle_worker` previously returned only the scalar objective
  value from its `ProcessPoolExecutor` worker; `data.current_nse`/`current_r2`/
  `current_mae` are set as a side effect inside the child process and never
  crossed back to the parent, so every history row silently recorded the parent's
  own untouched `-999.0` defaults for all three columns regardless of the
  particle's actual fit. `DE_mode`/`LH_mode` run single-threaded and were
  unaffected.
- **Sensitivity index normalization is now configurable, and the console message
  describing it now matches what is actually computed** (audit report 06, Defect
  E). New `sensitivity_perturbation_mode` config key: `"value"` (default,
  unchanged from earlier releases -- perturb by a percentage of the parameter's
  own calibrated value) or `"range"` (perturb by a percentage of the parameter's
  bound width instead, comparable across parameters and immune to the
  near-zero-value problem, but not backward compatible with `"value"`-mode
  numbers). The console message previously said "% of parameter range" while
  always computing "% of parameter value" regardless of setting. A perturbation
  clipped on only one side by a bound (an asymmetric, first-order rather than
  second-order estimate) is now flagged `Status: "Bounded"` in the output CSV
  instead of being silently reported as a plain `"Active"` row, and the plot's
  y-axis label states which normalization was used.
- **Residual ACF plot is now gap-aware** (audit report 06, Defect F).
  `pd.plotting.autocorrelation_plot()` on a NaN-dropped residual series
  concatenates non-adjacent days, so its lag-k is not lag-k in calendar time
  (`estimate_ar1_rho` already handled this correctly for lag-1; the diagnostic
  plot did not, and the two could disagree). `post_processing.gap_aware_acf()`
  instead pairs day `t` with day `t+k` only where both are non-missing, for every
  plotted lag, and the plot now reports the number of valid pairs used.

### Added
- `pyair2stream/scenario.py`: `load_ensemble`, `aggregate`, `exceedance`, and
  `paired_difference` helpers for working with a saved raw MCMC/forward ensemble
  (audit report 04, Defect B / 4.2). Percentile envelope bands alone cannot produce
  aggregate statistics (the p5 of a 7-day rolling mean is not the rolling mean of
  the p5 series), so `uncertainty_options.save_ensemble: true` now additionally
  writes the full `(n_samples, n_days)` noisy-trajectory matrix, post-warm-up, as
  compressed `.npz` (`MCMC_ensemble_*.npz` / `Forward_Prediction_Ensemble_*.npz`).
  `paired_difference` is the row-aligned scenario-comparison function both the
  water-abstraction and climate-projection studies need and which was previously
  unobtainable from the percentile-only output.
- New `uncertainty_options` keys: `save_ensemble` (bool, default `false`),
  `strict_convergence` (bool, default `false`), `burnin_fraction` (optional float
  in `(0, 1)`, default adaptive).
- `NumericalDivergenceError`, raised by `main.forward()`, `optimization.forward_mode()`,
  and `sensitivity_analysis()` when a simulated water temperature is non-finite or
  exceeds `max_plausible_twat` (default 60 °C) -- not inside the calibration hot loop.
- `model.stability_report()` / `warn_on_stability()`: a pre-flight screening check that
  warns (or errors above `stability_error_fraction`, default 10%) when the discharge-
  dependent stability coefficient `B` exceeds the current integrator's stability limit.
- New `EXP` integrator option (exponential / integrating-factor step), unconditionally
  stable and exact for piecewise-constant coefficients.
- `calibration_metadata.json`, written by every run, recording `Qmedia`, its source,
  the calibrated theta range, version, integrator, and best-fit parameters.
- New config key `calendar`: `"standard"` (default), `"noleap"`, or `"360_day"`, for
  GCM output on a non-standard calendar (audit report 05, Defect D). `tt` (the
  seasonal term's phase) is computed from row position against the declared
  calendar rather than from the `Date` column, which a non-standard-calendar file
  padded to pass the old validation would otherwise silently misalign. The
  1-January start requirement is also relaxed for `run_mode: FORWARD`.
- New config keys: `max_plausible_twat`, `stability_error_fraction`,
  `paths.calibration_metadata`, `calendar`.
- New config key `sensitivity_perturbation_mode` (`"value"`, default, or
  `"range"`; audit report 06, Defect E).
- `pyair2stream.post_processing.select_dotty_data()` and `.gap_aware_acf()`,
  factored out for direct testability (audit report 06, Defects A and F).
- New top-level config key `random_seed` (audit report 07, 7.1), threaded through
  `run_optimizer` to whichever optimizer `run_mode` dispatches to (PSO, LATHYP, DE,
  DE-MCMC, DE-CV-MCMC) and recorded in `calibration_metadata.json`. Previously no
  config key seeded calibration at all -- `differential_evolution(..., seed=None)`
  drew from global numpy random state, so two runs of the same config could
  converge to substantially different parameter sets with no way to reproduce a
  published result. `PSO_mode`/`LH_mode` now also draw from a local
  `np.random.Generator` instead of mutating global `numpy.random` state via
  `np.random.seed()`.
- `tests/test_golden.py` now covers the full `version x integrator` cross
  product (5 versions x 4 Fortran-backed integrators = 20 cases, plus `EXP`
  vs `CRN` for each version) over a 3-year horizon at a much tighter
  tolerance, instead of 3 hand-picked combinations over 10 days at
  `rtol=atol=1e-2` (audit report 08, 8.1/8.2).
- `tests/test_report08_aggregation.py`: `model.aggregation()` is now tested
  at `'1w'`/`'2w'`/`'1m'` resolutions against independent pandas computations,
  not just `'1d'` (audit report 08, 8.3).
- CI `coverage` job: runs the suite with `NUMBA_DISABLE_JIT=1` so `model_numba.py`'s
  `@njit` kernels are traced by `coverage.py` instead of running as invisible
  compiled code (previously reported as ~6% covered regardless of actual
  exercise, making the overall number meaningless; audit report 08, 8.4).
- `tests/test_report08_e2e_cli.py`: end-to-end tests invoking the real CLI
  entry point (`main()`) for a `DE` calibration with a full validation period
  (asserting `1_`/`2_`/`3_` output files all exist and parse) and a
  gap-tolerant calibration followed by sensitivity analysis. Previously
  nothing in the suite invoked `main()` on a config exercising either path in
  full (audit report 08, Gap E / 8.5); the other two scenarios in the report's
  minimum set were already covered end-to-end in `tests/test_cli_and_io.py`.
- CI `examples-smoke` job: actually *runs* the `quickstart` and
  `forward_prediction_intervals` example scripts (the two that are
  self-contained -- checked-in or self-generated input data), instead of
  only parsing them. `examples/forward_prediction_intervals/run_example.py`
  gained a `--smoke` flag that cuts the DE population/MCMC chain down to the
  minimum needed to exercise every code path, so the job runs in seconds
  instead of minutes (audit report 08, Gap F / 8.6). This is exactly the kind
  of regression `tests/test_examples_smoke.py`'s static parse-only check
  could not catch (report 05, Defect E). The remaining example scripts read
  real station data or the Piccolroaz et al. (2016) supplementary dataset
  that is intentionally not vendored in this repository, so there is no
  small/fast config that makes them runnable in CI.

### Removed
- The `Twat_mod_p5`/`Twat_mod_p95` dual-name fallback in `post_processing.py`
  (audit report 05, Defect E) -- a compatibility shim for a column name the code
  has never actually written (the real columns are `Twat_mod_lower`/
  `Twat_mod_p50`/`Twat_mod_upper`). Two example scripts still referenced the
  removed names and have been fixed.

### Fixed
- `model.aggregation()`'s weekly (`'Nw'`) branch could raise `IndexError` (or,
  in the original Fortran, silently write out of bounds -- `AIR2STREAM_
  SUBROUTINES.f90`'s equivalent `pos_tmp` is equally unguarded) whenever the
  record length was not an exact multiple of the window length, because the
  trailing partial window's "representative position" was computed assuming
  a full-length window. This is the common case for any real dataset, and
  was invisible because every test in the suite used `time_res = '1d'`
  before now. Clamped to the last valid index; only the trailing partial
  window's position is affected (docs/audit/08_testing_gaps.md, 8.3).
- `time_resolution` is now validated in `read_calibration` against the
  patterns `aggregation()` actually understands (`'1d'`, or 1-2 digits plus
  `'w'`/`'m'`), with a clear, actionable error. Previously an invalid value
  either raised an opaque `UnboundLocalError` (e.g. `'daily'`) or silently
  produced zero calibration data with an unrelated downstream error message
  (e.g. `'2d'`) (docs/audit/08_testing_gaps.md, 8.3).
- `tests/fortran_runner.py` (the golden-test harness that compiles and drives
  the upstream Fortran reference) wrote its date column as `day month year`;
  the real air2stream input format is `year month day` (confirmed against
  `fortran/upstream/Switzerland/*_cc.txt`). This fed the day-of-month to
  `AIR2STREAM_READ.f90`'s `year_ini=date(366,1)`, corrupting its leap-year
  block-length bookkeeping (`tt`'s seasonal phase) for every year beyond the
  first -- invisible in every previous golden test (all <=100 days, never
  crossing a year boundary), and only surfaced by extending the golden matrix
  to a 3-year horizon (docs/audit/08_testing_gaps.md, 8.2). `pyair2stream`
  itself was not affected: its own calendar-aware `tt` construction (`io.py`)
  was independently confirmed correct throughout. Test-infrastructure fix
  only; no change to `pyair2stream`'s own code or behaviour.

## [0.1.0] - 2026-07-09

### Added
- Python port of the air2stream hybrid model for river water temperature.
- YAML-based configuration instead of fixed-width text files.
- CSV input and output.
- Gap-tolerant mode for handling missing data.
- Modern calibration algorithms (DE, PSO, LATHYP, DE-MCMC).
- Uncertainty quantification via MCMC and AR(1) prediction intervals.
- Leave-one-year-out cross-validation.

### Fixed
- Fixed PSO initialization to handle NaN and use `-1e30` instead of zero.
- Addressed stale Italian console strings in documentation.
- Removed dead and unused functions (`_step`, `_get_RK_func`) from `model.py`.
- Corrected `n_runs` parameter naming inconsistency in configuration files to `n_run`.
- Fixed cross-validation data leak and hardcoded initial condition bug by strictly enforcing that the first year of data cannot be a candidate fold.
