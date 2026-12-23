# pyair2stream User Guide

This guide covers everything needed to run pyair2stream and read its results.
Section numbers are cited by the program's own messages, so you can jump
straight to the section a message names.

**New here?** Read sections 1 to 3, run the example, then use sections 5 to 8
with your own data. Come back to the rest when you need it.

## Contents

**Getting started**
1. [What you're running](#1-what-youre-running)
2. [Install](#2-install)
3. [Your first run: the bundled example](#3-your-first-run-the-bundled-example)

**Running your own river**

4. [Choosing a model version and integrator](#4-choosing-a-model-version-and-integrator)
5. [Preparing your own data](#5-preparing-your-own-data)
6. [Configuration reference](#6-configuration-reference)
7. [Running the model](#7-running-the-model)
8. [Understanding the output files](#8-understanding-the-output-files)
9. [Troubleshooting](#9-troubleshooting)
10. [Gap-tolerant mode](#10-gap-tolerant-mode)

**Uncertainty, scenarios and testing**

11. [Uncertainty (DE-MCMC) and sensitivity analysis](#11-uncertainty-de-mcmc-and-sensitivity-analysis)
12. [Scenario runs and prediction intervals](#12-scenario-runs-and-prediction-intervals)
13. [Cross-validation](#13-cross-validation)
14. [Checklist for results that support a decision](#14-checklist-for-results-that-support-a-decision)

## 1. What you're running

pyair2stream predicts a river's daily mean water temperature from daily mean air
temperature and, for some versions of the model, daily mean discharge (flow).

The model is one equation with 3 to 8 **parameters**: numbers that describe how
your river responds to the air and to its flow. You do not measure them.
pyair2stream finds the values that best reproduce the water temperatures you
have measured. A normal run has two stages:

1. **Calibration.** The parameters are fitted to the water temperatures in your
   calibration file.
2. **Validation.** The fitted model predicts a second file, holding different
   years. It was not fitted to these, so the validation score shows how well it
   really predicts.

You control a run with one settings file (YAML) and your data files (CSV).

**Words used in this guide**

| Word | Meaning |
|---|---|
| calibration | fitting the parameters to measured water temperature |
| validation | testing the fitted model on years it was not fitted to |
| parameters | the numbers in the equation, `a1` to `a8` ([§6](#parameters-a1a8)) |
| run mode | what a run does: fit, fit with uncertainty, or predict ([§6](#run-modes)) |
| error (residual) | simulated minus measured water temperature on one day |
| `Qmedia` | the mean discharge of the calibration file; the model uses flow relative to it ([§6](#qmedia-keep-it-fixed-when-discharge-changes)) |
| integrator | the numerical method that steps the equation through time ([§4](#integrator-integrator)) |

## 2. Install

You need Python 3.9 or newer. The package is tested on Python 3.9, 3.12 and 3.14.

```bash
pip install pyair2stream
pyair2stream --help        # check that it installed
```

The examples and their data are in the repository, not in the installed package.
To run them, or to use the latest development version:

```bash
git clone https://github.com/LukeAFullard/pyair2stream.git
cd pyair2stream
pip install ".[examples]"
```

## 3. Your first run: the bundled example

The example uses the Mentue, a small Swiss river. It calibrates on 2002–2009 and
validates on 2010–2012. **Run it from the repository's top folder**, because the
paths in its settings file start there:

```bash
pyair2stream --config examples/01_quickstart/config.yaml
```

or, in Python:

```python
import pyair2stream
result = pyair2stream.run("examples/01_quickstart/config.yaml")
```

It takes under a minute and prints, among other lines:

```
Efficiency Index in calibration 0.9879265649786034
Consistency check passed.
```

Now open `summary.md` in `examples/01_quickstart/output/`. It shows that:

- in the calibration years, the efficiency (NSE) is 0.988, where 1 is perfect;
- in the validation years, NSE is 0.982 and the typical daily error (RMSE) is
  0.78 °C.

The settings file fixes the random seed, so you should get the same numbers.
[Example 01](examples/01_quickstart/README.md) explains the output, and
[eight more examples](examples/README.md) cover the other tasks in this guide.

## 4. Choosing a model version and integrator

### Model version (`version`)

| Version | Parameters | Uses discharge | Seasonal term | When to use it |
|:-:|:-:|:-:|:-:|---|
| 3 | 3 | no | no | a simple baseline from air temperature alone |
| 4 | 4 | yes | no | flow matters, but there is no extra seasonal effect |
| 5 | 5 | no | yes | **you have no reliable discharge data** |
| 7 | 7 | yes | yes | as version 8, without the discharge exponent `a4` |
| 8 | 8 | yes | yes | **you have good discharge data** (the usual choice) |

The seasonal term represents influences that air temperature does not capture,
such as groundwater or snowmelt.

**How to choose.** Start with version 8, or version 5 if you have no discharge.
Then compare it with simpler versions on the *validation* years, and keep the
simplest version that predicts well. A version that fits the calibration years
better but predicts new years worse is over-fitted.
[Example 06](examples/06_cross_validation/README.md) shows a thorough comparison.

If your river's summer temperature depends strongly on flow, use version 7 or 8.
On the Rhône, the versions without discharge did hardly better than simple
alternatives ([V9](validation/REPORT.md#v9), [V10](validation/REPORT.md#v10)).

**Would a regression do?** For daily temperatures, version 8 predicted new years
better than every regression on air temperature on 23 of 26 rivers
([V17](validation/REPORT.md#v17)). For yearly peaks and the hottest days, its
advantage was much smaller. If your question is about peaks, compare the model
with a regression on your own validation years.

### Integrator (`integrator`)

**Keep the default, `CRN`** (Crank–Nicolson). It is stable for any flow and is
the original authors' recommendation. `EXP` is equally stable and useful as a
second opinion.

`RK4`, `RK2` and `EUL` exist to reproduce the original Fortran. At flows unlike
those in the calibration they can become unstable and give wrong numbers. Never
use them for scenarios ([§9.1](#91-numerical-stability-and-the-choice-of-integrator)).

## 5. Preparing your own data

Make one CSV file for calibration and, ideally, one for validation:

```csv
Date,T_air,T_water,Discharge
2020-01-01,5.2,4.1,12.5
2020-01-02,4.8,,11.8
2020-01-03,6.1,4.0,10.2
```

| Column | Needed? | Content |
|---|---|---|
| `Date` | always | for example `2020-01-31` |
| `T_air` | always | daily mean air temperature, °C |
| `T_water` | calibration and validation | daily mean measured water temperature, °C; gaps are allowed |
| `Discharge` | versions 4, 7 and 8 | daily mean flow, in any unit |

### The rules

Every run checks its files before it calibrates anything. If a rule is broken,
it stops and names the file, the column and the first line with the problem.

- **One row for every calendar day**, in date order, with no date skipped.
- **Missing values** are an empty cell or `-999`. Any other code, such as `-99`,
  would be read as a real temperature, so replace it first.
- **`T_air` and `Discharge` must be complete.** If yours have gaps, fill them or
  use [gap-tolerant mode](#10-gap-tolerant-mode).
- **Discharge must be above zero** for versions 4 and 8. Version 7 accepts zero
  flow ([§9.2](#92-zero-or-negative-discharge)).
- **Calibration needs at least 365 days**, because the model has parameters for
  the yearly cycle. The file can start on any date.
- **Validation and scenario files need at least 30 days.** If a file is shorter
  than a year, its first 15 days (`warmup_drop_days`) are not scored, because the
  model is still settling from its starting value. They are marked `warm_up = 1`
  in the output. Start such a file at least 15 days before the period you care
  about.
- **Validation years must differ from calibration years.** Otherwise the
  validation score does not test the model on new data, and the run warns you.

### How many years, and which

Use most of your years for calibration, and keep at least one full year,
preferably two or three, for validation. The validation years should include the
conditions you care about, such as hot summers or low flows. If you cannot spare
any years, use [cross-validation](#13-cross-validation) instead.

On three Swiss rivers, 3 years of data predicted later years almost as well as 7
to 21 years did ([V16](validation/REPORT.md#v16)). One year was often enough, but
an unusual year, such as a heatwave summer, made predictions up to 0.18 °C worse.

### Building the file from raw data

Two helpers turn raw logger files into daily files and check them:

```python
import pyair2stream

# Daily means from separate raw files, on a complete daily calendar
df = pyair2stream.merge_timeseries([
    {"file_path": "raw/air.csv",   "date_col": "time", "value_col": "temp", "standard_col_name": "T_air"},
    {"file_path": "raw/water.csv", "date_col": "time", "value_col": "temp", "standard_col_name": "T_water"},
    {"file_path": "raw/flow.csv",  "date_col": "time", "value_col": "flow", "standard_col_name": "Discharge"},
], output_file="data/all_days.csv")

# The same checks a run makes, without running anything
summary, report = pyair2stream.analyze_timeseries(df, version=8, source="data/all_days.csv")
print(report)
```

- The report begins with "A run would accept this data" or "A run would STOP on
  this data" and the reasons.
- If your logger writes a code such as `ERR` for a failed reading, list it:
  `"na_values": ["ERR"]` in that file's entry.
- A day with only daytime readings gives a daily mean that is too warm. Set a
  minimum, for example `min_readings_per_day=20` for hourly data, to leave such
  days blank.

[Example 07](examples/07_preparing_data/README.md) goes through this step by step.

### Climate-model data

- **365-day calendar (no leap days):** set `calendar: "noleap"`. The file then
  has real dates without 29 February. Add `drop_29_february: true` if it does
  contain those rows and you want them removed. Never pad a file with invented
  dates: that shifts the seasons.
- **360-day calendar:** convert it to the standard calendar first, for example
  with xarray:

```python
import numpy as np
import xarray as xr

ds = xr.open_dataset("gcm_360day.nc")         # daily air temperature and discharge
ds = ds.convert_calendar("standard", align_on="year", missing=np.nan, use_cftime=False)
ds = ds.interpolate_na("time")                # fill the 5 or 6 days added to each year
ds.to_dataframe().reset_index().rename(columns={"time": "Date"})   # then rename the other columns
```

  This adds a few interpolated days to each year. Record it with your results.

## 6. Configuration reference

Most runs need only the first few settings of each block. Every setting shown
with a value has that value as its default, except the names, the bounds and the
paths, which you should set yourself.

```yaml
# --- Names (used in the output file names) ---
project_name: "pyair2stream_project"
station_name: "AirStation"
water_station: "AirStation"       # default: the same as station_name
series: "series"                  # any short label

# --- Model ---
version: 8                  # 3, 4, 5, 7 or 8 (§4)
integrator: "CRN"           # CRN, EXP, RK4, RK2 or EUL (§4)
Tice_cover: 0.0             # water temperature is never simulated below this (°C)
calendar: "standard"        # standard or noleap (§5)
drop_29_february: false     # noleap only: remove 29 February rows instead of refusing the file
min_theta_floor: null       # e.g. 1.0e-6 to simulate days with zero flow (§9.2)
Qmedia: null                # mean discharge; needed by a FORWARD run without calibration_metadata (below)

# --- Calibration ---
run_mode: "DE"              # DE, PSO, LATHYP, DE-MCMC or FORWARD (below)
objective_function: "NSE"   # the score to optimise: NSE, KGE or RMS (docs/METHODS.md §7)
time_resolution: "1d"       # score daily values ("1d"), N-week means ("2w") or monthly means ("1m")
prc: 1.0                    # weekly/monthly scoring: share of the days that must be measured (above 0, at most 1)
random_seed: null           # set an integer to make results repeatable

parameter_bounds:           # needed for calibration: 8 values each, for a1..a8
  min: [-5, -5, -5, -1, 0,  0,  0, -1]
  max: [15, 1.5, 5,  1, 20, 10, 1,  5]

# parameters_forward: [8 values]   # FORWARD only; default: from paths.calibration_metadata

optimization:
  n_run: 100                # DE: most generations; PSO: iterations; LATHYP: samples
  n_particles: 50           # DE: population = n_particles x 8; PSO: number of particles
  tol: 0.001                # DE: stop once the population's scores agree this closely
  c1: 2.0                   # PSO: pull towards each particle's own best
  c2: 2.0                   # PSO: pull towards the swarm's best
  wmax: 0.9                 # PSO: starting inertia
  wmin: 0.4                 # PSO: final inertia
  mcmc_walkers: 32          # DE-MCMC: at least 2 x the number of calibrated parameters
  mcmc_steps: 20000         # DE-MCMC: the most steps; it stops once converged (§11)

paths:
  input_data: "data/calibration.csv"          # required
  validation_data: "data/validation.csv"      # optional
  output_dir: "output"                        # default: "<project_name>/output_<version>"
  calibration_metadata: null                  # FORWARD: a calibration's calibration_metadata.json (§12)

# --- Safety checks (docs/METHODS.md §15) ---
max_plausible_twat: 60.0            # stop if a simulated temperature is above this (°C)
stability_error_fraction: 0.10      # stop if more than this share of days is unstable (§9.1)
stability_max_growth: 100           # stop if a difference can grow more than this many times (§9.1)

# --- Optional features ---
gap_tolerant: false                 # §10
warmup_drop_days: 15                # §10
min_segment_days: 30                # §10
sensitivity_analysis: false         # §11
sensitivity_perturbations: [1.0]    # % changes to test, e.g. [1.0, 5.0]
sensitivity_perturbation_mode: "value"   # "value" or "range" (§11)
# uncertainty_options:              # §11 and §12
# forward_options:                  # §12
# cross_validation:                 # §13
```

`mineff_index`, from Fortran settings files, is accepted but has no effect.

### Parameters `a1`–`a8`

| Parameter | What it represents ([equation](docs/METHODS.md#5-the-equation-and-model-versions)) |
|---|---|
| `a1` | a constant heat input |
| `a2` | the effect of air temperature |
| `a3` | how fast the water returns to balance with the air |
| `a4` | how flow changes the river's thermal inertia (an exponent) |
| `a5` | a constant heat input that grows with flow |
| `a6` | the size of an extra yearly cycle |
| `a7` | the timing of that cycle, as a fraction of the year |
| `a8` | a return towards balance that grows with flow |

- **You always give 8 bounds.** Parameters your version does not use are set to
  zero for you. The bounds shown above are the original authors' and a good
  start.
- **If a fitted value ends on a bound**, widen that bound and calibrate again.
- **`a7` is a time of year**, so 0 and 1 are the same day. If the fitted value is
  close to either, use bounds of 0.5 to 1.5 so that New Year is inside the range.
- **With weekly or monthly scoring**, set the minimum of `a2` and `a3` to 0.
  Otherwise the fit can settle on impossible parameters whose daily values
  zigzag but whose weekly means look right. The program warns if this happens.

### Run modes

| Mode | What it does |
|---|---|
| `DE` | Calibrates by Differential Evolution, then refines the result. **Recommended.** |
| `DE-MCMC` | Calibrates with `DE`, then measures the uncertainty (§11). Needs `objective_function` NSE or RMS. |
| `FORWARD` | Runs known parameters on new data, without calibrating (§12). |
| `PSO` | Calibrates by Particle Swarm Optimisation, as the Fortran does. Less reliable than `DE`. |
| `LATHYP` | Tries parameter sets spread over the bounds. It explores; it does not optimise. |

### Qmedia: keep it fixed when discharge changes

The model never uses discharge directly. It uses discharge divided by `Qmedia`,
the mean discharge of the calibration file, so the fitted parameters only make
sense with that same `Qmedia`.

This matters for scenarios. If all flows rose by half and `Qmedia` were
recalculated from the new flows, the change would cancel out and the model would
show no effect at all. A `FORWARD` run therefore needs the calibration's value.
The best way to supply it is to point `paths.calibration_metadata` at the
`calibration_metadata.json` that the calibration wrote. This also:

- supplies the fitted parameters;
- stops the run if `version`, `integrator`, `Tice_cover` or `min_theta_floor`
  differ from the calibration's;
- warns if the scenario's flows go outside the range seen in calibration;
- warns if the run goes more than 5 years past the calibration
  ([why](#predict-only-a-few-years-beyond-the-calibration)).

You can also set `Qmedia:` yourself.

## 7. Running the model

```bash
pyair2stream --config path/to/config.yaml
```

### 7.1 Run from the right directory

Paths in the settings file are relative to the folder you run the command
**from**, not to the settings file. Run from the folder they are relative to, or
use full paths.

### 7.2 From Python

`pyair2stream.run` does exactly what the command line does and returns the
results:

```python
import pyair2stream

result = pyair2stream.run("config.yaml")     # or a dict with the same keys
result.scores["validation"]["RMSE"]          # °C
result.parameters                            # {"a1": ..., "a8": ...}
result.messages                              # the warnings and notes the run printed
result.output_dir, result.summary            # the output folder and its summary.md
result.files                                 # the files this run wrote
```

- `scores` has the entries `"calibration"` and `"validation"`; a `FORWARD` run
  has `"forward"`, and a cross-validation run `"cross-validation"`.
- `verbose=False` runs without printing.
- Problems raise ordinary exceptions, such as a `ValueError` that names the file,
  column and line.

Passing a dict makes loops easy, for example to compare model versions:

```python
import yaml, pyair2stream

base = yaml.safe_load(open("config.yaml"))
for version in (5, 8):
    cfg = {**base, "version": version,
           "paths": {**base["paths"], "output_dir": f"output/version{version}"}}
    r = pyair2stream.run(cfg, verbose=False)
    print(version, round(r.scores["validation"]["RMSE"], 3))
```

### 7.3 Several steps: `pyair2stream.Model`

A prediction with uncertainty takes several runs: calibrate, test, then predict,
perhaps for several scenarios. `pyair2stream.Model` holds the settings once and
passes each step's files to the next:

```python
import pyair2stream

m = pyair2stream.Model("settings.yaml", output_dir="output")    # or a dict with the same keys
m.calibrate()                                                   # DE-MCMC on paths.input_data
m.check()                                                       # cross-validation of the calibration years
m.predict("2010-2012.csv", name="baseline", conformal=True)     # 1,000 simulations, with widened ranges
m.predict(scenario_df, name="drier", paired_with="baseline")    # a DataFrame; paired for comparison
diff = m.difference("drier", "baseline")                        # the change, simulation by simulation
```

| Step | What it does |
|---|---|
| `calibrate()` | Calibrates with uncertainty (§11). `uncertainty=False` gives the best fit only. |
| `check()` | Cross-validates the calibration years (§13) with the calibration's settings. |
| `predict(data, name=...)` | Predicts a file or a DataFrame (§12) and keeps all 1,000 series. `paired_with=` prepares a comparison with an earlier prediction. `conformal=True` widens the ranges by the margins `check` found. |

- **A record of every step.** Each step writes its settings to
  `output/<step>.yaml` and runs from that file, so
  `pyair2stream --config output/check.yaml` repeats it.
- **Settings stay consistent.** The error model (including `residual_sigma`) and the
  settings the parameters depend on, such as the version, cannot be changed in a single
  step. Anything else can, with `changes={...}`, for example
  `m.predict(..., changes={"forward_options": {"n_samples": 500}})`.
- **Pick up earlier work** with `m.use_calibration("output/calibration")`,
  `m.use_check("output/check")` and
  `m.use_prediction("baseline", "output/baseline")`.
- **Read the results** with `m.ensemble(name)` (the series and their dates),
  `m.difference(name, baseline)` and `m.margins()`.

Examples [02](examples/02_uncertainty/README.md),
[03](examples/03_compliance/README.md), [04](examples/04_scenario/README.md) and
[08](examples/08_climate/README.md) use it.

## 8. Understanding the output files

**Start with `summary.md`.** Every run writes this overview of its settings,
data, scores, parameters, uncertainty, warnings, figures and files.
`summary.html` is the same page with the figures inside it, ready to send.

If several runs share an output folder, later runs replace files of the same
name, including `summary.md`. Give each run its own folder if you want to keep
them all.

### What to check first

After a calibration, look at these in order:

1. **The validation score** (`goodness_of_fit_validation_*.csv`). It is usually a
   little worse than the calibration score. If it is much worse, the model does
   not predict well.
2. **The time series** (`validation_*.png`). The lower panel shows the errors.
   Look for long stretches on one side of zero: these are periods the model gets
   wrong, for example after the river froze.
3. **The average error in each month** (`bias_by_month_validation_*.png`). If a
   month's 95% interval does not include zero, the model is consistently too warm
   or too cool in that month. Check the months your question is about.
4. **The parameters** (`dottyplots_*.png`). None should be squeezed against the
   edge of its bounds. If one is, widen the bound.
5. **The search** (`convergence_*.png`). The best score should have levelled off.
   If it is still improving at the end, increase `n_run`.

### Reading the scores

| Score | Meaning |
|---|---|
| NSE (Nash–Sutcliffe efficiency) | 1 is perfect; 0 is no better than always guessing the average. Above 0.9 is common for this model. |
| RMSE, MAE | the typical size of an error, in °C |
| R² | correlation only: it can be high even if the model is always too warm, so read it with NSE or RMSE |
| AIC, BIC | for comparing versions on the same data (lower is better). They favour complex versions here, because they assume that each day's error is unrelated to the last. Trust the validation score more. |

If `time_resolution` is weekly or monthly, the scores describe weekly or monthly
means, not daily values.

### Every output file

Names include the run mode, objective, station, series label and time resolution.
Every plot is saved as PNG and PDF. In a `FORWARD` run, files named
`calibration_*` below are named `forward_projection_*`.

| File | Contents |
|---|---|
| `summary.md`, `summary.html` | the one-page summary |
| `goodness_of_fit_<period>_*.csv` | the number of scored values (N), NSE, R², RMSE, MAE, AIC and BIC |
| `filled_water_temperature_<period>.csv` | your record with its gaps filled by the model. `T_water_filled` is the measurement where there is one and the model's value otherwise; `source` says which. With uncertainty, it also has the model's range (`model_lower_90`, `model_upper_90`). |
| `calibration_*.png`, `validation_*.png` | measured and simulated temperature, with the errors below |
| `full_simulation_*.png` | the calibration period on every day, including days without a measurement |
| `predicted_vs_measured_*.png` | simulated against measured temperature |
| `bias_by_month_<period>_*.csv`, `.png` | the average error by month and season, with 95% intervals |
| `residual_diagnostics_*.png` | the distribution and persistence of the errors, for checking the assumptions behind the ranges |
| `1_*.out` | line 1: the 8 fitted parameters; line 2: the calibration score; line 3: the validation score. With `RMS` the score is minus the RMSE. |
| `2_*.csv`, `3_*.csv` | the daily series for calibration and validation: inputs, measured (`Twat_obs`) and simulated (`Twat_mod`) temperature. Columns ending `_agg` are the values scored; `-999` means none; `warm_up = 1` marks unscored settling days. |
| `calibration_metadata.json` | what later runs need: the parameters, `Qmedia`, the flow range, the last measured day and the settings they belong to |
| `0_*.csv`, `convergence_*.png`, `dottyplots_*.png` | every parameter set tried, and plots of the search |
| `parameters.txt` | the bounds used |
| `gaps_summary.txt` | gap-tolerant runs: the stretches of data used |
| `MCMC_*`, `parameter_significance_*`, `parameter_correlation_*`, `sensitivity_*` | §11 |
| `Forward_Prediction_*`, `forward_projection.png` | §12 |
| `cv_*` | §13 |

## 9. Troubleshooting

Find the text of your message below. `...` stands for the part that varies.

**Settings file**

| Message | What to do |
|---|---|
| `Configuration file not found` | Check the path and the folder you run from ([§7.1](#71-run-from-the-right-directory)). |
| `Invalid version` / `run_mode` / `integrator` / `objective_function` / `time_resolution` | Use one of the values the message lists. |
| `parameter_bounds.min must be a list of exactly 8 numbers` (or `parameters_forward`) | Give 8 values, a1 to a8, even if your version uses fewer. |
| `parameter_bounds: min > max` | Correct the bounds of the parameter it names. |
| `No parameter is free to calibrate` | Add `parameter_bounds`. |
| `prc must be a fraction above 0 and at most 1` | For example `0.6` for 60% of the days. |
| `Warning: the output folder ... already holds ... file(s) from earlier runs` | Files with the same names are replaced. Use a separate `output_dir` for each run. |

**Data files**

| Message | What to do |
|---|---|
| `Missing calibration data file` / `Missing validation data file` | Check `paths.input_data` or `paths.validation_data`. |
| `must be continuous at a daily time scale` | A date is missing, repeated or out of order; the message says which. Add a row for a missing date (its values can be empty). |
| `Date is blank on line ...` / `cannot be read as a date` | Write every date as `YYYY-MM-DD`. |
| `value(s) that are not numbers` | Replace text such as `n.a.` with an empty cell. Use a point as the decimal separator. |
| `The series of observed air temperature / discharge ... must be complete` | Fill the gaps, or use [gap-tolerant mode](#10-gap-tolerant-mode). |
| `Missing 'T_air' column` (or another) `(found 'T_air ' ...)` | Column names must match exactly, including capitals and spaces. |
| `Missing 'Discharge' column` | Versions 4, 7 and 8 need discharge. |
| `Missing 'T_water' column` / `has no water temperature measurements` | Calibration and validation need measurements. If the validation file has none, remove `paths.validation_data`. |
| `has only ... day(s); at least 365 are required` | A calibration file needs a full year. |
| `has only ... day(s); at least 30 are required` | A scenario file needs at least 30 days. |
| `Warning: ... validation will be skipped` | The validation file is shorter than 30 days. |
| `Warning: ... has ... days, less than a year` | The file is used, but its first days are not scored ([§5](#5-preparing-your-own-data)). |
| `Warning: ... are also measured days of the calibration file` | Use different years for validation. |
| `Warning: ... value(s) of T_air` (or `T_water`) `... are outside` | Usually a missing-value code other than `-999`; otherwise check the units are °C. |
| `... is 29 February, which the noleap calendar does not have` | Remove those rows, set `drop_29_february: true`, or use `calendar: "standard"`. |
| `n_dat is 0 after aggregation` | There are no usable `T_water` values. Check the column, or lower `prc`. |

**Discharge** (see [§9.2](#92-zero-or-negative-discharge))

| Message | What to do |
|---|---|
| `Non-positive discharge (Q <= 0)` | Versions 4 and 8 cannot use zero flow; see the options in §9.2. |
| `Negative discharge in ...` | Almost certainly a missing-value code. Leave the cell blank. |
| `Zero or negative discharge in ...` (gap-tolerant mode) | A calibration treats those days as gaps; a scenario run stops. |
| `Note: Zero discharge in ...: ... Version 7 simulates them with theta = 0` | For information. Check that the river really had no flow. |
| `Qmedia must be positive` / `Qmedia ... cannot be computed` | Set `Qmedia:` to the mean calibration discharge. |

**Stability and calibration**

| Message | What to do |
|---|---|
| `NumericalDivergenceError` / `exceed the ... stability limit` / `can grow ... times` | Use `CRN` or `EXP` ([§9.1](#91-numerical-stability-and-the-choice-of-integrator)). If the message says B is negative, narrow `parameter_bounds`. |
| `Note: integrator RK4/RK2/EUL is kept to reproduce the original Fortran` | Use `CRN` unless you need Fortran-identical results. |
| `Warning: the relaxation rate B is negative` / `zigzags from one day to the next` | The fitted parameters are physically impossible. Do not use the result. Set the minimum of `a2` and `a3` to 0 and calibrate again. |
| `Efficiency mismatch in forward run` | An internal check failed. Please report it with your settings file. |

**Gap-tolerant mode**

| Message | What to do |
|---|---|
| `No valid segments found` | No gap-free stretch is at least `min_segment_days` long. |
| `Warning: warmup_drop_days=... is shorter than` | Increase `warmup_drop_days` as suggested. |
| `Note: the calibrated model forgets its restart within about ... days` | A shorter warm-up would use more of your data. Set the suggested values and calibrate again ([§10](#10-gap-tolerant-mode)). |

**Uncertainty (DE-MCMC)**

| Message | What to do |
|---|---|
| `run_mode DE-MCMC cannot be used with objective_function KGE` | Use `"NSE"` or `"RMS"`. |
| `mcmc_walkers ... must be at least 2x` | Increase `mcmc_walkers`. |
| `MCMC did not converge within ... steps` | Try a simpler model version, or increase `mcmc_steps`. Never use unconverged results for a decision. |
| `Only ... pairs of complete 7-day windows ...` | Too few complete weeks to measure how long errors last. Ranges for periods longer than a day may be too narrow. |
| `Only ... valid residual pairs ... Falling back to rho=0.0` | Too few consecutive measured days. The ranges for parameters and for multi-day periods are too narrow; say so if you use them ([details](docs/UNCERTAINTY.md#5-the-models-errors-their-size-and-how-long-they-last)). |
| `rho reached its upper limit of 0.99` | The model's errors last for months, which suggests a systematic error. Look at the error by month and try another version. |
| `the exact AR(1) likelihood treats the scored errors as independent` | Keep the default `likelihood: "least_squares"`. |

**Predictions and scenarios (FORWARD)**

| Message | What to do |
|---|---|
| `FORWARD mode requires an explicit Qmedia` / `FORWARD mode needs parameters` | Set `paths.calibration_metadata` ([§6](#qmedia-keep-it-fixed-when-discharge-changes)). |
| `Both Qmedia: ... and paths.calibration_metadata ... were supplied and disagree` | Remove `Qmedia:`; the calibration's value is the right one. |
| `calibration_metadata version (...) does not match` (or `integrator`) / `The calibration in ... was fitted with ...` / `The MCMC chain ... was fitted with ...` | Use the same model settings as the calibration. |
| `Note: ... does not record the Tice_cover and min_theta_floor` (or `the model version, integrator and Qmedia`) | The file is from an older version of pyair2stream. Check by hand that the settings match, or calibrate again. |
| `... days ... have theta = Q/Qmedia outside the calibrated range` | The scenario's flows go beyond those in the calibration. Treat the result as extrapolation. |
| `this run goes to ..., ... years after the last water temperature the model was calibrated on` | The ranges are less dependable that long after the calibration ([§12](#predict-only-a-few-years-beyond-the-calibration)). Calibrate with more recent years if you have them. |
| `Warning: Cannot generate prediction intervals. MCMC chain not found at ...` | The run continued **without** ranges. Correct `forward_options.mcmc_chain_path`. |
| `Warning: the MCMC chain ... did NOT converge` | Rerun `DE-MCMC` until it converges. |
| `enable_prediction_intervals is True but residual_sigma is 0.0/unavailable` | Use a chain that still has its `_meta.json` beside it. |
| `draws ... were excluded as numerically divergent` | Use `CRN` or `EXP`, or check the bounds. |
| `forward_options.conformal_margins: ... was made with ...` | Make the margins with the same settings as the calibration, and remove `residual_sigma` and `ar1_rho`. |
| `paired_difference_from_files: ... differs` | The two runs were not paired ([§12](#comparing-two-scenarios)). |

**No message, but the model is too warm or too cool in some months.** A good
yearly score can hide this. Compare model versions; if flow drives the summer
temperature, use version 7 or 8. If a bias remains in the season you care about,
report it: a model that is too warm overstates the chance that a warm-water limit
was exceeded.

### 9.1 Numerical stability and the choice of integrator

*You need this section only if you use `RK4`, `RK2` or `EUL`, or if a message sent
you here.*

Each day, the model pulls the water temperature back towards a balance with the
air. The strength of that pull, `B` (per day), is
`B = (a3 + a8·θ) / θ^a4` for version 8, where `θ = Discharge/Qmedia`.

The methods `EUL` and `RK2` are only stable while B stays below 2.0, and `RK4`
while it stays below 2.785. Because B depends on flow, a method that works for
the calibration flows can fail for other flows. **An unstable run can give
plausible-looking but wrong numbers.** `CRN` and `EXP` are stable for any
positive B.

pyair2stream protects you by checking B before it simulates. With `RK4`, `RK2` or
`EUL`, it warns if B exceeds the method's limit on any day, and stops if this
happens on more than `stability_error_fraction` of days, or if a small difference
in temperature could grow more than `stability_max_growth` times. It also stops
any run that produces a temperature above `max_plausible_twat`.

A negative B is physically impossible, whichever method you use, and gives a
warning.

**Parameters belong to the method they were fitted with.** Keep this in mind when
you take parameters from a paper: those of Piccolroaz et al. (2016) need `CRN`,
and those of Toffolon and Piccolroaz (2015) need `RK4`.

[Example 09](examples/09_integrator_stability/README.md) shows what goes wrong,
and why.

### 9.2 Zero or negative discharge

**Versions 4 and 8** divide by a power of the flow, which is undefined when the
flow is zero. The run stops and names the first such day. You can:

1. correct the data;
2. set `gap_tolerant: true`, which leaves those days out of a calibration or
   validation. A scenario run still stops, because leaving out the days on which
   the river dries up could hide the very effect you are studying; or
3. set `min_theta_floor` (for example `1.0e-6`), which simulates those days as if
   a trace of flow remained. Use this only for days that really had no flow, and
   treat their temperatures with caution.

**Version 7** can simulate a day with no flow: the water then follows the air
alone. A note tells you how many such days there are. A stream without flow may
be dry or reduced to pools, which the model does not represent.

**Negative discharge** always stops the run. It is almost certainly a code for a
missing value, so leave the cell blank.

## 10. Gap-tolerant mode

With `gap_tolerant: true`, air temperature and discharge may have gaps. The
record is split at each gap, and the model restarts after it. The first
`warmup_drop_days` of each stretch (15 by default) are simulated but not scored,
because the model is still settling. Stretches shorter than `min_segment_days`
(30 by default) are dropped.

**Which approach to use** (tested in [example 05](examples/05_gaps/README.md)):

| Your gaps in air temperature or discharge | What to do |
|---|---|
| Weeks to a year | Use gap-tolerant mode. Even a missing year changed later predictions by at most 0.07 °C. Interpolating across a season was much worse. |
| A few single days | Fill them, from a nearby station or by interpolation. |
| Many short gaps | Use gap-tolerant mode with a shorter warm-up (below), or fill them. |
| One day in five or more | Fill them; gap-tolerant mode would discard most of the record. |

Gaps in *water* temperature need nothing: the model simply is not scored there.

**Shortening the warm-up.** Each gap costs you the 15 days after it, so scattered
gaps can waste most of a record. Most rivers need less: 2 to 11 days on the 26
rivers tested. Run once with the defaults; if the run prints a note with shorter
values, use them and calibrate again. Do not set the warm-up to 0, because the
fit then looks better than it is.

**Keep in mind**

- `gaps_summary.txt` tells you how much data was used. Report it.
- Scores are not directly comparable with those of a complete record, because
  gaps often remove unusual periods such as floods.
- If periods of high flow are missing, set `Qmedia` yourself; otherwise the
  calculated mean flow is too low.
- The model gives no water temperature inside a gap.

## 11. Uncertainty (DE-MCMC) and sensitivity analysis

A best fit is a single line with no indication of how wrong it could be. This
section adds that. For the ideas behind it, in plain language and with figures,
read the [uncertainty guide](docs/UNCERTAINTY.md).

### Which tool for which question

| Your question | Tool | Section |
|---|---|---|
| How far could a daily prediction be from the truth? | `DE-MCMC` run, then a `FORWARD` run with intervals | §11, §12 |
| How likely is it that a limit was exceeded? What is the range of a weekly mean or yearly peak? | the same, keeping every simulation | §12 |
| What difference would a change in flow or climate make? | two paired `FORWARD` runs | §12 |
| Can I trust these ranges at my site? | cross-validation | §13 |
| How precisely do my data fix the parameters? | the parameter ranges of `DE-MCMC` | §11 |

None of these covers errors in your input data, or a change in the river itself,
such as a new dam.

### Parameter and prediction uncertainty

`run_mode: "DE-MCMC"` first finds the best fit. It then collects thousands of
other parameter sets that fit almost as well, and measures how large the model's
daily errors are and how long they last. Together these give a **prediction
interval**: a band that should contain, say, 90% of measured daily temperatures.

The minimum you need is the run mode; all other settings have good defaults:

```yaml
run_mode: "DE-MCMC"
uncertainty_options:
  prediction_interval: 90       # the level of the prediction band, in %
  parameter_interval: 90        # the level of the parameter ranges, in %
```

[Example 02](examples/02_uncertainty/README.md) walks through a run.

**Check two things before you use the result:**

1. **It converged.** The run prints `MCMC converged after ... steps`, which means
   it has collected enough parameter sets. If it has not converged by
   `mcmc_steps`, it stops with an error rather than give unreliable ranges. This
   usually means the data cannot fix all the parameters: try a simpler version.
2. **The band contains about the stated share of measurements.** The run reports
   this share for the calibration years. A good value there is expected. What
   counts is the share in years *not* used for calibration, which you get from a
   validation period (§12) or cross-validation (§13).

**About the parameters.** Version 8's parameters trade off against each other, so
several combinations fit almost equally well and individual values are uncertain.
Rely on the predictions rather than on single parameter values, and do not
combine the ends of several ranges.

**Output files**

| File | Contents |
|---|---|
| `MCMC_envelopes_*.csv` | the band for each day of the calibration period (`Twat_mod_lower`, `Twat_mod_p50`, `Twat_mod_upper`) |
| `MCMC_chain_*.csv` | the parameter sets collected (the "chain") |
| `MCMC_chain_*_meta.json` | the settings, convergence, error size (σ), error persistence (ρ) and coverage |
| `parameter_significance_*.csv` | each parameter's mean and range. `Significantly_Diff_From_Zero` says whether its 95% range excludes zero, where that question makes sense. |
| `parameter_correlation_*.png` | how the parameters move together |
| `MCMC_ensemble_*.npz` | every simulated series, with `save_ensemble: true` |

#### All uncertainty settings

Keep the defaults unless you have a specific reason to change them.

```yaml
uncertainty_options:
  prediction_interval: 90       # any level above 0 and below 100
  parameter_interval: 90
  save_ensemble: false          # true: keep every simulated series (needed for §12's statistics)
  noise_model: "ar1"            # errors last from day to day; "iid" treats each day as unrelated
  rho_timescale: "weekly"       # how persistence is measured; "daily" ignores errors that last for weeks
  likelihood: "least_squares"   # how parameter sets are judged; or "exact"
  strict_convergence: true      # stop if the sampling has not converged
  burnin_fraction: null         # override the automatic burn-in (0 to 1)
  on_divergent_draw: "drop"     # or "raise"
  max_divergent_fraction: 0.10
  # ar1_rho: 0.8                # FORWARD runs only: set the error persistence yourself
```

The three error settings have been tested against their alternatives, and the
defaults did best. In particular, `noise_model: "iid"` gives ranges for weekly
means that are far too narrow: on the Swiss rivers its 90% ranges contained only
39–59% of the measured values ([V5](validation/REPORT.md#v5)).
[docs/ERROR_MODEL.md](docs/ERROR_MODEL.md) gives the reasons for each default.

### Sensitivity analysis

`sensitivity_analysis: true` moves each parameter up and down a little, one at a
time, and reports how much the simulated temperature changes. Use
`sensitivity_perturbation_mode: "range"` to compare parameters with each other.

It shows which parameters matter most near the best fit. It is **not** an
uncertainty: it does not say how well your data fix the parameters.
[Example 06](examples/06_cross_validation/README.md#which-parameters-matter-most)
includes one.

## 12. Scenario runs and prediction intervals

`run_mode: "FORWARD"` runs an already calibrated model on any input file: other
years, naturalised flows, an abstraction, or a climate projection.

```yaml
run_mode: "FORWARD"
version: 8
paths:
  input_data: "data/scenario.csv"            # T_water is optional here
  output_dir: "output/scenario"
  calibration_metadata: "output/calibration/calibration_metadata.json"
uncertainty_options:
  prediction_interval: 90
  save_ensemble: true                        # keep every simulation
forward_options:
  enable_prediction_intervals: true
  mcmc_chain_path: "output/calibration/MCMC_chain_Station_A_series_1d.csv"   # from a DE-MCMC run
  random_seed: 42
  # n_samples: 1000                          # number of simulations
  # residual_sigma: null                     # default: taken from the chain's _meta.json
  # conformal_margins: "output/check/cv_conformal_margins.csv"   # widen the band (below)
```

The run draws 1,000 parameter sets from the calibration, simulates your file with
each, and adds realistic random errors. You get 1,000 plausible versions of what
the water temperature was or would be. [`pyair2stream.Model`](#73-several-steps-pyair2streammodel)
sets all of this up for you.

If the file has measurements, the run also reports how well it fits them, and the
share that lies inside the band.

| File | Contents |
|---|---|
| `Forward_Prediction_Envelopes_*.csv` | the band for each day |
| `Forward_Prediction_Ensemble_*.npz` | all simulated series (`save_ensemble: true`) |
| `Forward_Prediction_Ensemble_*_meta.json` | a record of the settings used |
| `forward_projection.png` | the simulation with its band |

### Weekly means, yearly peaks and counts of days

Compute these **in each simulated series**, then look at the spread. You cannot
read them off the daily band: the upper edge of the daily band is not the upper
edge of a weekly mean ([why](docs/UNCERTAINTY.md#7-weekly-means-yearly-peaks-days-above-a-limit)).

```python
from pyair2stream import scenario

ens, dates = scenario.load_ensemble("output/prediction/Forward_Prediction_Ensemble_<...>.npz")

stats = scenario.year_statistics(ens, dates, threshold=18)   # for each year, in every series:
peak = stats[2010]["highest 7-day mean"]                     #   also "highest daily mean", "days above threshold"
scenario.central_range(peak, 90)                             # the 90% range
(peak > 20).mean()                                           # the share of series above 20 °C

weekly = scenario.aggregate(ens, dates, how="mean", freq="7D")   # means, sums or maxima of fixed periods
warm_runs = scenario.exceedance(ens, 18, consecutive_days=3)     # days in runs of 3 or more above 18 °C
```

Years and periods that the file covers only in part are left out, with a warning.

### Correct yearly statistics for bias

The model can be consistently too warm or too cool on the hottest days. On the
Mentue, its yearly peaks were 0.6–0.8 °C too high in years it was not fitted to.
So before you report a yearly statistic:

1. Run a [cross-validation](#13-cross-validation) with your limit's threshold and
   season. It predicts each calibration year with that year hidden, and records
   how far off each yearly statistic was.
2. Shift the simulated statistic by the average of those errors:

```python
import pandas as pd

check = pd.read_csv("output/check/cv_yearly_statistics.csv")
dev = check[check.statistic == "highest 7-day mean"].deviation      # measured minus predicted, per year
peak_corrected = scenario.correct_statistic(peak, dev, seed=1)      # for a count of days, add lower=0
p_exceeded = (peak_corrected > 20).mean()
```

`correct_statistic` also widens the result to allow for the small number of
years. It needs at least 3 hidden years, and preferably 5 or more. Always apply
the correction, not only when the bias looks large, and report the check with the
result. On three Swiss rivers, 90% ranges for yearly statistics contained the
measured value in 73–92% of years without it and 85–94% with it
([V11](validation/REPORT.md#v11)).

[Example 03](examples/03_compliance/README.md) does this from start to finish.

### The mean of a season or a year

Some whole years run warmer or colder than the model, by more than its simulations
allow for. A range for a summer mean or a yearly mean taken straight from the
simulations is therefore **too narrow**: over the rivers of three regions, such 90% ranges
held in only 74–79% of hidden years, against 90% for the range below
([V21](validation/REPORT.md#v21)). Take the range from the hidden years of a [cross-validation](#13-cross-validation) instead, run
with the `season_months` of your question:

```python
summer = scenario.season_means(ens, dates, months=[6, 7, 8, 9])   # {year: its mean in every series}; no months: whole years

check = pd.read_csv("output/check/cv_long_means.csv")
dev = check[check.period == "season mean"].deviation              # or "yearly mean"
summer_2010 = scenario.correct_mean(summer[2010], dev, seed=1, lower=0.0)      # lower: your Tice_cover
scenario.central_range(summer_2010, 90)                           # the 90% range
```

It needs at least 3 hidden years and preferably 5 or more; with few years the range is
wide. Use it for any mean over more than about a month. It is not needed for the
difference between two paired scenarios.

### Predict only a few years beyond the calibration

A river can warm more than its air temperature and flow explain, and the calibration does
not know this. On 77 Swiss rivers, later years were warmer than predicted on 92% of them,
and corrected 90% ranges held less often the more years had passed:

| Years since the calibration years | Mean of the season | Mean of the year | Days above a threshold |
|---|---|---|---|
| 1–5 | 88–89% | 86–89% | 82–83% |
| 6 or more | 71–80% | 76–83% | 62–63% |

Cross-validation cannot show this, because it hides years between those it is fitted to.
So:

- calibrate with the most recent years you have, and again when new ones arrive;
- before you predict the future, calibrate without your last few years, predict them, and
  see whether the measurements are mostly above the prediction;
- treat scenarios for a distant, warmer climate as a comparison between scenarios, not as
  a forecast with a dependable range.

A `FORWARD` run or `Model.predict` prints a warning when it goes more than 5 calendar years
past the last measured water temperature of the calibration.

This was found after the fact ([report](validation/reports/CAMELS_CH_LATER_YEARS.md)).

### Widen a band that is too narrow (optional)

If cross-validation shows that your site's bands contain fewer measurements than
they should (`cv_interval_coverage.csv`, §13), you can widen them by a margin
based on how far the hidden years' measurements fell outside. In a `FORWARD`
run, set `forward_options.conformal_margins` to the cross-validation's
`cv_conformal_margins.csv`, or use `conformal=True` with `Model.predict`. The
band file then also has the widened band (`Twat_mod_lower_conformal`,
`Twat_mod_upper_conformal`).

For 7-day or 30-day means, apply the margin made for that length:

```python
margin = scenario.conformal_margin("output/check/cv_conformal_margins.csv", 90, window_days=7)
lower, upper = scenario.conformal_range(weekly, 90, margin, floor=0.0)      # floor: your Tice_cover
```

The method ("conformal prediction") needs at least 3 hidden years and preferably
5 or more. Report the column `inside_after` with your result: it tests the
widened band on each hidden year. Do not use the margins for yearly statistics or
for the difference between two scenarios.
[Example 02](examples/02_uncertainty/README.md) shows the effect.

### Comparing two scenarios

To find the effect of a change, both runs must use the **same** parameter sets
and errors, so that what they share cancels out. With `Model`, use
`paired_with=`. With settings files:

1. Run scenario A with `save_ensemble: true`.
2. Run scenario B with the same `mcmc_chain_path`, `save_ensemble: true`, and
   `forward_options.reuse_sample_indices_from` set to scenario A's
   `Forward_Prediction_Ensemble_<...>_meta.json`.
3. Subtract them:

```python
diff = scenario.paired_difference_from_files(
    "output/scenario_b/Forward_Prediction_Ensemble_<...>.npz",
    "output/scenario_a/Forward_Prediction_Ensemble_<...>.npz",
)   # B minus A: one row per simulation, one column per day
```

This refuses two runs that are not properly paired. The range of `diff` is the
uncertainty of the effect that comes from the parameters. It assumes the model's
other errors would be the same in both scenarios.
[Example 04](examples/04_scenario/README.md) works through a flow abstraction.

### Plots

```python
from pyair2stream import plots

ax = plots.prediction_range(ens, dates, window=7, limit=20)        # 7-day means and a 20 °C limit
ax.figure.savefig("prediction.png", dpi=150, bbox_inches="tight")
plots.yearly_statistic(stats, statistic="highest 7-day mean", limit=20)
plots.change({"abstraction": diff}, dates, by="month")             # or by="day", by="year"
```

Each function returns a matplotlib Axes, or draws on one you pass (`ax=`). Ranges
are 90% by default (`level=`). `prediction_range` can mark measurements outside
the band (`outside=True`) and add a widened one (`margin=`). Give `change` or
`yearly_statistic` a dict to compare several scenarios. The styles can be told
apart without colour.

## 13. Cross-validation

Cross-validation tests the model using only your calibration data. It hides one
year's water temperatures, fits the model to the other years, predicts the hidden
year, and repeats this for every year. It tells you:

- how well the model predicts years it has not seen;
- whether its uncertainty ranges can be trusted at your site;
- how much the parameters depend on which years are used.

```yaml
run_mode: "DE"                    # DE, PSO or LATHYP
Qmedia: 12.3                      # versions 4, 7, 8: REPLACE with your file's mean discharge, so every fit uses the same scale
cross_validation:
  enabled: true
  threshold: 18                   # °C, for "days above threshold" (default: the 90th percentile of the measurements)
  season_months: [6, 7, 8, 9]     # a year counts if 80% of these months was measured (default: the 4 warmest)
  # unit: "year"                  # or "n_years", with n_years_per_fold, to hide several years at a time
  # water_year_start_month: 1     # e.g. 10 for October-September years
  # min_valid_obs: 10             # skip years with fewer measurements
  # skip_first_year: false        # true: never hide the first year
  # min_train_years: 0            # never hide this many further first years
  # optimizer_overrides:          # cheaper settings for each fit
  #   n_run: 50
```

With `Model`, `m.check()` does all this with the calibration's settings. A year
the file covers only in part is used for fitting but not as a test.

**What to look at**

| File | What it tells you |
|---|---|
| `cv_error_by_fold.png` | the error in each hidden year. A year much worse than the others is one the model does not represent well. |
| `cv_bias_by_month.png` | whether the model is too warm or too cool in some months |
| `cv_interval_coverage.csv`, `.png` | the share of hidden days and 7-day means (in the figure, also 30-day means) inside the 50%, 80%, 90% and 95% ranges. Check the level you intend to report. |
| `cv_yearly_statistics_summary.csv` | whether the ranges for yearly peaks and counts held, and the model's average error in each (`mean_deviation`) |
| `cv_yearly_statistics.csv` | the same, year by year; used to correct yearly statistics (§12) |
| `cv_long_means_summary.csv` | whether the ranges for each season's and each year's mean held, as simulated and corrected (`share_inside`, `share_inside_corrected`) |
| `cv_long_means.csv` | the same, year by year; used for the range of a season's or a year's mean (§12) |
| `cv_conformal_margins.csv` | the margins for widening a band (§12) |
| `cv_results.csv` | the scores and parameters for each hidden year, then their mean and spread, the scores over all hidden days (`pooled`), and parameter intervals (below) |
| `cv_parameters_by_fold.png` | how much each parameter moves when a year is left out |

With fewer than about 5 hidden years, these checks say little.

**For predictions of the future**, also test the model on your latest years only
(`paths.validation_data`). Cross-validation uses later years to predict earlier
ones, which is slightly easier.

**Parameter intervals.** The rows `jackknife_90_lower` and `jackknife_90_upper`
give approximate 90% intervals for each parameter, a second opinion on those from
`DE-MCMC`. Do not use the row `std` as an uncertainty: it is far too small,
because the fits share most of their data. For poorly fixed parameters the
intervals also depend on the random seed, so repeat the run with a second one.

Example [06](examples/06_cross_validation/README.md) uses cross-validation to
compare model versions, and [03](examples/03_compliance/README.md) to check a
probability. [Methods §11](docs/METHODS.md#11-cross-validation) gives the exact
procedure.

## 14. Checklist for results that support a decision

Before you use a result for a permit, a compliance assessment or any other
decision:

1. **The model predicts new years well**, in a validation file or by
   cross-validation.
2. **No parameter sits on a bound** (`summary.md` says so if one does).
3. **There is no consistent error in the season that matters**
   (`bias_by_month_validation_*.png` or `cv_bias_by_month.png`).
4. **The uncertainty is honest.**
   - The MCMC run converged.
   - The range you report contained about the stated share of measurements in
     years not used for calibration. If not, widen it (§12).
   - Weekly means, runs of days and yearly statistics were computed in each
     simulation, and yearly statistics were corrected (§12).
   - Probabilities are reported as probabilities, with the check, not as yes or
     no.
5. **The question is within the model's scope.** It gives daily means: a limit on
   daily maxima needs a separate, justified step. Air temperatures or flows
   outside the calibrated range are extrapolation.
6. **The analysis can be repeated.** Keep the settings file (with `random_seed`),
   the input files, the pyair2stream version or commit, the output of
   `pip freeze`, and the output folder.

[Methods §16](docs/METHODS.md#16-limitations-and-good-practice) lists the model's
assumptions and limits. The
[uncertainty guide §15](docs/UNCERTAINTY.md#15-reporting-a-result) shows how to
word a result, and [validation/README.md](validation/README.md) summarises the
evidence behind the software.
