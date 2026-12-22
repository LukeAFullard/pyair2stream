# pyair2stream User Guide

This guide takes you from installing pyair2stream to reading its results. You
do not need to be a modelling expert. For exactly what the software computes,
see [docs/METHODS.md](docs/METHODS.md).

## Contents

1. [What you're running](#1-what-youre-running)
2. [Install](#2-install)
3. [Your first run: the bundled example](#3-your-first-run-the-bundled-example)
4. [Choosing a model version and integrator](#4-choosing-a-model-version-and-integrator)
5. [Preparing your own data](#5-preparing-your-own-data)
6. [Configuration reference](#6-configuration-reference)
7. [Running the model](#7-running-the-model)
8. [Understanding the output files](#8-understanding-the-output-files)
9. [Troubleshooting](#9-troubleshooting)
10. [Gap-tolerant mode](#10-gap-tolerant-mode)
11. [Uncertainty (DE-MCMC) and sensitivity analysis](#11-uncertainty-de-mcmc-and-sensitivity-analysis)
12. [Scenario runs and prediction intervals](#12-scenario-runs-and-prediction-intervals)
13. [Cross-validation](#13-cross-validation)
14. [Checklist for results that support a decision](#14-checklist-for-results-that-support-a-decision)

## 1. What you're running

pyair2stream predicts a river's daily mean water temperature. It uses daily
mean air temperature and, for some model versions, daily mean discharge (flow).
The model is one small equation with 3 to 8 numbers in it, the **parameters**.
They are not measured. Instead, pyair2stream finds the values that best match
your measured water temperature.

A normal run does two things:

1. **Calibrates**: it finds the parameter values that best reproduce the water
   temperature in your **calibration** file.
2. **Validates**: it runs the model with those parameters on a separate
   **validation** file, if you give one. The model was not fitted to those
   years, so the validation score shows how well it predicts.

You control a run with one settings file (YAML) and your data files (CSV).

**The usual workflow:**

1. Prepare a calibration file and a validation file (§5).
2. Write a settings file (§6).
3. Run the model (§7).
4. Read the results and check the fit (§8).
5. If you need them: uncertainty ranges (§11), scenarios (§12) and
   cross-validation (§13).
6. Before you use the results for a decision, work through the checklist
   (§14).

**Words used in this guide:**

| Word | Meaning |
|---|---|
| calibration | fitting the parameters to measured water temperature |
| validation | testing the fitted model on years it was not fitted to |
| parameters | the 3–8 numbers in the equation (`a1` to `a8`, §6) |
| run mode | what a run does: calibrate, add uncertainty, or run a scenario (§6) |
| residual (error) | simulated minus measured water temperature on a day |
| `Qmedia` | the mean discharge of the calibration file; the model uses flow relative to it (§6) |

## 2. Install

You need Python 3.9 or newer. It is tested on Python 3.9, 3.12 and 3.14.

```bash
pip install pyair2stream
pyair2stream --help        # check that it installed
```

The examples and their data are in the repository, not in the installed package.
To run them, or to use the latest development version, install from a copy of it:

```bash
git clone https://github.com/LukeAFullard/pyair2stream.git
cd pyair2stream
pip install ".[examples]"
```

## 3. Your first run: the bundled example

This example uses the Mentue, a small Swiss river (`data/switzerland/`). It
calibrates on 2002–2009 and validates on 2010–2012. **Run it from the
repository's top folder**, because the paths in its settings file start there
([§7.1](#71-run-from-the-right-directory)):

```bash
pyair2stream --config examples/01_quickstart/config.yaml
```

or, in Python ([§7.2](#72-from-python)):

```python
import pyair2stream
result = pyair2stream.run("examples/01_quickstart/config.yaml")
```

It takes under a minute. You should see, among other lines (the command line
also prints a banner first):

```
mean, TSS and standard deviation (calibration)
9.73069 96513.81949 5.76298
Pop. Size (particles) = 50, Max Generations (runs) = 100
DE Finished. Best internal negated objective: -0.987657
L-BFGS-B Finished. Best internal negated objective: -0.987927
Efficiency Index in calibration 0.9879265649786034
Consistency check passed.
mean, TSS and standard deviation (validation)
9.67611 37744.04425 5.87375
```

The settings file sets `random_seed: 42`, so your numbers should be the same.
What they mean:

- The calibration score (NSE) is 0.988. A perfect fit would be 1.
- In the validation years, NSE is 0.982 and the typical daily error (RMSE) is
  0.78 °C. These are in `goodness_of_fit_validation_DE_NSE_Mentue.csv`.
- `validation_DE_NSE_Mentue.png` shows the measured and simulated
  temperatures.

[§8](#8-understanding-the-output-files) explains every output file.
[examples/](examples/README.md) has eight more worked examples: uncertainty,
temperature limits, flow scenarios, gaps, cross-validation and sensitivity,
preparing data from raw files, a warmer climate, and the stability of the
integrators.

## 4. Choosing a model version and integrator

### Model version (`version`)

| Version | Parameters | Needs discharge? | Seasonal term? | Use it when... |
|:-:|:-:|:-:|:-:|---|
| 3 | 3 | no | no | you want a quick baseline from air temperature only |
| 4 | 4 | yes | no | discharge matters, but there is no extra seasonal effect |
| 5 | 5 | no | yes | you have no reliable discharge, but there is a seasonal effect that air temperature does not explain (for example groundwater or snowmelt) |
| 7 | 7 | yes | yes | you want the full model without the discharge exponent `a4` |
| 8 | 8 | yes | yes | you have good discharge data: the usual starting point |

Start with version 8, or version 5 if you have no discharge data. Then compare
it with simpler versions on the **validation** years. A version that fits the
calibration years better but predicts the validation years worse is
over-fitted. Choose the simplest version that predicts well. Cross-validation
(§13, [example 06](examples/06_cross_validation/README.md)) is the most
thorough way to compare versions.

On the three Swiss rivers tested, versions 7 and 8 predicted unseen years best
([validation V5](validation/REPORT.md#v5)). The Rhône's summer temperature
depends strongly on its flow. There, the versions without discharge (3–5) did
hardly better than simple alternatives
([V9](validation/REPORT.md#v9), [V10](validation/REPORT.md#v10)).

**Is the model better than a regression?** A regression of water temperature
on air temperature is quicker to fit. In
[validation V17](validation/REPORT.md#v17), on 3 Swiss and 23 British Columbia
rivers, version 8 predicted daily temperatures in new years better than every
regression on 23 of the 26 rivers. On yearly peaks, the hottest days and the
2021 heat dome its lead was smaller: it did better than every regression on 13
to 16 of the 23 British Columbia rivers, and on the yearly peaks of only 1 of
the 3 Swiss rivers. If your question is about peaks or hot spells,
compare the model with a regression on your own validation years. The best
regression was usually an S-curve on air temperature averaged over the last
few days or weeks; for daily temperatures, a straight line on the day's air
temperature was the worst regression on every river.

### Integrator (`integrator`)

The integrator is the numerical method that steps the equation forward one day
at a time. **Keep the default, `CRN`** (Crank–Nicolson). It is stable for any
flow and parameters, and the model's authors recommend it. `EXP` is also
always stable.

`RK4`, `RK2` and `EUL` are there to reproduce the original Fortran exactly.
They can become unstable when the flow differs from the calibration flows.
Then they give wrong numbers. Never use them for scenario runs
([§9.1](#91-numerical-stability-and-the-choice-of-integrator),
[example 09](examples/09_integrator_stability/README.md)).

## 5. Preparing your own data

Make one CSV file for each period: one for calibration and, ideally, one for
validation. Each needs these columns:

| Column | Needed? | Notes |
|---|---|---|
| `Date` | yes | for example `2020-01-31`; any date format pandas can read |
| `T_air` | yes | daily mean air temperature (°C) |
| `T_water` | yes | daily mean measured water temperature (°C); gaps are allowed |
| `Discharge` | for versions 4, 7 and 8 | daily mean flow, in any unit; can be left out for versions 3 and 5 |

```csv
Date,T_air,T_water,Discharge
2020-01-01,5.2,4.1,12.5
2020-01-02,4.8,,11.8
2020-01-03,6.1,4.0,10.2
```

**The rules.** A run checks every file it reads (the calibration file, a
scenario file and the validation file) before it calibrates anything. If a rule
is broken, it stops with a message that names the file, the column and the
first line with the problem.

- **Give a row for every calendar day.** Never skip a date. Show a missing
  value as an empty cell or `-999`.
- **Use only those two codes for missing values.** Other codes, such as `-99`
  or `9999`, are read as real temperatures. The program warns if a temperature
  looks implausible, but replace such codes with empty cells first.
- **`T_air` and `Discharge` must have no gaps.** If yours have gaps, fill them
  or use [gap-tolerant mode](#10-gap-tolerant-mode).
- **Discharge must be above zero** for versions 4 and 8. Version 7 accepts
  zero flow ([§9.2](#92-zero-or-negative-discharge)).
- **A calibration file must be at least 365 days long.** The model has
  parameters for the yearly cycle, which cannot be fitted from part of a year.
  A file may start on any day.
- **Validation and scenario files need at least 30 days**, but a year or more
  is recommended. A shorter file is used with a warning: a few weeks say little
  about how the model does in other seasons. The model starts from the
  conditions of the file's first day, so its first `warmup_drop_days` (default
  15) are not scored and are marked `warm_up = 1` in the output file. If you
  care about a particular period, start the file at least that many days
  before it. A validation file shorter than 30 days is skipped, with a warning.
- **Calibration and validation files need a `T_water` column with some
  measurements.** A scenario file does not.
- **Keep the validation years separate from the calibration years.** If the
  same measured days are in both files, the run warns: the validation score
  then does not test the model on new data.

**Choosing the calibration and validation years.** Use most of your years for
calibration: several years are better than one. Keep at least one full year
for validation, preferably two or three. The validation years should include
the conditions you care about, such as hot summers or low flows. If you cannot
spare any years, use cross-validation (§13) instead.

**How many years do you need?** On the three Swiss rivers, 3 years of data
predicted later years almost as well as 7 to 21 years: the median error was at
most 0.03 °C larger ([validation V16](validation/REPORT.md#v16)). One year was
often enough too. But an unusual year, such as a heatwave summer, made the
predictions of other years up to 0.18 °C worse. So with only one or two years,
expect larger errors in other years, and check the model on validation years.

**Climate-model data** often uses a 365-day calendar with no leap days.
Declare it with `calendar: "noleap"`: the file then has real dates without
29 February. Do not pad such data with invented dates, or the seasonal term
will drift out of step. A file with 29 February rows is refused; with
`drop_29_february: true` those rows are removed instead, and the run warns how
many, and how many water-temperature measurements went with them.

Some climate models use a **360-day calendar** (twelve months of 30 days, with
30 February). pyair2stream does not accept it: its dates, outputs and plots
cannot hold 30 February, and relabelling the rows with ordinary dates would
put the months out of step with the model's seasons by about 5 days a year.
Convert such a file to the standard calendar first. With xarray:

```python
import numpy as np
import xarray as xr

ds = xr.open_dataset("gcm_360day.nc")         # daily air temperature and discharge
ds = ds.convert_calendar("standard", align_on="year", missing=np.nan, use_cftime=False)
ds = ds.interpolate_na("time")                # fill the 5 or 6 days added to each year
ds.to_dataframe().reset_index().rename(columns={"time": "Date"})   # then rename the columns as in this section
```

`align_on="year"` spreads the added days evenly through each year, and
`interpolate_na` fills each one from the days either side. This is a choice
about your data: record it with your results.

**Building the file from raw data.** pyair2stream has two helpers:

```python
import pyair2stream

# Daily means from separate raw files, on a complete daily calendar
df = pyair2stream.merge_timeseries([
    {"file_path": "raw/air.csv",   "date_col": "time", "value_col": "temp", "standard_col_name": "T_air"},
    {"file_path": "raw/water.csv", "date_col": "time", "value_col": "temp", "standard_col_name": "T_water"},
    {"file_path": "raw/flow.csv",  "date_col": "time", "value_col": "flow", "standard_col_name": "Discharge"},
], output_file="data/all_days.csv")

# The checks a run would make, and a report of missing data and usable stretches
summary, report = pyair2stream.analyze_timeseries(df, version=8, source="data/all_days.csv")
print(report)
```

`analyze_timeseries` makes exactly the checks a run makes, with the same
settings (`version`, `gap_tolerant`, `calendar`, and `period`: `"calibration"`,
`"validation"` or `"scenario"`). Its report starts with "A run would accept this
data" or "A run would STOP on this data", followed by the reasons. It also
counts dates with no row as missing days.

`merge_timeseries` reports what it cannot use:

- rows whose time it cannot read are left out, with a warning;
- values of `-999` are treated as missing;
- text that is not a number (such as `ERR`) stops it. If the text is a code for
  "missing", list it, for example `"na_values": ["ERR"]` in that file's
  settings;
- days with fewer than half the usual number of readings get a warning. Their
  daily mean may be wrong: a day with only daytime readings gives a mean that is
  too high. To leave such days blank, set `min_readings_per_day`, for example
  `merge_timeseries([...], min_readings_per_day=20)` for hourly data.

[Example 07](examples/07_preparing_data/README.md) builds a daily file from raw
logger files and checks it.

## 6. Configuration reference

Every key is optional, except where marked. The defaults are shown.

```yaml
# --- Names (used in the output file names) ---
project_name: "pyair2stream_project"
station_name: "AirStation"
water_station: "AirStation"       # default: the same as station_name ("WaterStation" if that is not set either)
series: "series"                  # any short label

# --- Model ---
version: 8                  # 3, 4, 5, 7 or 8 (§4)
integrator: "CRN"           # CRN, EXP, RK4, RK2 or EUL (§4)
Tice_cover: 0.0             # water temperature is never simulated below this (°C)
calendar: "standard"        # standard or noleap (§5)
drop_29_february: false     # noleap only: true removes 29 February rows instead of refusing the file
min_theta_floor: null       # e.g. 1.0e-6 to allow days with zero flow (§9.2)
Qmedia: null                # mean discharge used to scale the flow; a FORWARD run of version 4, 7 or 8 needs it, or paths.calibration_metadata (below)

# --- Calibration ---
run_mode: "DE"              # DE, PSO, LATHYP, DE-MCMC or FORWARD (below)
objective_function: "NSE"   # the score to optimise: NSE, KGE or RMS (docs/METHODS.md §7)
time_resolution: "1d"       # score daily values ("1d"), N-week means (e.g. "2w") or monthly means ("1m")
prc: 1.0                    # weekly/monthly scoring: the share of a week's or month's days that must be measured (above 0, at most 1); a month only partly in the file counts its missing days as unmeasured
random_seed: null           # an integer makes results exactly repeatable

parameter_bounds:           # needed for calibration: 8 values each, for a1..a8
  min: [-5, -5, -5, -1, 0,  0,  0, -1]
  max: [15, 1.5, 5,  1, 20, 10, 1,  5]

# parameters_forward: [8 values]   # FORWARD only; default: from paths.calibration_metadata

optimization:
  n_run: 100                # DE: the most generations; PSO: iterations; LATHYP: samples
  n_particles: 50           # DE: population = n_particles x 8; PSO: number of particles
  tol: 0.001                # DE only: stop early once the population's scores agree this closely
  c1: 2.0                   # PSO only: pull towards each particle's own best
  c2: 2.0                   # PSO only: pull towards the swarm's best
  wmax: 0.9                 # PSO only: starting inertia
  wmin: 0.4                 # PSO only: final inertia
  mcmc_walkers: 32          # DE-MCMC only: at least 2 x the number of calibrated parameters
  mcmc_steps: 20000         # DE-MCMC only: the most steps; it stops once converged (§11)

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

`mineff_index`, from Fortran settings files, is accepted but does nothing.
`0_*.csv` always records every parameter set tried.

### Parameters `a1`–`a8`

| Parameter | What it does in the equation (docs/METHODS.md §5) |
|---|---|
| `a1` | a constant heat input |
| `a2` | the effect of air temperature |
| `a3` | how fast water temperature returns to balance |
| `a4` | how discharge changes the river's thermal inertia (an exponent) |
| `a5` | a constant term, scaled by discharge |
| `a6` | the size of an extra yearly cycle |
| `a7` | the timing of that cycle, as a fraction of the year (0 and 1 are the same day; if the best fit is close to either, use bounds of 0.5 to 1.5, so that New Year is inside the range) |
| `a8` | a return-to-balance term, scaled by discharge |

You always give 8 bounds. Parameters your version does not use are set to
zero for you. The bounds shown above are the original authors' ranges and a
good start. If a fitted value ends up exactly on a bound, widen that bound and
calibrate again.

**With weekly or monthly scoring** (`time_resolution` other than `"1d"`), set
the minimum of `a2` and `a3` to 0. Otherwise the fit can end on parameters
whose daily simulation zigzags between 0 °C and high values. The zigzag
averages out over a week or a month, so it can score well. In a test with known
parameters, this happened in 8 of 30 weekly-scored calibrations
([V4](validation/REPORT.md#v4)). pyair2stream warns when it happens.

### Run modes (`run_mode`)

| Mode | What it does |
|---|---|
| `DE` | Calibrates with Differential Evolution, then a local search. **Recommended.** |
| `PSO` | Calibrates with Particle Swarm Optimisation, as the original Fortran does. Less reliable: check that it converged. |
| `LATHYP` | Tries many parameter sets spread over the bounds (Latin hypercube). This explores; it does not optimise. |
| `DE-MCMC` | Calibrates with `DE`, then measures the uncertainty of the parameters and predictions (§11). Needs `objective_function` NSE or RMS. |
| `FORWARD` | Does not calibrate. Runs given parameters, for example on a scenario (§12). |

### Qmedia: keep it fixed when discharge changes

The model never uses discharge directly. It uses `Discharge / Qmedia`, where
`Qmedia` is the mean discharge of the calibration file. The fitted parameters
only make sense with that `Qmedia`.

`Qmedia` is the mean of every day of the calibration file that has a
discharge. Days of zero flow count when the model simulates them (version 7, or
`min_theta_floor` set), as in the original Fortran; otherwise they are left out.

So when you run the model on a changed flow, keep the calibration's `Qmedia`.
If you recomputed it from the new flows, the change would cancel out. For
example, if all flows rose by half and `Qmedia` was recomputed, the model would
show no change in temperature at all.

A `FORWARD` run therefore needs the calibration's `Qmedia`. The best way is to
point `paths.calibration_metadata` at the `calibration_metadata.json` the
calibration wrote. This also:

- supplies the fitted parameters;
- checks that `version`, `integrator`, `Tice_cover` and `min_theta_floor` match
  the calibration, and stops if they don't (the parameters only mean something
  with the settings they were fitted with);
- warns if any of the scenario's flows go outside the calibrated range, with
  the number of days and the first one (days of zero flow run at
  `min_theta_floor` count too).

You can also set `Qmedia:` yourself.

## 7. Running the model

```bash
pyair2stream --config path/to/config.yaml
```

### 7.1 Run from the right directory

The paths under `paths:` are relative to the folder you run the command
**from**, not to the settings file. So either run from the folder they are
relative to, or use full paths.

### 7.2 From Python

`pyair2stream.run` does exactly what the command line does, and returns the
results:

```python
import pyair2stream

result = pyair2stream.run("config.yaml")          # or a dict with the same keys
result.scores["validation"]["RMSE"]               # the validation RMSE, °C
result.parameters                                 # {"a1": ..., "a8": ...}: the best fit
result.messages                                   # the warnings and notes the run printed
result.output_dir, result.summary                 # the output folder and its summary.md
result.files                                      # the files this run wrote
```

- `config` can be the path of a settings file, or a dict with the same keys.
  A dict is handy for loops: change one setting, run again.
- `verbose=False` runs without printing. The warnings and notes are still in
  `result.messages` and in `summary.md`.
- Errors raise exceptions: for example a `ValueError` naming the file, column
  and line of a problem in the data.
- `result.scores` has the scores of `goodness_of_fit_*.csv`, under
  `"calibration"` and `"validation"`. A `FORWARD` run's are under `"forward"`,
  a cross-validation run's (all held-out days together) under
  `"cross-validation"`.
- `result.data` holds the run's internal state, for advanced use.

For example, to compare model versions:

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

A prediction with uncertainty takes several runs: calibrate (DE-MCMC), check
by cross-validation, then predict, perhaps for several scenarios. Each later
run needs the calibration's files (its parameters, `Qmedia`, MCMC sample) and
the same model settings. `pyair2stream.Model` holds the settings once and
passes the files on:

```python
import pyair2stream

m = pyair2stream.Model("settings.yaml", output_dir="output")    # or a dict with the same keys
m.calibrate()                                                   # DE-MCMC on paths.input_data
m.check()                                                       # cross-validation of the calibration years
m.predict("2010-2012.csv", name="baseline", conformal=True)     # 1,000 series, widened by the margins
m.predict(scenario_df, name="drier", paired_with="baseline")    # a DataFrame; the same parameter sets
diff = m.difference("drier", "baseline")                        # simulation by simulation (§12)
```

- **The settings** are those of a calibration (§6): station, version,
  integrator, seed, bounds, `uncertainty_options`, and `paths.input_data` (the
  calibration data; `paths.validation_data` too, if you have it). A
  `cross_validation` block is used by `check` only. `run_mode` names the
  optimizer (default `DE`); each step sets its own run mode.
- **The steps.** `calibrate()` runs DE-MCMC (`uncertainty=False`: a best fit
  only). `check()` runs the cross-validation of §13 with the calibration's
  `Qmedia`, error model and level, so its coverage and margins apply to the
  predictions; `cross_validation={...}` adds settings for it. `predict(data,
  name=...)` is a FORWARD run (§12): `data` is a file or a DataFrame (Date,
  T_air, Discharge, and T_water where measured). It draws 1,000 parameter sets
  (`n_samples=`) and keeps every series (`save_ensemble=True`). `paired_with=`
  reuses an earlier prediction's parameter sets; `conformal=True` widens the
  intervals by `check`'s margins.
- **The record.** Each step runs in its own folder (`output/calibration`,
  `output/check`, `output/<name>`). Its settings are first written to
  `output/<step>.yaml`, and the step runs from that file, as it would from a
  settings file written by hand: `pyair2stream --config output/check.yaml`
  runs it again. A DataFrame is written to `output/inputs/<name>.csv` first. Each
  step returns its result, as `run` does (§7.2).
- **Kept the same.** Settings the parameters depend on (version, integrator,
  station, series, `Tice_cover`, `min_theta_floor`, `calendar`, `Qmedia`, the
  error model) cannot be changed in one step: `changes={...}` changes anything
  else for one step only, for example
  `m.predict(..., changes={"forward_options": {"n_samples": 500}})`. FORWARD
  runs also refuse a chain, calibration or margins file made with other
  settings (§12).
- **Later sessions.** `m.use_calibration("output/calibration")`,
  `m.use_check("output/check")` and `m.use_prediction("baseline",
  "output/baseline")` take up earlier steps without running them again.
- **Reading the results.** `m.ensemble(name)` gives a prediction's series and
  dates, `m.difference(name, baseline)` the paired difference, and
  `m.margins()` the conformal margins.

Examples [02](examples/02_uncertainty/README.md),
[03](examples/03_compliance/README.md), [04](examples/04_scenario/README.md)
and [08](examples/08_climate/README.md) use it. For a single run,
`pyair2stream.run` is simpler.

## 8. Understanding the output files

All files go to `output_dir`. Their names include the run mode, the score
(objective), the station, the series label and the time resolution. Every plot
is saved as a PNG and as a PDF. In a `FORWARD` run, the files named
`calibration_*` below are named `forward_projection_*` instead (they describe
the input file of that run).

**Start with `summary.md`.** Every run writes this one-page summary: the
settings, the data used, the scores, the parameters (and whether any sits on a
bound), the uncertainty (after `DE-MCMC` or a `FORWARD` run with intervals),
every warning and note the run printed, the figures, and what each output
file is. `summary.html` is the same page for a web browser, with the figures
inside it, so it can be sent as one file.

Several runs may share an output folder (for example a calibration and its
FORWARD runs). A run then warns that the folder already holds files from
earlier runs, and its summary describes only the files it wrote. It counts the
others and names those it replaced, such as the earlier `summary.md`: copy a
summary elsewhere first if you want to keep it, or give each run its own folder.

### What to check first

After a calibration, look at these, in this order:

1. **The validation score.** Open `goodness_of_fit_validation_*.csv`. NSE close
   to 1 and a small RMSE are good. Compare them with the calibration scores in
   `goodness_of_fit_calibration_*.csv`. Validation is usually a little worse.
   Much worse means the model does not predict well.
2. **The time-series plot.** Open `validation_*.png`. The lower panel shows the
   residuals (the errors). Look for long stretches where they stay on one side
   of zero. Those are periods the model gets wrong, for example after the river
   froze, or in an unusual summer.
3. **The error by month.** Open `bias_by_month_validation_*.png`. It shows the
   average error in each month and season, with a 95% interval. If the interval
   does not include zero, the model is too warm or too cool in that month.
   Check the months your question is about.
4. **The parameters.** In `dottyplots_*.png`, check that no parameter is
   squeezed against the edge of its bounds. If one is, widen that bound.
5. **The search.** In `convergence_*.png`, the best score should flatten out.
   If it is still climbing at the end, increase `n_run`.

### Every output file

| File | Contents |
|---|---|
| `summary.md` | a one-page summary of the run: settings, data, scores, parameters, uncertainty, warnings and notes, the figures, and what each file is |
| `summary.html` | the same page for a web browser, with the figures inside it (one file to send) |
| `filled_water_temperature_<period>.csv` | `<period>` is `calibration`, `validation` or `forward`. One row per day of that file: `T_water_measured`, `T_water_model`, `T_water_filled` (the measurement where there is one, the model's value otherwise) and `source` (`measured`, `model` or `none`). Where the output files have `warm_up` (gap-tolerant runs, files shorter than a year), it is copied: on those days the model is still settling, so its values are less reliable. After `DE-MCMC` (calibration file only), or a `FORWARD` run with intervals, also the model's prediction range (`model_lower_90`, `model_upper_90` for a 90% range). |
| `1_*.out` | line 1: the 8 fitted parameters; line 2: the calibration score; line 3: the validation score (if run). With `objective_function: "RMS"` the score is written as minus the RMSE. |
| `2_*.csv` / `3_*.csv` | one row per day of the calibration / validation file: `Year, Month, Day, Tair, Twat_obs, Twat_mod, Twat_obs_agg, Twat_mod_agg, Q`. `_agg` are the values actually scored; `-999` means none. Gap-tolerant runs add `Tair_gap, Q_gap, segment_id`. `warm_up` (gap-tolerant runs, and files shorter than a year) is 1 on the unscored days at the start of each segment or file. |
| `goodness_of_fit_<period>_*.csv` | N, NSE, R² (squared correlation), RMSE, MAE, AIC and BIC, for `calibration` and `validation` (`forward_projection` in a `FORWARD` run whose file has measurements). The `full_simulation` file repeats the calibration scores, because only measured days are scored. |
| `calibration_*.png`, `validation_*.png` | measured and simulated water temperature on the measured days, with the residuals below |
| `full_simulation_*.png` | the calibration period again, on every day, including days without a measurement |
| `predicted_vs_measured_*.png` | simulated against measured temperature |
| `residual_diagnostics_*.png` | the residuals' histogram, normal Q-Q plot and autocorrelation. Use it to check the assumptions behind the uncertainty ranges. |
| `bias_by_month_<period>_*.csv` / `.png` | the mean error (simulated minus measured) for each month, each season and the whole year, with a 95% interval; the unscored `warm_up` days are left out ([docs/METHODS.md §7](docs/METHODS.md#7-measuring-the-fit)) |
| `0_*.csv`, `convergence_*.png`, `dottyplots_*.png` | every parameter set tried; the best score so far against the number of tries (it should flatten out); the score against each parameter |
| `calibration_metadata.json` | `Qmedia`, the calibrated flow range, version, integrator, parameters, seed and the settings that go with them (`Tice_cover`, `min_theta_floor`, `calendar`, `gap_tolerant`, `time_resolution`). Later runs reuse it. Not written by `FORWARD` runs. |
| `parameters.txt` | the bounds actually used |
| `gaps_summary.txt` | gap-tolerant runs: the stretches of data used |
| `sensitivity_*` | §11 |
| `MCMC_*`, `parameter_significance_*`, `parameter_correlation_*` | §11 |
| `Forward_Prediction_*`, `forward_projection.png` | §12 |
| `cv_results.csv`, `cv_error_by_fold.*`, `cv_parameters_by_fold.*`, `cv_bias_by_month.*`, `cv_yearly_statistics*.csv`, `cv_interval_coverage.*`, `cv_conformal_margins.csv` | §13 |

### Reading the scores

- **NSE** (Nash–Sutcliffe efficiency): 1 is perfect. 0 means the model is no
  better than always guessing the average temperature. Above 0.9 is common for
  daily water temperature with this model.
- **RMSE** (root-mean-square error) and **MAE** (mean absolute error) are in °C.
  They are the typical size of the error of the scored values: daily values,
  or weekly or monthly means if `time_resolution` is not `"1d"`. Every score in
  these files is computed on the scored values.
- **R²** only measures correlation. It can be high even when the model is
  always too warm. Always check NSE or RMSE too.
- **AIC and BIC** (lower is better) compare model versions on the same data.
  They assume that the daily errors are independent. Real errors last for
  days, which makes AIC and BIC favour the more complex versions. Use them as a
  rough guide, next to the validation scores.

## 9. Troubleshooting

| Message | What to do |
|---|---|
| `Configuration file not found` | Check the path and the folder you run from ([§7.1](#71-run-from-the-right-directory)). |
| `Invalid version` / `run_mode` / `integrator` / `objective_function` / `time_resolution` | Use one of the values the message lists. |
| `parameter_bounds.min must be a list of exactly 8 numbers` (or `parameters_forward`) | Give 8 values, one for each parameter, a1 to a8. |
| `parameter_bounds: min > max` | Swap or correct the bounds of the parameter it names. |
| `No parameter is free to calibrate` | Add `parameter_bounds`. |
| `Missing calibration data file` / `Missing validation data file` | Check `paths.input_data` or `paths.validation_data`. |
| `... is 29 February, which the noleap calendar does not have` | Remove the 29 February rows, set `drop_29_february: true` to have them removed, or use `calendar: "standard"` if the file has real dates with leap days ([§5](#5-preparing-your-own-data)). |
| `must be continuous at a daily time scale` | The message says which problem it is: a date with no row (add a row; its values may be empty), a date that appears twice (remove one of the rows), or dates out of order (sort the rows by date). |
| `Date is blank on line ...` / `cannot be read as a date` | Write every date as `YYYY-MM-DD`, in the same format on every row. |
| `value(s) that are not numbers` | Replace text such as `n.a.` with an empty cell, or write `-999`. Use a point, not a comma, as the decimal separator. |
| `The series of observed air temperature / discharge ... must be complete` | Fill the gaps, or use [gap-tolerant mode](#10-gap-tolerant-mode). The message names the first missing day. |
| `Missing 'T_air' column` (or another column) `(found 'T_air ' ...)` | Column names must match exactly: check for spaces and capital letters. |
| `Missing 'Discharge' column` | Versions 4, 7 and 8 need discharge. |
| `Missing 'T_water' column` / `has no water temperature measurements` | Calibration and validation files need measured water temperature. If a validation file has none, remove `paths.validation_data`. |
| `has only ... day(s); at least 365 are required` | A calibration file needs at least a year of data, for the parameters of the yearly cycle. |
| `has only ... day(s); at least 30 are required` | A scenario file needs at least 30 days. |
| `Warning: ... validation will be skipped` | The validation file is shorter than 30 days. Give it more days, or remove it. |
| `Warning: ... has ... days, less than a year` | The file is used, but its first days are not scored ([§5](#5-preparing-your-own-data)). A year or more is recommended. |
| `Warning: warmup_drop_days=... is shorter than` | Gap-tolerant mode or a file shorter than a year: increase `warmup_drop_days` as the message suggests ([§10](#10-gap-tolerant-mode)). |
| `Warning: ... are also measured days of the calibration file` | The validation file repeats calibration days. Use separate years ([§5](#5-preparing-your-own-data)). |
| `Non-positive discharge (Q <= 0)` | See [§9.2](#92-zero-or-negative-discharge). |
| `Negative discharge in ...` | Flow cannot be negative: it is almost certainly a missing-value code. Write missing values as `-999` or leave the cell blank ([§9.2](#92-zero-or-negative-discharge)). |
| `Zero or negative discharge in ...` (gap-tolerant mode) | A calibration or validation run treats those days as gaps; a FORWARD run stops. Set `min_theta_floor` to simulate them, or correct the data ([§9.2](#92-zero-or-negative-discharge)). |
| `Note: Zero discharge in ...: ... Version 7 simulates them with theta = 0` | Information only. Check that the river really had no flow on those days ([§9.2](#92-zero-or-negative-discharge)). |
| `FORWARD mode requires an explicit Qmedia` | Set `paths.calibration_metadata` or `Qmedia:` ([§6](#qmedia-keep-it-fixed-when-discharge-changes)). |
| `Both Qmedia: ... and paths.calibration_metadata ... were supplied and disagree` | Remove `Qmedia:`; the calibration's value is the right one. |
| `calibration_metadata version (...) does not match` / `calibration_metadata integrator (...) does not match` | Set `version` and `integrator` as in the calibration ([§9.1](#91-numerical-stability-and-the-choice-of-integrator)). |
| `n_dat is 0 after aggregation` | No usable `T_water` values. Check the column, or lower `prc`. |
| `prc must be a fraction above 0 and at most 1` | Set `prc` to, for example, `0.6` (60% of the days in each week or month). |
| `Warning: ... value(s) of T_air` (or `T_water`) `... are outside` | Usually a missing-value code other than `-999`. Replace it with an empty cell. Otherwise check that the units are °C. |
| `No valid segments found` | Gap-tolerant mode: no stretch without gaps is at least `min_segment_days` long. |
| `Qmedia must be positive` | `Qmedia:` (or the `qmedia` in `calibration_metadata.json`) is zero or negative. It is the average discharge that flow is divided by. |
| `Qmedia ... cannot be computed` | The record has no positive discharge. Set `Qmedia:`. |
| `The calibration in ... was fitted with ...` | The FORWARD run's `Tice_cover` or `min_theta_floor` differs from the calibration's. Set them as in the calibration. |
| `Note: ... does not record the Tice_cover and min_theta_floor` | The calibration or chain was made with version 0.5.0 or earlier. Check by hand that they match, or calibrate again. |
| `NumericalDivergenceError` / `exceed the ... stability limit` / `can grow ... times` | Use `CRN` or `EXP` ([§9.1](#91-numerical-stability-and-the-choice-of-integrator)). If the message says B is negative, narrow `parameter_bounds` instead. |
| `Warning: the relaxation rate B is negative` / `zigzags from one day to the next` | The fitted parameters are physically impossible. This usually follows weekly or monthly scoring with bounds that allow a negative `a2` or `a3`. Set their minimum to 0 and calibrate again ([§6](#parameters-a1a8)). Do not use the results. |
| `Efficiency mismatch in forward run` | An internal check failed. Please report it, with your settings file. |
| `mcmc_walkers ... must be at least 2x` | Increase `mcmc_walkers`. |
| `run_mode DE-MCMC cannot be used with objective_function KGE` | Use `objective_function: "NSE"` or `"RMS"`. The uncertainty ranges are measured around the least-squares fit, which a KGE fit is not ([§11](#11-uncertainty-de-mcmc-and-sensitivity-analysis)). |
| `MCMC did not converge within ... steps` | Try a simpler model version, or increase `mcmc_steps` ([§11](#11-uncertainty-de-mcmc-and-sensitivity-analysis)). |
| `FORWARD mode needs parameters` | Set `paths.calibration_metadata` (or `parameters_forward`) ([§12](#12-scenario-runs-and-prediction-intervals)). |
| `Note: integrator RK4/RK2/EUL is kept to reproduce the original Fortran` | Use `CRN`, unless you need results identical to the Fortran ([§9.1](#91-numerical-stability-and-the-choice-of-integrator)). |
| `Warning: Cannot generate prediction intervals. MCMC chain not found at ...` | The run continues **without** intervals. Correct `forward_options.mcmc_chain_path` and run again. |
| `Warning: the MCMC chain ... did NOT converge` | Do not use the intervals for a decision. Rerun `DE-MCMC` until it converges ([§11](#11-uncertainty-de-mcmc-and-sensitivity-analysis)). |
| `enable_prediction_intervals is True but residual_sigma is 0.0/unavailable` | Point `mcmc_chain_path` at a chain that has its `_meta.json`, or set `residual_sigma`. |
| `draws ... were excluded as numerically divergent` | Use `CRN` or `EXP`, or check the chain and the bounds ([§12](#12-scenario-runs-and-prediction-intervals)). |
| `forward_options.conformal_margins: ... was made with ...` | The margins file comes from a cross-validation with another model version, error model or ρ time scale, or the run overrides σ or ρ. Make the file with the same settings as the calibration, and remove `residual_sigma` and `ar1_rho` ([§12](#12-scenario-runs-and-prediction-intervals)). |
| `paired_difference_from_files: ... differs` | The two scenario runs did not use the same parameter sets ([§12](#12-scenario-runs-and-prediction-intervals)). |
| `The MCMC chain ... was fitted with ...` | The FORWARD run's model version, integrator, `Qmedia`, `Tice_cover` or `min_theta_floor` differs from the chain's calibration. Use `paths.calibration_metadata` from that calibration ([§12](#12-scenario-runs-and-prediction-intervals)). |
| `Warning: the output folder ... already holds ... file(s) from earlier runs` | Files with the same names, such as `summary.md`, are replaced. Give each run its own `output_dir` if you want to keep them ([§8](#8-understanding-the-output-files)). |
| `Note: the calibrated model forgets its restart within about ... days` | Gap-tolerant mode: a shorter warm-up would score more measured days. Set the values it gives and calibrate again ([§10](#10-gap-tolerant-mode)). |
| (no message) Good overall scores, but `bias_by_month_*.png` shows the model too warm or too cool in some months | A score over the whole year can hide an error in one season. Compare model versions ([§4](#4-choosing-a-model-version-and-integrator)). Where discharge drives the summer temperature, use version 7 or 8. If an error remains in the season of your limit, report it. A model that is too warm overstates the chance that a warm-water limit was exceeded; one that is too cool understates it. |

### 9.1 Numerical stability and the choice of integrator

Each day, the model pulls the water temperature back towards a balance with
the air. The speed of that pull, `B`, is a rate per day. For version 8,
`B = (a3 + a8·θ) / θ^a4`, with `θ = Discharge/Qmedia`.

With a one-day step, the explicit methods are only stable while B stays below
a limit: 2.0 for `EUL` and `RK2`, and 2.785 for `RK4`. `CRN` and `EXP` are
stable for any positive B. B depends on discharge. So parameters that are
stable for the calibration flows can be unstable for other flows. **An
unstable run can give plausible-looking but wrong numbers, with no error.** A
negative B is physically impossible (the water would move away from balance),
and pyair2stream warns about it.

To protect you, pyair2stream:

- uses `CRN` by default;
- warns before simulating if B goes above the chosen method's limit on some
  days, and stops if this happens on more than `stability_error_fraction` of
  the days;
- also stops before simulating if a difference in the simulated temperature
  (from the start value, rounding or the inputs) could grow more than
  `stability_max_growth` times (default 100) over a stretch of days. The
  equation is linear in water temperature, so this growth follows exactly
  from B, before anything is simulated. It catches unstable runs that the
  share of days misses, such as a flood of a few days;
- stops if a simulated temperature is not a number, or is above
  `max_plausible_twat`;
- prints a note when you choose `RK4`, `RK2` or `EUL`.

An unstable run does not always blow up: the 0 °C floor (`Tice_cover`) can hold
it at 0 °C for months, or make it flip between 0 °C and 25 °C, and then no
temperature is above `max_plausible_twat`. The checks before simulating catch
these runs. With `CRN`, a difference can grow for a day when B falls sharply
after a flood, but never by more than a factor of about half the largest B,
however long the run: it does not compound. [Example 09](examples/09_integrator_stability/README.md)
shows all of this on the Swiss rivers.

Use `RK4`, `RK2` or `EUL` only to reproduce Fortran results, never for
scenarios. Even when stable, they can be inaccurate with a one-day step: on
the Mentue, `EUL` differed from a precise reference solution by 0.7–0.9 °C on average, and
by up to 4.5 °C on single days ([validation V6](validation/REPORT.md#v6)).
Calibrating with `EXP` instead of `CRN` changed the validation RMSE by less
than 0.03 °C on the Swiss rivers.

**Parameters belong to the method they were calibrated with.** Run them with
the same one. This matters for parameters taken from a paper. The parameters
of Piccolroaz et al. (2016) were calibrated with Crank–Nicolson (`CRN`): with
`RK4`, 8 of the 15 sets are unstable ([V2](validation/REPORT.md#v2)). Those of
Toffolon and Piccolroaz (2015) were calibrated with `RK4`: with `CRN`, their
errors differ from the published ones by up to 0.32 °C
([V13](validation/REPORT.md#v13)). A
`FORWARD` run given `paths.calibration_metadata` refuses a different method or
model version.

[Example 09](examples/09_integrator_stability/README.md) shows all of this on
the three Swiss rivers: the B series of every model version, what each method
does with B, where the limits come from, how unstable runs can look plausible
at the 0 °C floor, and how to check a scenario's B series before you run it.

### 9.2 Zero or negative discharge

Versions 4 and 8 divide by `θ^a4`. That is undefined when the flow is zero.
So a zero discharge stops the run when the data are loaded. The message names
the first bad date. You can:

1. correct the data;
2. use `gap_tolerant: true`, which treats those days as gaps: they are not
   simulated or scored, and the model starts again after them. The run warns,
   with the number of days and the first one, marks them in `Q_gap` and counts
   them in `gaps_summary.txt`. A FORWARD (scenario) run stops instead: its
   results are about those days, so leaving them out would hide the answer
   (for example, a river that dries up would show fewer warm days); or
3. set `min_theta_floor` (for example `1.0e-6`), which keeps θ at least that
   large, so the days are simulated (also in gap-tolerant mode). Use this only
   for days that genuinely had no flow. Expect large simulated responses on
   those days, because θ^a4 becomes very large or very small as the flow
   approaches zero. The data check warns with the number of zero-flow days, and
   a FORWARD run counts them as outside the calibrated flows unless the
   calibration had such days too.

**Version 7** fixes a4 at zero, so it never divides by θ: it simulates a
zero-flow day with θ = 0. Its discharge terms then drop out, and the water
follows the air alone. A note gives the number of such days and the first one,
in every mode. A stream without flow may be dry or reduced to pools, which the
model may not have been calibrated on: a FORWARD run counts these days as
outside the calibrated flows unless the calibration had such days too.

Negative discharge always stops the run for versions 4, 7 and 8: flow cannot be
negative, so it is almost certainly a code for a missing value. Write missing
values as `-999` or leave the cell blank.

## 10. Gap-tolerant mode

With `gap_tolerant: true`, `T_air` and `Discharge` may have gaps. This is how
it works:

- The record is split at each gap into **segments**: stretches with no gaps.
  For versions 4 and 8, a day with zero discharge is also a gap unless
  `min_theta_floor` is set (§9.2). Version 7 simulates it.
- Segments shorter than `min_segment_days` (default 30) are dropped.
- Each segment is simulated on its own. In a calibration or validation it
  starts from the measured water temperature on its first day, or, if there
  is none, from the calibration's average for that day of the year. A FORWARD
  (scenario) run starts it from the water temperature that matches the first
  day's air temperature and flow, so a scenario file needs no water
  temperature, a scenario's start does not come from measurements made under
  other conditions, and paired runs start alike.
- The first `warmup_drop_days` (default 15) of each segment are not scored.
  This gives the model time to forget its approximate starting value. After
  the calibration, the program works out how long the fitted model needs:
  about three relaxation times, 3/B days (B is defined in §9.1). It warns if
  the warm-up is shorter. If it is much longer and that costs many measured
  days, a note gives a shorter warm-up and how many more days it would score.
- Water temperature measurements inside a gap are not used. The model gives no
  water temperatures inside a gap.

When to use it. [Example 05](examples/05_gaps/README.md) tests this on the
Mentue:

- **Long gaps (weeks to a year): use gap-tolerant mode.** It changed the
  calibrated model least, for every gap from a month to a year. Even a whole
  missing year changed the predictions for other years by at most 0.07 °C.
  Filling a gap of a quarter to a year with a straight line changed them by
  0.10 to 1.14 °C on average. Filling it with the seasonal average changed them
  by 0.06 to 0.12 °C.
- **Many short gaps: shorten the warm-up.** With the default 15 days,
  scattered gaps throw away much more data than their share. With 5% of days
  missing at random, only about a third of the measured days were scored. The
  Mentue forgets its restart within 4 days. With a 4-day warm-up, three
  quarters were scored, and the predictions changed by 0.03 °C. So run once
  with the defaults, and if the run prints a note, use its values. On 26 rivers,
  the suggested warm-up was 2–11 days.
- **Do not set the warm-up to 0.** The first days after each restart start
  from the measured water temperature, so the fit looks better than it is.
- **Gaps on one day in five or more:** even a short warm-up scores only about
  a quarter of the record. Fill single missing days instead, from a nearby
  station or by interpolating over a day or two.

Be aware:

- **Check how much data was used** in `gaps_summary.txt` and in the console
  warnings.
- **Scores are not directly comparable with scores on a complete record.** Gaps
  often remove unusual periods, such as floods or freezes. That can make the
  fit look better than it would be on the full record.
- **Set `Qmedia` yourself** if periods of high flow are missing. Otherwise the
  computed mean flow is too low.

## 11. Uncertainty (DE-MCMC) and sensitivity analysis

### Which tool for which question

pyair2stream has several uncertainty tools. They answer different questions,
and a defensible result usually needs more than one.

| Your question | Tool | Where |
|---|---|---|
| How precisely do my data fix each parameter? | `DE-MCMC` parameter ranges; jackknife intervals from cross-validation as a second opinion | §11, §13 |
| What range of daily temperatures should I expect in the calibration years? | `DE-MCMC` prediction band (`MCMC_envelopes_*.csv`) | §11 |
| ...in other years, a scenario or a climate projection? | `FORWARD` run with prediction intervals drawn from the `DE-MCMC` chain | §12 |
| What range for a 7-day mean, a yearly peak or a number of warm days? How likely is it that a limit was exceeded? | the same `FORWARD` run with `save_ensemble: true`, then `pyair2stream.scenario` | §12 |
| What difference would a change in flow or climate make? | two paired `FORWARD` runs | §12 |
| How well does the model predict years it was not fitted to? Do its ranges hold there? | cross-validation: held-out scores, `cv_interval_coverage.csv` | §13 |
| Is the model biased on yearly peaks or counts, and by how much? | cross-validation's check of yearly statistics, then `scenario.correct_statistic` on the `FORWARD` results | §12, §13 |
| My site's bands held less often than stated. Can they be widened? | cross-validation's `cv_conformal_margins.csv`, then `forward_options.conformal_margins` and `scenario.conformal_range` | §12, §13 |

What none of them covers: errors in the input data, a river that changes
(a new dam, a changed channel), and conditions far outside the calibration
years. The ranges are only as good as the checks on years the model was not
fitted to.

[docs/METHODS.md §1](docs/METHODS.md#1-what-the-model-is) has the full list,
with how the tools are related, and
[docs/UNCERTAINTY.md §1](docs/UNCERTAINTY.md#1-start-here-which-tool-answers-your-question)
says what to check before you report each one.

### Parameter and prediction uncertainty

A single best fit has no error bars. `run_mode: "DE-MCMC"` adds them. It first
calibrates with DE. Then it collects many parameter sets that fit the data
almost as well, in proportion to how well they fit. This is Markov chain Monte
Carlo (MCMC), done with the `emcee` package. From these, it gives a
**prediction interval**: a band that should contain the stated share of the
measured daily temperatures, for example 90%.

**New to uncertainty?** [docs/UNCERTAINTY.md](docs/UNCERTAINTY.md) explains
every range, probability and check in plain language, with figures. The method
is in [docs/METHODS.md §12](docs/METHODS.md#12-parameter-and-prediction-uncertainty-de-mcmc).

```yaml
run_mode: "DE-MCMC"
optimization:
  mcmc_walkers: 32
  mcmc_steps: 20000             # the most steps; it stops once converged
uncertainty_options:
  noise_model: "ar1"            # the default; or "iid" (see below)
  likelihood: "least_squares"   # the default; or "exact" (see below)
  rho_timescale: "weekly"       # the default; or "daily" (see below)
  prediction_interval: 90       # the width of the band, in %; any level, e.g. 95
  parameter_interval: 90        # the width of the parameter ranges, in %
  save_ensemble: false          # true: also save every simulated series (.npz)
  strict_convergence: true      # the default: stop with an error if not converged
  burnin_fraction: null         # override the automatic burn-in (0 to 1)
  on_divergent_draw: "drop"     # or "raise"
  max_divergent_fraction: 0.10
  # ar1_rho: 0.8                # set the error persistence yourself (FORWARD runs); normally from the chain
```

[Example 02](examples/02_uncertainty/README.md) walks through a run. Check
these before you use the results:

- **Convergence.** The sampler runs in blocks of 1,000 steps until its results
  are stable. It then prints `MCMC converged after ... steps`. (Technically:
  the run is at least 50 times its longest autocorrelation time, and split-R̂
  is below 1.01.) If it has not converged by `mcmc_steps`, the run stops with
  an error and gives no interval. This usually means the data cannot pin down
  all the parameters. Try a simpler model version, or more steps. With
  `strict_convergence: false` the run continues, but marks every result as not
  converged. Do not use such results for decisions.
- **Coverage.** The console and `MCMC_chain_*_meta.json` report
  `interval_coverage`: the share of measured days of the calibration years
  inside the band. It should be close to the level you asked for. If it is much
  lower, the band is too narrow. Because these are the years the model was
  fitted to, a good value here does not show that the band holds in other
  years: check that on validation years or by cross-validation.
- **The level.** `prediction_interval` can be any level, for example 95. On the
  Swiss rivers, over many held-out years, daily bands from 50% to 95% held,
  but 99% bands held on only 98.0–98.2% of days
  ([V11](validation/REPORT.md#v11)). On the later validation years of each
  river, 95% bands held on 91–95% of days and 99% bands on 95–99.5%: too narrow
  on some rivers ([V5](validation/REPORT.md#v5), one of the checks that fail).
  Before you report a 95% or 99% band, check it at your site: cross-validation
  (§13) writes `cv_interval_coverage.csv` for each level.
  [docs/UNCERTAINTY.md §13](docs/UNCERTAINTY.md#13-choosing-the-level-90-95-or-99)
  helps you choose.

**The three error settings.** Keep the defaults. In short:

- **`noise_model: "ar1"`** treats the model's errors as lasting from day to
  day, as real errors do. For single days, `"iid"` (independent errors) gives
  about the same band. For anything over several days, such as a 7-day mean,
  `"iid"` gives bands that are far too narrow. On the Swiss rivers, its 90%
  bands for 7-day means held only 39–59% of the time
  ([V5](validation/REPORT.md#v5)).
- **`rho_timescale: "weekly"`** sets how long the errors last (ρ). Real errors
  have a fast part, which fades in days, and a slow part, which lasts weeks.
  `"weekly"` includes the slow part; `"daily"` does not. Daily bands are about
  the same either way. Bands for weekly means, yearly peaks and probabilities
  of exceeding a limit are wider with `"weekly"`, and held better on real
  rivers. Use `"daily"` only to reproduce results from version 0.4.1 or
  earlier. Why: [docs/UNCERTAINTY.md §5](docs/UNCERTAINTY.md#5-the-models-errors-their-size-and-how-long-they-last).
- **`likelihood: "least_squares"`** keeps the band centred on the best fit.
  The alternative, `"exact"`, moved the band's centre by up to 0.11 °C on the
  Swiss rivers, and made predictions slightly worse
  ([V5](validation/REPORT.md#v5)). Both likelihoods use the actual spacing of the
  measured days, so gaps between measurements are allowed for.

**About the parameters.** For versions with many parameters, especially 8,
several combinations fit almost equally well. So individual values are
uncertain, and parameters that trade off move together. In a test with known
parameters and the default settings, the 90% parameter ranges contained the
true values about 90% of the time or more ([V4](validation/REPORT.md#v4)). Rely on the predictions
rather than on single parameter values. Do not combine the ends of several
ranges: such combinations do not fit the data.

**Outputs:**

- `MCMC_chain_*.csv`: the parameter sets collected;
- `MCMC_chain_*_meta.json`: the settings, the diagnostics, the error size (σ)
  and persistence (ρ), and the coverage;
- `MCMC_envelopes_*.csv`: the band for each day of the calibration period
  (`Twat_mod_lower`, `Twat_mod_p50`, `Twat_mod_upper`);
- `MCMC_ensemble_*.npz`: with `save_ensemble: true`, every simulated series of
  the calibration period;
- `parameter_significance_*.csv`: each parameter's mean, standard deviation
  and range at `parameter_interval`, and whether zero lies outside its central 95% credible
  interval (the Bayesian counterpart of a 5%-level test);
- `parameter_correlation_*.png`: how the parameters move together.

The band in `MCMC_envelopes_*.csv` covers the calibration years. For other
years, run `FORWARD` with intervals (§12).

### Sensitivity analysis

`sensitivity_analysis: true` changes each parameter, one at a time, up and
down by each percentage in `sensitivity_perturbations`. It reports the mean
change in simulated water temperature (`sensitivity_*.csv` and `.png`). The
result is in °C per 100% change of the parameter's value (`"value"` mode), or
per its full bound range (`"range"` mode, which is easier to compare across
parameters). It describes the model's behaviour near the fitted values only.

## 12. Scenario runs and prediction intervals

`run_mode: "FORWARD"` runs known parameters on any input file. Use it for
naturalised flows, an abstraction scenario, climate projections, or simply
years without water temperature measurements.

```yaml
run_mode: "FORWARD"
version: 8
integrator: "CRN"
paths:
  input_data: "data/scenario.csv"
  output_dir: "output/scenario"
  # From the calibration: its parameters, Qmedia (§6), version and integrator.
  calibration_metadata: "output/calibration_metadata.json"
# parameters_forward: [8 values]  # only to run parameters other than the calibrated ones
uncertainty_options:
  # noise_model: "ar1"        # default: the calibration's, from the chain; set it only to use another
forward_options:
  enable_prediction_intervals: true
  mcmc_chain_path: "output/MCMC_chain_Station_A_series_1d.csv"   # from a DE-MCMC run
  n_samples: 1000
  random_seed: 42             # default: the top-level random_seed
  residual_sigma: null        # default: taken from the chain's _meta.json
  # conformal_margins: "output/check/cv_conformal_margins.csv"   # optional: widen the band (below)
```

With prediction intervals, the run:

1. draws parameter sets from the chain;
2. runs the model with each;
3. adds random error with the calibration's typical size and persistence (σ
   and ρ, from the chain's `_meta.json`).

Each simulated series is kept at or above `Tice_cover`, as the simulation
itself is, so the band does not go below the ice floor.

It stops if the chain was fitted with another model version, integrator,
`Qmedia`, `Tice_cover` or `min_theta_floor`. If the input file has water
temperature measurements, the run reports the fit and the share of measured
days inside the band. Method:
[docs/METHODS.md §13](docs/METHODS.md#13-forward-runs-and-scenario-comparisons).

**Outputs** (besides the usual files, named `forward_projection_*`):

- `Forward_Prediction_Envelopes_*.csv`: the band for each day
  (`Twat_mod_lower`, `Twat_mod_p50`, `Twat_mod_upper`; with
  `conformal_margins`, also the widened band, `Twat_mod_lower_conformal` and
  `Twat_mod_upper_conformal`);
- `Forward_Prediction_Ensemble_*_meta.json`: the chain, the parameter sets
  drawn, σ, ρ, the error model and the coverage;
- `Forward_Prediction_Ensemble_*.npz`: with `save_ensemble: true`, every
  simulated series;
- `forward_projection.png`: the simulation with its band.

**Short files.** A scenario file may be 30 to 364 days long. Its first
`warmup_drop_days` are marked `warm_up = 1`: the model is still settling, so
leave them out of your statistics, or start the file that many days before the
period you care about (§5).

**Weekly means, yearly peaks and counts of days** must be computed in each
simulated series, not from the daily band. The upper edge of the daily band is
not the upper edge of a weekly mean. Set
`uncertainty_options.save_ensemble: true` to keep every series, then use the
`pyair2stream.scenario` module:

- `load_ensemble` reads the saved series;
- `year_statistics` gives each year's highest daily mean, highest 7-day mean
  and number of days above a threshold, in every series. A year the dates
  cover only in part (at the start or end of the file) is left out, with a
  warning: its values would describe only those days;
- `aggregate` gives means, sums or maxima over fixed periods. A period the
  dates cover only in part, or with days not simulated, gets no value (NaN),
  with a warning (`min_days=` accepts partial periods; `return_periods=True`
  also returns the period dates);
- `exceedance` counts days above a threshold.

[Example 03](examples/03_compliance/README.md) computes the probability that a
7-day mean limit was exceeded.

**Check and correct yearly statistics.** The model can be biased on the hottest
days. On the Mentue, its yearly peaks came out 0.6–0.8 °C too high in years it
was not calibrated on. On the Swiss rivers, uncorrected 90% ranges for yearly
statistics held in only 73–92% of years ([V11](validation/REPORT.md#v11)). So,
for a yearly statistic:

1. Run a cross-validation of the calibration years (§13), with your limit's
   threshold and season (`cross_validation.threshold`, `season_months`).
2. Correct the simulated statistic with the errors that cross-validation found
   (`cv_yearly_statistics.csv`):

```python
import pandas as pd
from pyair2stream import scenario

ens, dates = scenario.load_ensemble("output/prediction/Forward_Prediction_Ensemble_<...>.npz")
peak = scenario.year_statistics(ens, dates, threshold=18)[2010]["highest 7-day mean"]  # one value per series

check = pd.read_csv("output/check/cv_yearly_statistics.csv")
dev = check[check.statistic == "highest 7-day mean"].deviation   # measured minus predicted, per held-out year
p_exceeded = (scenario.correct_statistic(peak, dev) > 20).mean() # share of series above a 20 °C limit
```

**What the correction does.** The cross-validation predicts each calibration
year with that year hidden, and records the *deviation*: the measured statistic
minus the median of its simulations. `correct_statistic` adds the mean of those
deviations to every simulated value of the statistic (on the Mentue, −0.65 °C
for the highest 7-day mean: the model was 0.65 °C too warm), plus a random
amount for the uncertainty of that mean, larger with fewer years. *Uncorrected*
means the values straight from the simulations; *corrected* means after this
shift. The correction assumes the model's average error in the statistic is the
same in the years predicted as in the years held out
([docs/UNCERTAINTY.md §9](docs/UNCERTAINTY.md#9-correcting-yearly-statistics-for-the-models-bias)).

With the correction, the 90% ranges held in 85–94% of years (V11). Report the
corrected probability together with the check's summary
(`cv_yearly_statistics_summary.csv`). `correct_statistic` needs at least 3
held-out years; with fewer than about 5, the check says little and the
correction is wide. For a number of days above a threshold, add `lower=0`, so
that no corrected count is below zero. The correction is random (`seed=` makes it repeatable). Use
the same threshold and season in the cross-validation and in
`year_statistics`.

**Widen the band where it held too rarely (optional).** If the
cross-validation shows that your site's bands held less often than stated
(`cv_interval_coverage.csv`, §13), they can be widened by how far the hidden
years' measurements fell outside them. On 23 rivers in British Columbia, 90%
bands held on only about 87% of days and 85% of 30-day means in later years
([V18](validation/REPORT.md#v18)); with this margin they held on 90.7% of days and 92.1% of 30-day means
([V19](validation/REPORT.md#v19)). On the Swiss rivers, where the bands already
held, the margins were small (median 0.07 °C) and changed little. The method is split conformal prediction
([docs/METHODS.md §13](docs/METHODS.md#13-forward-runs-and-scenario-comparisons)).

1. Run a cross-validation of the calibration years (§13) with the same
   `version`, `uncertainty_options` and `prediction_interval` as your
   calibration. It writes `cv_conformal_margins.csv`.
2. In the FORWARD run, set `forward_options.conformal_margins` to that file.
   The envelope file then also has the widened daily band. The run stops if
   the file was made with another model version, error model or ρ time
   scale, or if the run sets `residual_sigma` or `ar1_rho`.
3. For 7-day or 30-day means, widen their range with the margin made for them:

```python
from pyair2stream import scenario

ens, dates = scenario.load_ensemble("output/prediction/Forward_Prediction_Ensemble_<...>.npz")
weekly = scenario.aggregate(ens, dates, how="mean", freq="7D")          # one row per series
margin = scenario.conformal_margin("output/check/cv_conformal_margins.csv", 90, window_days=7)
lower, upper = scenario.conformal_range(weekly, 90, margin, floor=0.0)  # floor: your Tice_cover
```

The margin is the same in every season, so check the widened band in the
season of your limit too. It needs years: from fewer than about 5 hidden years
the margin is uncertain (the file needs at least 3). The column `inside_after`
shows how often the widened band held in each hidden year when the margin came
from the other years only; quote it with your result.
[Example 02](examples/02_uncertainty/README.md) (steps 3 and 4) shows the effect
on a prediction. It is not for yearly
statistics (use `correct_statistic`, above) or for the difference between two
scenarios (below).

**Comparing two scenarios.** To get an uncertainty band for the *difference*
(for example abstraction minus natural flow), both runs must use the same
parameter sets:

1. Run scenario A with `save_ensemble: true`.
2. Run scenario B with the same `mcmc_chain_path`, `save_ensemble: true` and
   `forward_options.reuse_sample_indices_from:
   "output/scenario_a/Forward_Prediction_Ensemble_<...>_meta.json"`.
3. Compute the difference:

```python
from pyair2stream import scenario
diff = scenario.paired_difference_from_files(
    "output/scenario_b/Forward_Prediction_Ensemble_<...>.npz",
    "output/scenario_a/Forward_Prediction_Ensemble_<...>.npz",
)   # B minus A: one row per parameter set, one column per day
```

This first checks that the two runs used the same chain, the same parameter
sets, the same error settings (σ, ρ and error model) and the same dates. Each pair
also gets the same random error in both runs, so the error cancels. What is
left is the uncertainty of the effect itself, from the parameters. This
assumes the model's error on a given day would be the same in both scenarios.
On days near freezing, where a member is held at `Tice_cover` in one run only,
the error does not cancel fully.
[Example 04](examples/04_scenario/README.md) works through a flow abstraction.

**Plots.** The `pyair2stream.plots` module draws the usual figures from these
arrays:

- `prediction_range` draws the median of the simulations and their range, day
  by day. With `window=7` it draws 7-day means, computed in each simulation
  first. It can add the measurements and a limit. `outside=True` marks the
  measurements outside the range with crosses. `margin=` (a conformal margin)
  adds the widened range as dashed lines; measurements inside only that range
  are then marked with open squares.
- `change` draws the difference between two scenarios: day by day
  (`by="day"`), or each month or year's mean change (`by="month"`,
  `by="year"`). Give it a dict to compare several scenarios.
- `yearly_statistic` draws a yearly statistic year by year: the median and the
  range, the limit, and the chance of exceeding it above each year. It takes
  the output of `year_statistics` directly. Give it a dict to compare
  scenarios, or corrected and uncorrected values.

```python
from pyair2stream import plots, scenario

ens, dates = scenario.load_ensemble("output/prediction/Forward_Prediction_Ensemble_<...>.npz")
ax = plots.prediction_range(ens, dates, window=7, limit=20)        # 7-day means and a 20 °C limit
ax.figure.savefig("prediction.png", dpi=150, bbox_inches="tight")

stats = scenario.year_statistics(ens, dates, threshold=18)
ax = plots.yearly_statistic(stats, statistic="highest 7-day mean", limit=20)

ax = plots.change({"abstraction": diff}, dates, by="month")       # diff from paired_difference_from_files
```

Each function returns the matplotlib Axes it drew on. To combine figures, pass
your own (`ax=`). Each range is 90% wide by default (`level=`). Several
scenarios, windows or runs differ in marker shape, line style or hatching as
well as in colour, so the figures can be read without colour. Examples
[02](examples/02_uncertainty/README.md), [03](examples/03_compliance/README.md),
[04](examples/04_scenario/README.md) and [08](examples/08_climate/README.md)
make their figures this way. The cross-validation figures (`coverage`,
`cv_by_fold`, `cv_parameters`) are in §13.

## 13. Cross-validation

Cross-validation calibrates the model again and again. Each time it hides one
year, and then scores the model on that hidden year. It shows:

- how well the model predicts years it has not seen;
- whether the parameters stay the same from year to year;
- whether its uncertainty ranges hold.

Only the hidden year's water temperatures are hidden. The year is predicted
from its own air temperature and discharge, like any prediction. This is the
standard design. Hiding the inputs too changed no year's RMSE by more than
0.01 °C ([V12](validation/REPORT.md#v12);
[docs/METHODS.md §11](docs/METHODS.md#11-cross-validation) explains why).
In gap-tolerant mode the hidden year's air temperature and discharge are also
hidden during the calibration, so the year becomes a gap.

Each year is predicted from a calibration that includes later years as well
as earlier ones. For predictions of future years, also calibrate on the
earlier years and validate on the later ones (`paths.validation_data`). That
test is slightly harder.

```yaml
run_mode: "DE"              # DE, PSO or LATHYP
cross_validation:
  enabled: true
  unit: "year"              # or "n_years" with n_years_per_fold
  n_years_per_fold: 1
  water_year_start_month: 1 # e.g. 10 for October-September years
  skip_first_year: false    # true: never hide the first year
  min_train_years: 0        # never hide this many further first years
  min_valid_obs: 10         # skip years with fewer measurements
  optimizer_overrides:      # optional cheaper settings for each fold
    n_run: 50
```

With these defaults, every whole year is hidden in turn, the first one
included: the model does not need earlier data to start from (it has its
warm-up year, §3 of docs/METHODS.md). Each fold is calibrated on all the
years it does not hide, so excluding early years with `skip_first_year` or
`min_train_years` only removes test years. A year the file covers only in
part (for example a last year ending in March) is used for calibration only,
with a warning: a few months are not a test of a year. `paths.validation_data`
is not used: each hidden year is the test.

For versions 4, 7 and 8, also set `Qmedia:` (the mean discharge of the file).
Then every fold scales discharge the same way. Otherwise the parameters also
move with each fold's own mean discharge.

A cross-validation run writes these files instead of the usual outputs:

- **`cv_results.csv`**: one row per hidden year, with its dates, the number of
  measurements, NSE, KGE and RMSE on daily values, and the fitted parameters
  (`p1` to `p8`). Then rows for the `mean`, the `std` (spread), the scores over
  all hidden days together (`pooled`), and the parameters' standard errors and
  confidence intervals (`jackknife_se`, `jackknife_90_lower`,
  `jackknife_90_upper`; see below). Large differences in the parameters between years mean the data
  do not pin them down well.
- **`cv_error_by_fold.png`**: the RMSE on each hidden year, with the RMSE of
  all hidden days together as a dashed line. A year far worse than the others
  is one the model does not represent well.
- **`cv_parameters_by_fold.png`**: each parameter fitted without each hidden
  year, and its jackknife interval, as a difference from the mean of the folds
  in % of its value. Dots far apart, or a wide band, mean the data fix that
  parameter poorly. A parameter whose interval includes zero is listed above
  the plot instead (a percentage of a value that may be zero means nothing).
- **`cv_bias_by_month.csv`** and **`.png`**: the mean error by month and season
  over the hidden years. A seasonal bias shows up here, in years the model did
  not see.
- **`cv_yearly_statistics.csv`**: for each hidden year and each statistic
  (highest daily mean, highest 7-day mean, number of days above `threshold`):
  the measured value, and the median and range of 1,000 simulations, and where
  the measured value fell among them (`pit`, `inside`). The `deviation`
  column (measured minus the predicted median) is what
  `scenario.correct_statistic` uses (§12).
- **`cv_yearly_statistics_summary.csv`**: for each statistic, how often the
  50%, 80%, 90% and 95% ranges, and the range at your `prediction_interval`,
  held (with the range expected by chance), and the mean
  deviation with a 95% interval. If that interval does not include zero, the
  model is biased in that statistic.
- **`cv_interval_coverage.csv`**: for the 50%, 80%, 90% and 95% bands and your
  `prediction_interval`, the share of hidden days and 7-day means that fell
  inside. Check the level you intend to report.
- **`cv_conformal_margins.csv`**: for days, 7-day and 30-day means
  (`window_days` 1, 7, 30) and each level, the margin in °C that widens the band
  to the hidden years' coverage (`margin`), the share inside without it
  (`inside_before`) and with a margin from the other hidden years only
  (`inside_after`), and the settings it was made with. Used by
  `forward_options.conformal_margins` (§12).
- **`cv_interval_coverage.png`**: `cv_conformal_margins.csv` drawn. For each
  level, the share of hidden values inside the band, without (open markers)
  and with (filled markers) the margins, for days, 7-day and 30-day means. On
  the diagonal a band holds as stated; below it, too rarely.

The same figures can be drawn, or combined, from Python with
`pyair2stream.plots`: `cv_by_fold("cv_results.csv")` (or a dict of several
runs' files, to compare model versions year by year),
`cv_parameters("cv_results.csv")` (with `combinations=` for ratios of
parameters, which need `n_blocks`, the number of years in the whole record),
and `coverage("cv_conformal_margins.csv")`. Example
[06](examples/06_cross_validation/README.md) uses the first two, example
[02](examples/02_uncertainty/README.md) the third.

Settings for the yearly statistics:

```yaml
cross_validation:
  threshold: 18             # °C, for "days above threshold" (default: the 90th percentile of the measurements)
  season_months: [6, 7, 8, 9]   # a year counts if 80% of these months was measured (default: the 4 warmest)
```

The check uses the error settings of `uncertainty_options` (`noise_model`,
`rho_timescale`), as a FORWARD run does, with σ and ρ from each fold's own
calibration years. It reports ranges at `prediction_interval`. Each fold has
one parameter set, so parameter uncertainty is left out: the ranges in
`cv_interval_coverage.csv` and the yearly check are slightly narrower than a
FORWARD run's, and their coverage errs low rather than high. With fewer than
about 5 hidden years, the check says little.

**Parameter confidence intervals.** The `jackknife_90_lower` and
`jackknife_90_upper` rows give approximate 90% intervals for each parameter.
(The level is `uncertainty_options.parameter_interval`, and the row names
follow it.) They come from how much the parameters move between folds (the
jackknife, [docs/METHODS.md §11](docs/METHODS.md#11-cross-validation)). In a
test with known parameters, they contained the true values 83–95% of the time
([V4](validation/REPORT.md#v4)). Keep in mind:

- Do not use the `std` row as an uncertainty. The folds share most of their
  data, so it is far too small. It contained the true values only 39–60% of
  the time.
- Each interval is for one parameter on its own. Parameters that trade off
  move together, so combining the ends of several intervals gives parameter
  sets that do not fit ([example 06](examples/06_cross_validation/README.md)
  shows this).
- The intervals also depend a little on the optimiser's random start. Where
  parameters trade off, one fold can end on a distant set with almost the same
  fit. Another `random_seed` alone changed the intervals' typical width by a
  factor of 0.65 to 1.41 ([V12](validation/REPORT.md#v12)). For poorly
  determined parameters, repeat the run with a second seed.
- `a7` is a time of year, so 0 and 1 are the same day. Its interval can run
  past them: 0.95 to 1.04 is mid-December to mid-January.

Cross-validation runs only with `run_mode` `DE`, `PSO` or `LATHYP`. In other
run modes it is ignored, with a warning.

## 14. Checklist for results that support a decision

Before you use the results for a compliance assessment, a permit or any other
decision, check:

1. **Validation.** The model scores well on years it was not calibrated on
   (a validation file, or cross-validation).
2. **Plausible parameters.** No parameter sits exactly on a bound (the dotty
   plots and `1_*.out`).
3. **Residuals.** There is no strong pattern over time or with temperature
   (`residual_diagnostics_*.png`). There is no clear bias in the months your
   limit applies to (`bias_by_month_validation_*.png`, or `cv_bias_by_month.png`
   from cross-validation). A 95% interval that excludes zero means the model is
   too warm or too cool in that month.
4. **Uncertainty.** If you report a band, its coverage is close to the level
   you asked for: on validation years, and in the season your limit applies
   to. Bands for new years are usually slightly narrow: 90% bands held on
   85–90% of days on the Swiss rivers ([V5](validation/REPORT.md#v5)). On the
   hottest days, version 5's 90% bands held on only 83–84% of days; version
   8's held on 91% ([V14](validation/REPORT.md#v14)).
   - For 7-day means, runs of warm days and other quantities over several days,
     keep `noise_model: "ar1"` and `rho_timescale: "weekly"` (the defaults).
     Compute them from the saved simulations (§12).
   - For a yearly statistic (a peak, a count of days), check it by
     cross-validation and correct it (§12, §13).
   - If the bands held too rarely in the cross-validation, widen them with
     the conformal margins (§12), and report their check (`inside_after`).
   - Report probabilities with their ranges and the check, not as a yes or no.
5. **Scope.** The model gives **daily means**. A limit on daily maxima, or on
   values within a day, needs a separate, justified step. Scenario inputs
   outside the calibrated range of air temperature or flow are extrapolation.
6. **Reproducibility.** Keep the settings file (with `random_seed`), the input
   files, the pyair2stream commit (`git rev-parse HEAD`), the output of
   `pip freeze`, and the output folder.
7. **The software.** [validation/REPORT.md](validation/REPORT.md) records the
   checks that pyair2stream reproduces the original model and the published
   results, and how well its ranges hold. Cite it with the commit.

[docs/METHODS.md §16](docs/METHODS.md#16-limitations-and-good-practice) lists
every assumption and limitation.
[docs/UNCERTAINTY.md §15](docs/UNCERTAINTY.md#15-is-it-defensible) explains
how to present a result so that you can defend it.
