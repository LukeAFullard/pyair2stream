# pyair2stream

[![License: CC BY-SA 3.0](https://img.shields.io/badge/License-CC_BY--SA_3.0-lightgrey.svg)](https://github.com/LukeAFullard/pyair2stream/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://github.com/LukeAFullard/pyair2stream/blob/main/pyproject.toml)

`pyair2stream` predicts the **daily mean water temperature of a river**. It
needs daily air temperature and, for some model versions, daily river flow
(discharge). It is a Python version of **air2stream** (Toffolon and
Piccolroaz, 2015), a widely used model. The model is one small equation, based
on the physics of a river's heat budget. You fit it to measurements from your
own site.

You can use it to:

- fill gaps in a water temperature record;
- see how a river's temperature would change with a different flow, for
  example with and without a water abstraction;
- project water temperature under a future climate;
- estimate how likely it is that a temperature limit was exceeded, with an
  uncertainty range.

> pyair2stream is a community port. The authors of the original model did not
> write it and do not maintain it. It gives the same results as the original
> Fortran program ([Is it correct?](#is-it-correct)) and adds new features.

## Install

You need Python 3.9 or newer. It is tested on Python 3.9, 3.12 and 3.14.

```bash
pip install pyair2stream
pyair2stream --help        # check that it installed
```

For the examples and their data, or the latest development version, get the
repository and install from it:

```bash
git clone https://github.com/LukeAFullard/pyair2stream.git
cd pyair2stream
pip install .
```

## Try it

The example's settings and data are in the repository, not in the installed
package. Clone it (see above) and run this from its top folder:

```bash
pyair2stream --config examples/01_quickstart/config.yaml
```

or, in Python, `pyair2stream.run("examples/01_quickstart/config.yaml")`. It
takes under a minute. It fits the model to 2002–2009 data from the Mentue, a
small Swiss river. Then it tests the model on 2010–2012, years the fit did not
use. The results and plots go to `examples/01_quickstart/output/`. The
[example's README](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/01_quickstart/README.md) explains them.

## Use your own data

There are four steps: prepare the data, write a settings file, run, and read
the results.

### 1. Prepare your data

Make a CSV file with one row per day:

```csv
Date,T_air,T_water,Discharge
2020-01-01,5.2,4.1,12.5
2020-01-02,4.8,,11.8
2020-01-03,6.1,4.0,10.2
```

| Column | Needed? | What it holds |
|---|---|---|
| `Date` | always | the date, for example `2020-01-31` |
| `T_air` | always | daily mean air temperature (°C) |
| `T_water` | always | daily mean measured water temperature (°C); gaps are fine |
| `Discharge` | for versions 4, 7 and 8 | daily mean flow, in any unit; above zero for versions 4 and 8 (zero is accepted by version 7) |

The rules:

- Give a row for **every** day. Leave a missing value blank, or write `-999`.
- `T_air` and `Discharge` must have no gaps, unless you use gap-tolerant mode.
  [Example 05](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/05_gaps/README.md) shows when to fill gaps and when to
  use that mode.
- The file can start on any day. A calibration file must cover at least a
  year (several years are better); validation and scenario files need at least
  30 days, though a year or more is recommended.
- A run checks your files before it calibrates anything. If something is
  wrong, it stops and names the file, the column and the line. To check a file
  yourself first, use `pyair2stream.analyze_timeseries`
  ([User Guide §5](https://github.com/LukeAFullard/pyair2stream/blob/main/USER_GUIDE.md#5-preparing-your-own-data)).

Make two files. The model is fitted to the first, the **calibration** file. The
second, the **validation** file, holds a few other years. The model never sees
their water temperatures, so they show how well it predicts.

### 2. Write a settings file

The settings go in a YAML file, for example `config.yaml`:

```yaml
project_name: "my_river"
station_name: "Station_A"
version: 8                 # model version: 3, 4, 5, 7 or 8 (see below)
run_mode: "DE"             # fit the model (Differential Evolution)
random_seed: 42            # gives the same result every time

paths:
  input_data: "data/calibration.csv"
  validation_data: "data/validation.csv"
  output_dir: "output"

parameter_bounds:          # search ranges for the 8 parameters a1..a8
  min: [-5, -5, -5, -1, 0,  0,  0, -1]
  max: [15, 1.5, 5,  1, 20, 10, 1,  5]
```

The bounds above are the original authors' ranges and a good start. Any
setting you leave out has a safe default. The
[User Guide](https://github.com/LukeAFullard/pyair2stream/blob/main/USER_GUIDE.md#6-configuration-reference) lists every setting.

### 3. Run it

```bash
pyair2stream --config config.yaml
```

The paths in the settings file are relative to the folder you run this from.
From Python, `pyair2stream.run("config.yaml")` does the same and returns the
scores, parameters and warnings ([User Guide §7.2](https://github.com/LukeAFullard/pyair2stream/blob/main/USER_GUIDE.md#72-from-python)).
For several steps from one settings file (calibrate, check, predict, compare
scenarios), `pyair2stream.Model` runs each step and passes its files on
([User Guide §7.3](https://github.com/LukeAFullard/pyair2stream/blob/main/USER_GUIDE.md#73-several-steps-pyair2streammodel)).

### 4. Read the results

Start with `summary.md` in the output folder (or `summary.html`, the same page
for a web browser): the settings, the data used, the scores, the parameters,
every warning and the figures. Then these files:

| File | What it tells you |
|---|---|
| `goodness_of_fit_validation_*.csv` | how well the model predicts the validation years. **This is the score that matters.** |
| `validation_*.png` | measured and simulated temperature over time. Look for long stretches where the model is too warm or too cool. |
| `bias_by_month_validation_*.png` | the average error in each month. Is the model off in one season? |
| `1_*.out` | the fitted parameters (line 1), then the calibration and validation scores |
| `calibration_metadata.json` | what later runs need: the parameters, the mean discharge and the settings |
| `filled_water_temperature_*.csv` | your water temperature record with its gaps filled by the model, and which days are filled |

How to judge the scores:

- **NSE**: 1 is perfect, and 0 is no better than always guessing the average.
  Above 0.9 is common for this model.
- **RMSE**: the typical daily error, in °C. In example 01 it is 0.63 °C in
  the calibration years and 0.78 °C in the validation years.
- The validation score is usually a little worse than the calibration score.
  If it is much worse, the model does not predict well.

[User Guide §8](https://github.com/LukeAFullard/pyair2stream/blob/main/USER_GUIDE.md#8-understanding-the-output-files) explains every
output file.

## Which model version?

| Version | Parameters | Uses discharge | Seasonal term |
|:-:|:-:|:-:|:-:|
| 3 | 3 | no | no |
| 4 | 4 | yes | no |
| 5 | 5 | no | yes |
| 7 | 7 | yes | yes |
| 8 | 8 | yes | yes |

Start with version 8 if you have good discharge data, or version 5 if not.
Then try simpler versions. Choose the simplest one that predicts the
validation years well. If the river's summer temperature depends strongly on
its flow, use version 7 or 8. [docs/METHODS.md](https://github.com/LukeAFullard/pyair2stream/blob/main/docs/METHODS.md#5-the-equation-and-model-versions)
gives the equation.

## Going further

Nine worked examples use real data from Swiss rivers. Each has a README that
explains the steps and the results ([examples/README.md](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/README.md)).

| Example | Question |
|---|---|
| [01 Quickstart](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/01_quickstart/README.md) | Does the model reproduce this river, also in years it was not fitted to? |
| [02 Uncertainty](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/02_uncertainty/README.md) | What range of temperatures should we expect, and does that range hold? How is a range that holds too rarely widened? |
| [03 Compliance](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/03_compliance/README.md) | How likely is it that a temperature limit was exceeded? |
| [04 Scenario](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/04_scenario/README.md) | What difference would taking 30% of the flow make? |
| [05 Gaps](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/05_gaps/README.md) | What should I do about missing data? |
| [06 Cross-validation](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/06_cross_validation/README.md) | Does the model predict every year well? Which version should I use? Which parameters matter most? |
| [07 Preparing data](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/07_preparing_data/README.md) | How do I turn raw logger files into checked daily input files? |
| [08 Climate](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/08_climate/README.md) | How much warmer would the river be in a warmer climate? |
| [09 Integrator stability](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/09_integrator_stability/README.md) | Why is `CRN` the default, and when do the other integrators fail? |

**Many rivers at once.** The notebook
[notebooks/colab_camels_ch_assessment.ipynb](https://github.com/LukeAFullard/pyair2stream/blob/main/notebooks/colab_camels_ch_assessment.ipynb)
downloads the CAMELS-CH data and runs the full workflow (DE-MCMC,
cross-validation, held-out years) on every qualifying Swiss river, on Google
Colab or locally, resuming where it stopped. All 81 rivers take about 3 hours
on 4 cores.

**Was a temperature limit exceeded?** Examples 01 to 03 show the usual route:

1. Check that the model predicts your river well (example 01).
2. Measure its uncertainty with `run_mode: "DE-MCMC"` (example 02).
3. Simulate the period 1,000 times. The share of simulations above the limit
   is the probability that it was exceeded (example 03).
4. Check that answer on the years you calibrated on, and correct it for the
   model's error on the hottest days (cross-validation, example 03).
5. Report a probability with its range and the check, not a yes or no. Work
   through the checklist in [User Guide §14](https://github.com/LukeAFullard/pyair2stream/blob/main/USER_GUIDE.md#14-checklist-for-results-that-support-a-decision).

The model gives daily **means**. A limit on daily maximum temperature needs an
extra step, which you must justify.

## Documentation

| If you want to... | Read |
|---|---|
| prepare data, choose settings, run the model and read the results | [USER_GUIDE.md](https://github.com/LukeAFullard/pyair2stream/blob/main/USER_GUIDE.md) |
| follow a worked example | [examples/](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/README.md) |
| understand the uncertainty ranges and probabilities, and which tool answers which question | [docs/UNCERTAINTY.md](https://github.com/LukeAFullard/pyair2stream/blob/main/docs/UNCERTAINTY.md) (start with §1) and [User Guide §11](https://github.com/LukeAFullard/pyair2stream/blob/main/USER_GUIDE.md#which-tool-for-which-question) |
| know exactly what the software computes, and its limits | [docs/METHODS.md](https://github.com/LukeAFullard/pyair2stream/blob/main/docs/METHODS.md) (read §16 before using results for a decision) |
| see the evidence that it works | [validation/REPORT.md](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md), and the 81-river check in [validation/reports/CAMELS_CH.md](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/reports/CAMELS_CH.md) |
| see which published results it reproduces, and the errors found in them | [docs/PUBLISHED_RESULTS.md](https://github.com/LukeAFullard/pyair2stream/blob/main/docs/PUBLISHED_RESULTS.md) |
| see what changed between versions | [CHANGELOG.md](https://github.com/LukeAFullard/pyair2stream/blob/main/CHANGELOG.md) |
| read the draft journal article and its supplement | [paper/README.md](https://github.com/LukeAFullard/pyair2stream/blob/main/paper/README.md) |

## Is it correct?

A [validation suite](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/README.md) tests this. Its results are in
[validation/REPORT.md](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md). In short:

- **Same results as the original program.** It computes the same water
  temperatures as the original Fortran program, to 5×10⁻⁶ °C, for every model
  version and solution method ([V1](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md#v1)).
- **Reproduces published results.** The model's authors published results for
  three Swiss rivers, in 2015 and 2016. Given their parameters, pyair2stream
  reproduces all 30 published errors of each paper
  ([V2](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md#v2), [V13](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md#v13)). It also
  reproduces an independent group's simulations for 23 rivers in British
  Columbia, day by day. One of their 46 series matches only when a date error
  in their run is copied ([V15](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md#v15)).
- **Finds errors in those publications.** Each of the three studies has an
  error or a missing detail. [docs/PUBLISHED_RESULTS.md](https://github.com/LukeAFullard/pyair2stream/blob/main/docs/PUBLISHED_RESULTS.md)
  lists them, with the evidence.
- **Finds a known answer.** On data made by the model from known parameters,
  the fitted model predicts other years to within 0.04 °C
  ([V3](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md#v3)).
- **Uncertainty ranges on made-up data.** On data made by the model from
  known parameters, 90% ranges for single days held on 89–91% of days, and
  every level from 50% to 99% was within 1.5 points of its target. With the
  default settings, 90% parameter ranges contained the true values 93–98% of
  the time. That stayed true when each year's errors were shifted by a
  different amount, as on real rivers: parameter ranges and the ranges of
  paired scenario differences still held, but 90% ranges of 30-day means held
  only 83–85% of the time ([V4](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md#v4)).
- **Uncertainty ranges on real rivers are a little narrow.** On real rivers, in
  years not used for fitting, 90% ranges held on 85–90% of days
  ([V5](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md#v5)). On 23 rivers in British Columbia, which
  played no part in developing the error model, they held on 87% of days (95%
  confidence interval 82–91%, rivers and months resampled) and 85% of 30-day
  means (77–92%) ([V18](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md#v18)).
- **An optional widening for sites where ranges hold too rarely.** The
  cross-validation measures how far the years it held out fell outside their
  ranges, and a margin of that size can widen the ranges (conformal margins).
  On the British Columbia rivers, 90% ranges then held on 91% of days
  (86–94%) and 92% of 30-day means (86–97%). On the Swiss rivers, where they
  already held, the margins were small and the ranges kept holding
  ([V19](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md#v19)).
- **Tested once on rivers it had never seen.** After V19 the method was frozen,
  and the pass criteria were written down before any model was run on 30
  rivers of the north-eastern United States, chosen by a fixed rule from USGS
  records. With the margins, 90% ranges in later years held on 92% of days
  (90–94%) and 93% of 30-day means (90–96%), and the check passes. Without
  them they held on 91% of days, but 95% ranges in held-out years held on only
  92% of days and 91% of 30-day means ([V20](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md#v20)).
- **Single rivers vary.** The figures above are averages over rivers. With the
  margins, a new river's 90% ranges for later-year days are expected to hold on
  about 88–98% of days (95% prediction range from how much the rivers differed,
  V20; 88–97% in British Columbia, V19). The range depends on the region: on
  81 Swiss rivers it was 83–95% (below).
  Check your own river by
  cross-validation ([User Guide §14](https://github.com/LukeAFullard/pyair2stream/blob/main/USER_GUIDE.md#14-checklist-for-results-that-support-a-decision)).
- **81 Swiss rivers (exploratory).** Run with default settings on every
  CAMELS-CH river with at least 3 complete years, the model's median error in
  held-out years was 0.87 °C, and its 90% ranges held on 87.5% of held-out
  days (85.7–89.2%), with or without the margins; 33 rivers held less than
  88%. The largest errors were just below large lakes, which a model without
  lake storage cannot represent. No pass criteria were fixed in advance, so
  this is not one of the 20 checks
  ([validation/reports/CAMELS_CH.md](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/reports/CAMELS_CH.md)).
- **Probabilities need the check.** The model can be too warm on the hottest
  days. So ranges for yearly peaks read straight from the simulations
  (uncorrected) held in only 73–92% of years. The correction shifts every
  simulated peak by the model's average error in that statistic in years it
  was not fitted to, measured by cross-validation, with an allowance for the
  uncertainty of that average. Corrected ranges held in 85–94% of years
  ([V11](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md#v11)).
- **Warmer and lower-flow years.** Fitted on the coolest years, the model
  predicted the warmest years almost as well: at most 0.07 °C worse. The same
  held when it was fitted on the highest-flow years and tested on the
  lowest-flow years. It beat both simple alternatives in 10 of 12 cases; the
  two others are version 5 on the Rhône ([V10](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md#v10),
  which does not pass: see below).
- **How many years of data.** Fitted on any 3 consecutive years, the model
  predicted later years almost as well as when fitted on the whole record (7
  to 21 years): the median error was at most 0.03 °C larger. One year was often
  enough, but an unusual year made the predictions up to 0.18 °C worse
  ([V16](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md#v16)).
- **Better than a regression.** In years not used for fitting, version 8
  predicted daily temperatures better than every regression on air temperature
  on 23 of 26 rivers. The median error was 0.74 °C against 0.89 °C for the
  best regression in Switzerland, and 0.96 °C against 1.17 °C in British
  Columbia. On yearly peaks and the hottest days its lead was smaller. In
  British Columbia it did better than every regression on 13 of 23 rivers for
  yearly peaks, and on 16 of 23 for the hottest days. On the Swiss yearly
  peaks, a straight line on air temperature did about as well
  ([V17](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/REPORT.md#v17)).
- **Where it falls short.** Five of the 20 checks do not meet all their
  criteria:
  - V5: daily 95% and 99% ranges were too narrow on some rivers in years not
    used for fitting (95% ranges held on 91–95% of days, 99% ranges on
    95–99.5%), and version 5's 90% ranges on the Rhône held on 84.8%;
  - V9: for version 5 (no discharge), the probability that a yearly peak
    exceeded a limit was no better than going by how often past years
    exceeded it. Version 8's probabilities were better;
  - V10: version 5 did not beat the simple alternatives on the Rhône, a river
    whose summer temperature depends on its flow, and in one case its
    uncertainty run did not converge;
  - V14: on the hottest days of the three Swiss rivers, version 5's 90% ranges
    held on only 83–84% of days. Version 8's held on 91%;
  - V18: on the British Columbia rivers, without the conformal margins, 90%
    ranges held on 85–87% of days, 7-day and 30-day means in later years, and
    82–86% in held-out years; 95% ranges on 92%. Corrected 90% ranges of the
    highest daily mean and of days above a threshold held in 81% and 76% of
    held-out years.

  Most of these point to version 5 on a flow-driven river, to ranges above
  90%, and to 30-day means; the conformal margins (V19, V20) correct the
  last two. The report gives the details. Check your own results on
  years not used for fitting ([User Guide §14](https://github.com/LukeAFullard/pyair2stream/blob/main/USER_GUIDE.md#14-checklist-for-results-that-support-a-decision)).

To run the tests and the validation suite (the Fortran comparison tests and V1
need `gfortran` and the submodule; without them those tests fail rather than
skip, so a passing run always means the Fortran comparison ran):

```bash
git submodule update --init --recursive
pip install -e ".[examples]" pytest      # [examples]: openpyxl, for published tables in Excel files
pytest tests/
python validation/run_all.py --quick     # about 2 minutes; the full suite takes 4 to 5 hours on 4 cores
```

## Differences from the original Fortran

With the same settings, the results match the Fortran. The main differences:

- safer defaults: the stable `CRN` solution method and the DE optimiser;
- clear errors instead of silently wrong numbers, for example for missing days
  or zero flow;
- the mean discharge (`Qmedia`) of the calibration is kept for validation and
  scenario runs, instead of being recomputed;
- new features: uncertainty, scenarios, gaps, cross-validation and more.

The full list is in [docs/METHODS.md §17](https://github.com/LukeAFullard/pyair2stream/blob/main/docs/METHODS.md#17-differences-from-the-fortran-original).

## Citing

Please cite the original model:

> Toffolon, M. and Piccolroaz, S. (2015). A hybrid model for river water
> temperature as a function of air temperature and discharge. *Environmental
> Research Letters*, 10(11), 114011. https://doi.org/10.1088/1748-9326/10/11/114011

Also give the pyair2stream version you used (`pip show pyair2stream`) or, if
you installed it from the repository, the git commit (`git rev-parse HEAD`),
for example:

> Water temperatures were simulated with pyair2stream `<version>`
> (https://github.com/LukeAFullard/pyair2stream).

## Help

To report a problem or ask a question, open an issue on
[GitHub](https://github.com/LukeAFullard/pyair2stream/issues). Please include
your settings file, the full error message and the pyair2stream version or commit.

## License

[CC BY-SA 3.0](https://github.com/LukeAFullard/pyair2stream/blob/main/LICENSE), the license of the original air2stream code.
