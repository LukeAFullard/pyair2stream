# pyair2stream

[![License: CC BY-SA 3.0](https://img.shields.io/badge/License-CC_BY--SA_3.0-lightgrey.svg)](https://github.com/LukeAFullard/pyair2stream/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://github.com/LukeAFullard/pyair2stream/blob/main/pyproject.toml)

pyair2stream predicts the **daily mean water temperature of a river** from daily air
temperature and, optionally, river flow (discharge). It is a Python version of
**air2stream** (Toffolon and Piccolroaz, 2015): one equation, based on a river's heat
budget, that you fit to water temperatures measured at your own site.

Use it to:

- fill gaps in a water temperature record;
- estimate the effect of a change in flow, such as a water abstraction;
- project water temperature in a warmer climate;
- estimate the probability that a temperature limit was exceeded.

Each of these can come with an uncertainty range, and with a test of that range on years
the model was not fitted to. You do not need a background in statistics: the
[uncertainty
guide](https://github.com/LukeAFullard/pyair2stream/blob/main/docs/UNCERTAINTY.md)
explains every step in plain language.

> pyair2stream is a community project. The authors of the original model did not write
> it and do not maintain it.

## Install

You need Python 3.9 or newer.

```bash
pip install pyair2stream
```

## Try the example

The examples and their data are in the repository, not in the installed package:

```bash
git clone https://github.com/LukeAFullard/pyair2stream.git
cd pyair2stream
pyair2stream --config examples/01_quickstart/config.yaml
```

This fits the model to eight years of data from the Mentue, a small Swiss river, then
predicts the next three years, which the fit did not use. It takes under a minute. Open
`examples/01_quickstart/output/summary.md` to see the result: the typical error in the
three new years is 0.78 °C. The [example's
page](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/01_quickstart/README.md)
explains the output.

## Use your own data

**1. Prepare two CSV files**, each with one row per calendar day. The model is fitted to
the first (the *calibration* file) and tested on the second (the *validation* file,
holding different years).

```csv
Date,T_air,T_water,Discharge
2020-01-01,5.2,4.1,12.5
2020-01-02,4.8,,11.8
2020-01-03,6.1,4.0,10.2
```

Temperatures are daily means in °C; discharge can be in any unit. Water temperature may
have gaps: leave the cell blank. Air temperature and discharge must be complete, or you
can use [gap-tolerant
mode](https://github.com/LukeAFullard/pyair2stream/blob/main/USER_GUIDE.md#10-gap-tolerant-mode).
The calibration file needs at least one year; several are better.

**2. Write a settings file**, for example `config.yaml`:

```yaml
project_name: "my_river"
station_name: "Station_A"
version: 8                 # use 5 if you have no discharge data
run_mode: "DE"             # fit the model
random_seed: 42            # makes the result repeatable

paths:
  input_data: "data/calibration.csv"
  validation_data: "data/validation.csv"
  output_dir: "output"

parameter_bounds:          # search ranges for the parameters a1 to a8 (a good start for any river)
  min: [-5, -5, -5, -1, 0,  0,  0, -1]
  max: [15, 1.5, 5,  1, 20, 10, 1,  5]
```

**3. Run it** from the folder the paths are relative to:

```bash
pyair2stream --config config.yaml
```

or in Python:

```python
import pyair2stream

result = pyair2stream.run("config.yaml")
result.scores["validation"]["RMSE"]     # the typical error in the validation years, °C
```

**4. Read `summary.md`** in the output folder. The validation score matters most,
because it shows how well the model predicts years it has not seen. The [User
Guide](https://github.com/LukeAFullard/pyair2stream/blob/main/USER_GUIDE.md#8-understanding-the-output-files)
says what to check next.

## Worked examples

| Example | Question it answers |
|---|---|
| [01 Quickstart](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/01_quickstart/README.md) | Does the model reproduce this river, including in new years? |
| [02 Uncertainty](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/02_uncertainty/README.md) | How far could a prediction be from the truth? |
| [03 Compliance](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/03_compliance/README.md) | How likely is it that a temperature limit was exceeded? |
| [04 Scenario](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/04_scenario/README.md) | What would taking 30% of the flow do? |
| [05 Gaps](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/05_gaps/README.md) | What should I do about missing data? |
| [06 Cross-validation](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/06_cross_validation/README.md) | Is the model reliable in every year? Which version should I use? |
| [07 Preparing data](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/07_preparing_data/README.md) | How do I turn raw logger files into daily input files? |
| [08 Climate](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/08_climate/README.md) | How much warmer would the river be in a warmer climate? |
| [09 Integrator stability](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/09_integrator_stability/README.md) | Why should I keep the default solution method? |

To run the model on many rivers, see the [CAMELS-CH
notebook](https://github.com/LukeAFullard/pyair2stream/blob/main/notebooks/colab_camels_ch_assessment.ipynb),
which covers 81 Swiss rivers.

## How well does it work?

A suite of 21 checks tests the software and the model on real rivers in Switzerland,
British Columbia and the north-eastern United States.

| Question | Result |
|---|---|
| Does it match the original program? | Yes, to within 0.000005 °C for every model version and solution method. |
| Does it reproduce published studies? | Yes: all 60 published model errors in the original authors' two papers, and an independent group's daily simulations for 23 rivers (one of their 46 series only when a date error in their run is repeated). |
| How large is the typical error in years the model was not fitted to? | About 0.7 °C on 3 Swiss rivers and 1.0 °C on 23 rivers in British Columbia (medians, version 8). |
| Is it better than a regression on air temperature? | For daily temperature, yes on 23 of 26 rivers. For yearly peaks, its advantage is small. |
| Do its 90% ranges contain 90% of new measurements? | Nearly: 87–91% of days on average, depending on the region, and 89–92% with an optional correction. Single rivers vary more. |

**Where it falls short.** Know these before you rely on a result:

- It predicts daily **means**, not daily maxima.
- Versions 3 and 5, which ignore discharge, do poorly on rivers whose summer temperature
  depends on flow.
- It can be systematically too warm or too cool on the hottest days of the year. The
  package measures this and corrects for it ([example
  03](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/03_compliance/README.md)).
- A calibration ages. On 77 Swiss rivers, 90% ranges for the season's mean and the number
  of warm days held in 82–89% of years up to 5 years after calibration, and in 62–80%
  after that: the rivers warmed more than the model predicted. [Recalibrate with recent
  years](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/reports/CAMELS_CH_LATER_YEARS.md).
- Errors are largest just below large lakes, which the model does not represent.
- Results vary between rivers, so check the model at your own site.

Six of the 21 checks miss at least one of their targets. The [validation
page](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/README.md) says
which, and what that means for you.

## Documentation

| Read this | If you want to |
|---|---|
| [User Guide](https://github.com/LukeAFullard/pyair2stream/blob/main/USER_GUIDE.md) | prepare data, choose settings, run the model, read the results, or fix an error |
| [Examples](https://github.com/LukeAFullard/pyair2stream/blob/main/examples/README.md) | follow a complete analysis on real data |
| [Uncertainty guide](https://github.com/LukeAFullard/pyair2stream/blob/main/docs/UNCERTAINTY.md) | understand and report ranges and probabilities, in plain language |
| [Methods](https://github.com/LukeAFullard/pyair2stream/blob/main/docs/METHODS.md) | know exactly what the software computes, and its assumptions |
| [Error model](https://github.com/LukeAFullard/pyair2stream/blob/main/docs/ERROR_MODEL.md) | review the statistics behind the ranges: reasons, evidence and likely criticisms |
| [Validation](https://github.com/LukeAFullard/pyair2stream/blob/main/validation/README.md) | see the evidence that it works, and where it does not |
| [Published results](https://github.com/LukeAFullard/pyair2stream/blob/main/docs/PUBLISHED_RESULTS.md) | repeat or cite an earlier air2stream study |
| [Changelog](https://github.com/LukeAFullard/pyair2stream/blob/main/CHANGELOG.md) | see what changed between versions |

## If you know the Fortran program

With the same settings the results are the same. The main differences are:

- The default solution method (`CRN`) is stable at any flow, and the default fitting
  method (`DE`) finds the best fit more reliably.
- Problems such as missing days or zero flow stop the run with a clear message.
- The mean discharge of the calibration period is kept for validation and scenario runs
  instead of being recalculated.
- Uncertainty ranges, scenario comparisons, gap handling and cross-validation are new.

[Methods
§17](https://github.com/LukeAFullard/pyair2stream/blob/main/docs/METHODS.md#17-differences-from-the-fortran-original)
has the full list.

## Citing

Please cite the original model:

> Toffolon, M. and Piccolroaz, S. (2015). A hybrid model for river water temperature as
> a function of air temperature and discharge. *Environmental Research Letters*, 10(11),
> 114011. https://doi.org/10.1088/1748-9326/10/11/114011

and give the pyair2stream version you used (`pip show pyair2stream`), or the commit
(`git rev-parse HEAD`) if you installed it from the repository:

> Water temperatures were simulated with pyair2stream `<version>`
> (https://github.com/LukeAFullard/pyair2stream).

## Help and development

Report problems or ask questions in the [issue
tracker](https://github.com/LukeAFullard/pyair2stream/issues). Include your settings
file, the full error message and the version.

To run the tests, which compare against the original Fortran, you need `gfortran`:

```bash
git submodule update --init --recursive
pip install -e ".[examples]" pytest
pytest tests/
python validation/run_all.py --quick     # about 2 minutes; the full suite takes 4 to 5 hours on 4 cores
```

## License

[CC BY-SA 3.0](https://github.com/LukeAFullard/pyair2stream/blob/main/LICENSE), the
license of the original air2stream code.
