# 06 Cross-validation: is every year predicted well?

**Questions and answers:**

| Question | Answer for the Mentue |
|---|---|
| Does the model predict every year well, or only some? | Every year, to within 0.9 °C. 2007 is the hardest. |
| Is the full model (version 8) worth its extra parameters? | Slightly: 0.66 °C against 0.69 °C for version 5. It is needed for questions about flow. |
| How firmly do the data fix the parameters? | Some firmly, some loosely, and `a4` not at all. |
| Which parameters matter most? | `a3` and `a2`: how fast and how strongly the water follows the air. |

**How it works.** Cross-validation hides one year, calibrates on the others, and
predicts the hidden year. It repeats this for every year. Each calibration is called a
**fold**. Because each year is predicted without its own water temperatures, the errors
are an honest measure of how well the model predicts a new year. ([More in plain
language.](../../docs/UNCERTAINTY.md#8-testing-on-hidden-years-cross-validation))

## Run it

```bash
python examples/06_cross_validation/run.py
```

This takes about three minutes. The settings files [`version5.yaml`](version5.yaml) and
[`version8.yaml`](version8.yaml) are ordinary calibrations with one extra block:

```yaml
cross_validation:
  enabled: true
  unit: "year"             # hide one calendar year at a time: each of 2002-2009 in turn
```

```python
import pyair2stream

for v in (5, 8):
    result = pyair2stream.run(f"examples/06_cross_validation/version{v}.yaml")
    result.scores["cross-validation"]     # all hidden days together: NSE, KGE, RMSE
```

They also fix `Qmedia`, the mean flow of 2002–2009, so that every fold scales flow in
the same way.

Each run writes, among others:

| File | What it holds |
|---|---|
| `cv_results.csv` | one row per hidden year, with scores and parameters; then the scores of all hidden days together (`pooled`) and the parameters' 90% intervals (`jackknife_90_lower`, `_upper`) |
| `cv_bias_by_month.png`, `.csv` | the average error in each month |
| `cv_yearly_statistics.csv` | a check of each year's peaks and days above a threshold, used in [example 03](../03_compliance/README.md) |

## Is every year predicted well?

| Year hidden | RMSE, version 5 | RMSE, version 8 |
|---|---|---|
| 2002 | 0.70 °C | 0.60 °C |
| 2003 | 0.66 °C | 0.71 °C |
| 2004 | 0.56 °C | 0.54 °C |
| 2005 | 0.62 °C | 0.64 °C |
| 2006 | 0.76 °C | 0.64 °C |
| 2007 | 0.83 °C | 0.89 °C |
| 2008 | 0.64 °C | 0.56 °C |
| 2009 | 0.69 °C | 0.67 °C |
| **all hidden days** | **0.69 °C** | **0.66 °C** |

![RMSE on each held-out year](figures/rmse_by_year.png)

*Drawn with `pyair2stream.plots.cv_by_fold`. The dashed lines are the scores of all
hidden days together.*

- **When one year stands out, find out why** before relying on the model in similar
  conditions. The Mentue's 2007 had the warmest April and May of the record, and a
  summer flow about three times the usual.
- **Version 8 is a little better overall,** and better in five of the eight years.
  Version 5 does not use flow, so it cannot answer questions such as [example
  04](../04_scenario/README.md)'s.
- **Look at the average error by month too.** Here no month's interval excludes zero for
  version 8. A version that does not suit a river shows a seasonal pattern: on the
  Rhône, version 5 was too warm every summer and too cool in spring and autumn.

## How firmly do the data fix the parameters?

Each fold is a separate calibration, so cross-validation also shows how much the
best-fit parameters move when the data change. For version 8:

| Year hidden | a1 | a2 | a3 | a4 | a5 | a6 | a7 | a8 |
|---|---|---|---|---|---|---|---|---|
| 2002 | 0.912 | 0.635 | 0.750 | 0.107 | 2.288 | 1.545 | 0.601 | 0.241 |
| 2003 | 0.925 | 0.677 | 0.795 | 0.096 | 2.689 | 1.764 | 0.602 | 0.282 |
| 2004 | 0.926 | 0.659 | 0.778 | 0.062 | 2.562 | 1.701 | 0.601 | 0.268 |
| 2005 | 0.888 | 0.681 | 0.800 | 0.061 | 2.685 | 1.747 | 0.601 | 0.278 |
| 2006 | 0.849 | 0.669 | 0.783 | 0.048 | 2.781 | 1.782 | 0.595 | 0.289 |
| 2007 | 0.873 | 0.639 | 0.756 | 0.070 | 2.766 | 1.991 | 0.603 | 0.282 |
| 2008 | 0.878 | 0.629 | 0.742 | 0.078 | 2.340 | 1.550 | 0.601 | 0.244 |
| 2009 | 0.848 | 0.660 | 0.775 | −0.036 | 2.630 | 1.710 | 0.602 | 0.272 |
| **mean** | 0.887 | 0.656 | 0.772 | 0.061 | 2.593 | 1.724 | 0.601 | 0.270 |
| **90% interval** | 0.742–1.033 | 0.564–0.749 | 0.674–0.871 | −0.144–0.265 | 1.720–3.465 | 1.061–2.387 | 0.590–0.612 | 0.185–0.354 |

![Parameters fitted without each year, and their 90% intervals](figures/parameters_by_fold.png)

*Each parameter as a percentage of its mean, with two ratios added
(`plots.cv_parameters(..., combinations=...)`). `a4` is not drawn: its interval includes
zero, so a percentage of it means nothing.*

- **Some parameters are fixed firmly.** `a7`, the timing of the yearly cycle, comes back
  within ±1% every time, and `a1` to `a3` within ±5%.
- **Others are looser.** `a5`, `a6` and `a8` move by up to 16%, most when the unusual
  year 2007 is left out.
- **The data do not fix `a4`.** Its interval includes zero, so this record cannot tell
  whether flow changes how fast the river responds. Version 7 sets `a4` to zero.
- **Parameters that trade off move together,** and their ratios are much steadier:

| Ratio | Meaning | Range over the folds | 90% interval |
|---|---|---|---|
| `a2/a3` | how much the water warms per degree of air temperature | 0.845 to 0.854 | ±2% (each alone: ±13–14%) |
| `a5/a8` | the temperature that the flow terms pull the water towards | 9.5 to 9.8 °C | ±5% (each alone: ±31–34%) |

This is why the predictions change so little when single values move.

### About the 90% intervals

Do not use the spread between folds (the `std` row) as an uncertainty. It is far too
small, because any two folds share six of their seven calibration years. The
**jackknife** corrects for this, and gives the intervals in the last row, here 2.5 times
wider than the spread would. ([How it
works.](../../docs/UNCERTAINTY.md#11-how-well-are-the-parameters-known))

- **They are approximate.** In a test with known parameters they contained the true
  value 83–95% of the time. The MCMC ranges of example 02 did as well or better: 97% for
  version 5 and 93% for version 8 ([V4](../../validation/REPORT.md#v4)).
- **They describe years like those in the record.** Much lower summer flows, for
  example, could need other values.
- **Never combine the ends of several intervals,** such as a high `a5` with a low `a8`:
  such combinations do not fit the data. For predictions with a range, use example 02.

Published parameters can lie outside these intervals. Several of version 8's published
values for the Mentue do (for example `a5` = 4.39). They lie along the same valley of
almost equally good fits, away from its lowest point
([V2](../../validation/REPORT.md#v2)).

## Which parameters matter most?

A sensitivity analysis moves one parameter at a time and records how much the simulated
temperature changes. [`sensitivity.yaml`](sensitivity.yaml) sets:

```yaml
sensitivity_analysis: true
sensitivity_perturbations: [1.0]          # move each parameter up and down by 1% ...
sensitivity_perturbation_mode: "range"    # ... of its allowed range, so that parameters can be compared
```

| Parameter | What it does | Change for 1% of its range |
|---|---|---|
| `a3` | how fast the water returns to balance | 1.05 °C |
| `a2` | the effect of air temperature | 0.72 °C |
| `a8` | the return to balance, scaled by flow | 0.40 °C |
| `a1` | a constant heat input | 0.20 °C |
| `a5` | a constant, scaled by flow | 0.16 °C |
| `a7` | the timing of the yearly cycle | 0.05 °C |
| `a6` | the size of the yearly cycle | 0.05 °C |
| `a4` | the flow exponent | 0.007 °C |

![Mean change in simulated water temperature when each parameter moves by 1% of its range](figures/sensitivity.png)

- `a4` hardly changes the simulation, which is why the data cannot fix it.
- The numbers are for small changes near the best fit, one parameter at a time. They
  ignore trade-offs, and depend on the width of the allowed ranges.
- A low sensitivity does not mean a poorly known parameter. `a7` changes little per 1%
  of its range (3.7 days), yet the data fix it within ±1%.

## What it means

- **In a year like 2002–2009, expect a typical daily error of about 0.7 °C,** and up to
  0.9 °C in an unusual year.
- It does not show how the model does in conditions outside the record, such as a much
  drier or warmer year, or with uncertain inputs.
- Each year is predicted from later years as well as earlier ones. For predicting the
  future, a test on later years only ([example 01](../01_quickstart/README.md)) is
  stricter.

**Use cross-validation to** choose a model version, report how well the model predicts
unseen years, and see how firmly the data fix each parameter. A single split into
calibration and validation tests only one set of years.

## Next

[Example 07](../07_preparing_data/README.md) shows how to prepare your own data from raw
logger files.
