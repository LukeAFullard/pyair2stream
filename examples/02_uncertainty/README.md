# 02 Uncertainty: how far could a prediction be from the truth?

**Question:** what range of water temperatures should we expect on each day of
2010–2012, and does that range contain the real measurements as often as it claims?

**Answer:** the 90% range is about 2 °C wide. It contained 89% of the measurements in
years the model had not seen. An optional margin, measured on the calibration years,
raised this to 91%.

**You will learn to**

1. calibrate the model and measure its uncertainty;
2. predict other years with a range;
3. test the range on hidden years;
4. widen it if it is too narrow.

The [uncertainty guide](../../docs/UNCERTAINTY.md) explains the ideas in plain language
(§4, §6 and §8).

## Run it

[`run.py`](run.py) runs all four steps, prints the checks and draws the figures, in
about four minutes:

```bash
python examples/02_uncertainty/run.py
```

The steps are four calls on one `pyair2stream.Model`, which holds the settings and
passes each step's files to the next. Run them from the repository's top folder:

```python
import pyair2stream

m = pyair2stream.Model("examples/02_uncertainty/settings.yaml")
```

Each step gets its own folder in `output/`, and its settings are saved as
`output/<step>.yaml`.

## Step 1: calibrate, and measure the uncertainty

```python
calibration = m.calibrate()
```

This takes about two minutes. It finds the best fit, then collects thousands of other
parameter sets that fit almost as well, and measures the size and persistence of the
model's daily errors. At the end it reports:

```
  6000 steps: max autocorrelation time 34.9, max split-Rhat 1.0090
MCMC converged after 6000 steps (at least 50 x the autocorrelation time, split-Rhat below 1.01).
...
Interval check: 91.1% of 2907 observed days lie inside the 90% prediction interval.
```

**Check two things:**

- **"MCMC converged".** The search has run long enough. You do not need to judge the
  numbers yourself. If it does not converge, the run stops with an error, which usually
  means that the data cannot fix all the parameters: try a simpler model version.
- **The interval check.** It should be close to 90%. For the calibration years it nearly
  always is. The real test comes next.

## Step 2: predict other years

```python
prediction = m.predict("data/switzerland/MAH_2369_validation.csv", name="prediction")
```

This makes 1,000 simulations of 2010–2012. Each uses a different parameter set and has
realistic random errors added. The 90% range on each day runs from the 5th to the 95th
percentile. It is written to `Forward_Prediction_Envelopes_Mentue_c_1d.csv` in
`output/prediction/`.

These years have measurements, so the run reports how many fall inside:

```
Interval check: 89.1% of 1095 observed days lie inside the 90% prediction interval.
```

That is close to 90%, and slightly below. This is typical: the model's errors are a
little larger in years it has not seen.

![Prediction interval and observations, summer 2010](figures/interval_summer_2010.png)

*The 90% range (shaded) and the measured temperature in summer 2010. A measurement
outside would be marked with a cross. In this summer all 122 fell inside.*

## Step 3: test the range on hidden years

```python
m.check()
```

In a real application you may have no later years to test on. Cross-validation uses the
calibration years instead: it hides each one in turn, predicts it from the others, and
records how far the measurements fell outside the range. This takes about a minute and a
half.

It also works out a **margin**: how much to add to both edges of the range so that it
would have held in the hidden years.

```
Conformal margins of the 90% interval (...):
  days: margin +0.06 degC; inside 88.4% without, 89.9% with
  7-day means: margin +0.00 degC; inside 90.0% without, 89.3% with
  30-day means: margin +0.04 degC; inside 87.3% without, 89.1% with
```

"Without" is the share of hidden values inside the range as it is. "With" tests the
margin fairly: each hidden year is judged with a margin made from the *other* years. On
the Mentue the margins are small, because the range was already nearly right.

## Step 4: predict again with the margin

```python
m.predict("data/switzerland/MAH_2369_validation.csv", name="prediction_conformal", conformal=True)
```

The file of ranges now also has the widened one (`Twat_mod_lower_conformal`,
`Twat_mod_upper_conformal`):

```
Conformal margin of the 90% interval: +0.061 degC, from 8 held-out years (...).
Interval check: 89.1% of 1095 observed days lie inside the 90% prediction interval.
Interval check: 91.1% of 1095 observed days lie inside the 90% conformal prediction interval.
```

For 7-day or 30-day means, compute the means in each simulation and apply the margin
made for that length:

```python
import pandas as pd
from pyair2stream import scenario

ens, dates = m.ensemble("prediction_conformal")                           # the 1,000 series, and their dates
means = pd.DataFrame(ens.T).rolling(30).mean().to_numpy().T              # 30-day moving means, in each series
margin = scenario.conformal_margin(m.margins(), 90, window_days=30)
lower, upper = scenario.conformal_range(means[:, 29:], 90, margin, floor=0.0)   # floor: Tice_cover
```

**The effect in 2010–2012:**

| 90% or 95% range of | margin | inside, without → with | width, without → with |
|---|---|---|---|
| days, 90% | +0.06 °C | 89.1 → 91.1% | 2.06 → 2.18 °C |
| days, 95% | +0.14 °C | 93.6 → 95.1% | 2.45 → 2.72 °C |
| 7-day means, 90% | +0.00 °C | 91.8 → 91.8% | 1.75 → 1.76 °C |
| 30-day means, 90% | +0.04 °C | 89.6 → 90.9% | 1.21 → 1.30 °C |

![Interval with and without the conformal margin](figures/interval_conformal.png)

*Left: spring 2011. Shaded: the 90% range. Dashed: the widened one. Open squares:
measurements inside only with the margin. Crosses: outside both. Right: the share of
2010–2012 values inside at each level, without (open markers) and with (filled markers)
the margin. On the dotted line a range holds exactly.*

**Is the margin worth using?** Here it changes little. Where ranges are too narrow it
matters more: on 23 rivers in British Columbia, 90% ranges for 30-day means held 84.8%
of the time without it and 92.1% with it ([V19](../../validation/REPORT.md#v19)).

**What the margin cannot do**

- It cannot fix a kind of error the hidden years did not have. In the cold spell of
  February–March 2012, 27 days fell outside the range, and 26 still did with the margin.
- It is the same all year, so check the season you care about.
- It is only as good as the years behind it, here 8. With fewer than about 5 it is
  uncertain, and it does not carry over to other levels: at 50%, the 30-day margin made
  a range that then held on only 42.5% of values.
- It is not for yearly peaks ([example 03](../03_compliance/README.md)) or for the
  difference between two scenarios.

## What it means

- On about 9 days in 10, the measured temperature lay inside the 90% range, in years the
  model had not seen. The range is honest for **single days** in years like these.
- It says nothing directly about weekly means, yearly peaks or counts of warm days.
  Those have to be computed in each simulation ([example
  03](../03_compliance/README.md)).
- It takes air temperature and flow as exact, and assumes that the river has not
  changed.

## About the settings

Keep the defaults. [ERROR_MODEL.md](../../docs/ERROR_MODEL.md) gives the reasons. The
settings file writes out `noise_model: "ar1"`, the default, because it matters most: it
treats the model's errors as lasting from day to day, as they really do. With the
alternative, `"iid"`, 90% ranges for 7-day means held only 39–59% of the time on the
Swiss rivers, against 87–93% ([V5](../../validation/REPORT.md#v5)).

## About the parameters

`parameter_significance_DE-MCMC_Mentue.csv` in `output/calibration/` gives each
parameter's range. For example, `a5` is 2.55 in the best fit, and its 90% range is 2.03
to 4.25. The ranges are wide because several combinations fit almost equally well. Rely
on the predictions rather than on single parameter values
([why](../../docs/UNCERTAINTY.md#11-how-well-are-the-parameters-known)).

## Next

[Example 03](../03_compliance/README.md) turns these predictions into the probability
that a temperature limit was exceeded.
