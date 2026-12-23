# 08 Climate: what would a warmer climate do?

**Question:** if the air over the Mentue had been 2 °C warmer in 2010–2012, how much
warmer would the river have been, and how often would a 20 °C limit on the 7-day mean
have been exceeded? What if summer flows had also been 20% lower?

**Answer:**

- The river warms by less than the air: about 1.5 °C in summer and 1.0 °C in winter.
  Lower summer flow adds only 0.06 °C.
- The limit, which was exceeded in one of the three years, would be exceeded in almost
  every year (probability 0.97 to 1.00).

This is the simplest kind of climate scenario, a "delta change": the measured air
temperature plus 2 °C on every day. The same steps work with [climate-model
data](#climate-model-data).

## How it works

Two questions need two treatments:

- **How much warmer?** This is a *change*, so each scenario simulation is subtracted
  from the baseline simulation with the same parameters and errors, as in [example
  04](../04_scenario/README.md).
- **Is the limit exceeded?** This is a *yearly statistic*, so it is computed in every
  simulation and corrected for the model's bias in yearly peaks, as in [example
  03](../03_compliance/README.md). All runs get the same correction.

## Run it

```bash
python examples/08_climate/run.py
```

This takes about five minutes. It makes the two scenarios from the measured data
(`warmer` and `warmer_drier`), then runs:

```python
import pyair2stream

m = pyair2stream.Model("examples/08_climate/settings.yaml")
m.calibrate()                                                          # with uncertainty (as example 02)
m.predict("data/switzerland/MAH_2369_validation.csv", name="baseline")      # 1,000 simulations, as measured
m.predict(warmer, name="warmer", paired_with="baseline")              # the same, with the air 2 °C warmer
m.predict(warmer_drier, name="warmer_drier", paired_with="baseline")  # 2 °C warmer, 20% less flow in June-September
m.check()                                                              # cross-validation, to check the yearly peaks (as example 03)
```

The scenario files have no water temperature, because it was not measured under these
conditions.

## Step 1: has the model seen such conditions?

A scenario warmer than any calibration year asks the model to go beyond its experience.
Check this first:

| | 2010–2012, measured | 2010–2012, +2 °C | Warmest of 2002–2009 |
|---|---|---|---|
| Mean summer air temperature | 18.3 °C | 20.3 °C | 21.3 °C (2003) |

Only 1.0% of the scenario's days are warmer than the warmest day of 2002–2009 (25.5 °C),
because the 2003 heatwave is in the calibration years. So this scenario stays mostly
within what the model was fitted to. When the model was calibrated only on the coolest
third of the years on the Swiss rivers, it predicted the warmest third almost as well:
at most 0.07 °C worse ([V10](../../validation/REPORT.md#v10)).

## Step 2: how much warmer is the river?

| Scenario | Change in | Median | 90% range |
|---|---|---|---|
| air +2 °C | summer mean | +1.52 °C | +1.48 to +1.56 °C |
| air +2 °C | winter mean | +1.02 °C | +0.96 to +1.08 °C |
| air +2 °C | whole-year mean | +1.35 °C | +1.31 to +1.40 °C |
| air +2 °C, 20% less summer flow | summer mean | +1.58 °C | +1.54 to +1.62 °C |
| air +2 °C, 20% less summer flow | winter mean | +1.02 °C | +0.96 to +1.08 °C |

![Monthly mean change in water temperature for both scenarios](figures/monthly_change.png)

*The change in each month: median (marker) and 90% range (bar). Dashed: the change in
air temperature. Drawn with `plots.change(diffs, dates, by="month", reference=2)`.*

**Why does the river warm less than the air, and least in winter?** In this model, 1 °C
warmer air raises the temperature the water is pulled towards by a2 / (a3 + a8·θ), where
θ is flow relative to its mean. Here that is 0.78 °C at the median summer flow and 0.63
°C at the mean flow. The Mentue carries more water in winter, so it responds less then.
In cold spells the water also cannot fall below 0 °C in either run.

**The ranges are narrow** because they show only the uncertainty of the parameters
within this model (see [What it means](#what-it-means)).

## Step 3: the yearly peaks and the limit

| Year | P(7-day mean > 20 °C): as measured | air +2 °C | air +2 °C, less summer flow | Days above 18 °C: as measured | air +2 °C | air +2 °C, less summer flow |
|---|---|---|---|---|---|---|
| 2010 | 0.54 | 1.00 | 1.00 | 30 (23 to 37) | 50 (42 to 59) | 51 (43 to 59) |
| 2011 | 0.35 | 0.99 | 0.99 | 18 (11 to 27) | 41 (32 to 50) | 42 (33 to 50) |
| 2012 | 0.15 | 0.97 | 0.98 | 24 (15 to 34) | 57 (45 to 69) | 59 (46 to 71) |

*"As measured" is the baseline simulation with the measured air temperature and flow.
Days above 18 °C: median (90% range).*

![The year's highest 7-day mean in 1,000 simulations, for each year and scenario](figures/yearly_peaks.png)

*Each year's highest 7-day mean: median (marker) and 90% range (bar), corrected. Grey
circles: as measured. Blue squares and orange triangles: the two scenarios. The number
above each bar is the probability of exceeding the 20 °C limit (dashed).*

The highest 7-day mean of the year rises by 1.6 °C (90% range 1.55 to 1.65 °C), and the
number of days above 18 °C roughly doubles.

## Climate-model data

To use daily series from a climate model instead:

- **Correct their bias first.** Adjust air temperature and flow to the measured ones, or
  use the climate model only for the change, as here.
- **Predict directly with the series,** keeping your calibration's settings, as here.
- **Check the calendar.** Declare a 365-day calendar with `calendar: "noleap"`. Convert
  a 360-day calendar to real dates first. [User Guide
  §5](../../USER_GUIDE.md#5-preparing-your-own-data) has the details.
- **Use at least a year** if you can. The minimum is 30 days.

## What it means

- **This is not a forecast.** The probabilities hold for this change and this model,
  with the errors the model had in 2002–2009.
- **The ranges cover parameter uncertainty only.** They do not cover ways in which the
  river itself could respond differently in a warmer climate, through shading,
  groundwater, snowmelt or the timing of flows.
- **The day-to-day weather is still that of 2010–2012.** A warmer climate may also bring
  more or longer heatwaves, which a delta change does not include.
- **The correction of the peaks assumes** that the model's error in them stays the same
  in a warmer climate.
- **Stay near the calibrated conditions** (step 1). Flows outside the calibrated range
  give a warning.

## Next

That completes the main examples. For results that support a decision, work through the
checklist in [User Guide
§14](../../USER_GUIDE.md#14-checklist-for-results-that-support-a-decision). [Example
09](../09_integrator_stability/README.md) is a technical study of the solution methods.
