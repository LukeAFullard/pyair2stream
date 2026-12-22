# 03 Compliance: was a temperature limit exceeded?

**Question:** suppose water temperature had not been measured in 2010–2012. From air
temperature and flow alone, how likely is it that the Mentue's highest 7-day mean went
above 20 °C in each year? And on how many days was it above 18 °C?

**Answer:**

| Year | Probability that the 7-day mean exceeded 20 °C | What was measured |
|---|---|---|
| 2010 | 0.54 | 21.0 °C, exceeded |
| 2011 | 0.35 | 19.8 °C, not exceeded |
| 2012 | 0.15 | 19.6 °C, not exceeded |

**The main lesson:** the model puts this river's summer peaks 0.65 °C too high. Without
testing for that and correcting it, the probabilities would have been 0.92, 0.77 and
0.53, and 2011 would have looked like a likely exceedance.

The limits are only examples. The measurements for 2010–2012 are used only at the end,
to check the answer.

## How it works

1. **Calibrate with uncertainty** on 2002–2009, as in [example
   02](../02_uncertainty/README.md).
2. **Simulate 2010–2012 1,000 times,** and keep every simulation. In each one, compute
   the highest 7-day mean of each year. You cannot read this off the daily range
   ([why](../../docs/UNCERTAINTY.md#7-weekly-means-yearly-peaks-days-above-a-limit)).
3. **Test the same statistic on hidden years.** Cross-validation hides each of 2002–2009
   in turn and predicts it from the others. This shows whether the model is consistently
   wrong about yearly peaks.
4. **Correct** each simulated peak by the average error found in step 3. The probability
   is then the share of simulations above the limit.

The correction is always applied, whatever the test finds, so that the result cannot
influence the method.

## Run it

```bash
python examples/03_compliance/run.py
```

This takes about four minutes, from the repository's top folder. The runs are three
calls:

```python
import pyair2stream

m = pyair2stream.Model("examples/03_compliance/settings.yaml")
m.calibrate()                                                              # step 1
m.predict("data/switzerland/MAH_2369_validation.csv", name="prediction")   # step 2
m.check()                                                                  # step 3
```

[`settings.yaml`](settings.yaml) gives the check the same 18 °C threshold as the
question (`cross_validation`). The analysis is a few more lines:

```python
import pandas as pd
from pyair2stream import scenario

ens, dates = m.ensemble("prediction")                           # the 1,000 series, and their dates
stats = scenario.year_statistics(ens, dates, threshold=18)     # each year's statistics, in every simulation
peak = stats[2010]["highest 7-day mean"]                        # one value per simulation

check = pd.read_csv("examples/03_compliance/output/check/cv_yearly_statistics.csv")
dev = check[check.statistic == "highest 7-day mean"].deviation  # measured minus predicted, per hidden year
peak_c = scenario.correct_statistic(peak, dev, seed=2010)       # corrected; seed makes it repeatable
p_exceeded = (peak_c > 20).mean()                               # share of simulations above the limit: 0.54
```

and the figures come from `pyair2stream.plots`:

```python
from pyair2stream import plots

ax = plots.prediction_range(ens, dates, window=7, limit=20)   # the 7-day mean in every simulation
ax = plots.yearly_statistic({"uncorrected": {2010: peak}, "corrected": {2010: peak_c}}, limit=20)
ax.figure.savefig("peak_7day_mean.png", dpi=150, bbox_inches="tight")
```

## Results

### The test on hidden years

In the eight hidden years, the measured peaks were lower than predicted:

| Statistic | Average error (measured minus predicted) | 95% interval | Biased? |
|---|---|---|---|
| highest 7-day mean | −0.65 °C | −1.05 to −0.26 °C | yes |
| highest daily mean | −0.75 °C | −1.10 to −0.40 °C | yes |
| days above 18 °C | −0.3 days | −5.5 to +5.0 days | no sign of it |

The uncorrected 90% ranges for both peaks contained the measured value in only 6 of the
8 years.

### The answer

| Year | P(7-day mean > 20 °C), corrected | uncorrected | Highest 7-day mean, corrected 90% range | Measured | Days above 18 °C, corrected: median (90% range) | Measured |
|---|---|---|---|---|---|---|
| 2010 | 0.54 | 0.92 | 19.2 to 21.0 °C | 21.0 °C | 30 (23 to 37) | 30 |
| 2011 | 0.35 | 0.77 | 18.8 to 20.7 °C | 19.8 °C | 18 (11 to 27) | 21 |
| 2012 | 0.15 | 0.53 | 18.5 to 20.3 °C | 19.6 °C | 24 (15 to 34) | 22 |

![The 7-day mean water temperature in the 1,000 simulations, the measurements and the limit](figures/prediction_7day_mean.png)

*The 7-day mean in 2010–2012: median (line) and 90% range (band) of the simulations, not
corrected. Dots: measured. Dashed: the 20 °C limit.*

![Each year's highest 7-day mean, corrected and not, against the limit](figures/peak_7day_mean.png)

*Each year's highest 7-day mean: median (marker) and 90% range (bar), not corrected
(grey circles) and corrected (blue squares). Black dash: measured. The number above each
bar is the probability that the limit was exceeded.*

- All measured values lie inside the corrected 90% ranges.
- The corrected probabilities match what happened better. The Brier score, which is the
  mean squared difference between probability and outcome, is 0.12 with the correction
  and 0.29 without (lower is better).
- The peak of 2010 is near the top of its range, because the model's bias was smaller in
  2010–2012 than in 2002–2009.

## What it means

- **A probability of 0.54 is not a verdict.** It says that the model cannot tell, and
  which way it leans. Report the probability and the range, together with the test. The
  uncertainty guide has [example
  wording](../../docs/UNCERTAINTY.md#15-reporting-a-result).
- **The correction assumes** that the model's average error in the peak is the same in
  the predicted years as in the hidden ones. With 8 years that average is uncertain, and
  the corrected range allows for this. On three Swiss rivers, corrected 90% ranges held
  in 85–94% of 48 hidden years, and uncorrected ones in 73–92%
  ([V11](../../validation/REPORT.md#v11)).
- **Daily means only.** This cannot assess a limit on daily maximum temperature.
- **Use your standard's own definition.** Here a 7-day mean is the average of a day and
  the six before it, within the calendar year. Your standard may use fixed weeks or a
  season. Use the same definition in the test.
- **Keep the default error settings.** `noise_model: "iid"` or `rho_timescale: "daily"`
  make ranges for weekly means and yearly peaks too narrow, and `likelihood: "exact"`
  makes the simulations slightly cooler ([why](../../docs/ERROR_MODEL.md)).
- **Errors in the air temperature and flow data are not included.**

## Next

[Example 04](../04_scenario/README.md) compares two situations, such as a river with and
without an abstraction.
