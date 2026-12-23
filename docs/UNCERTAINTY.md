# A plain-language guide to uncertainty in pyair2stream

A model that says "the water was 19.8 °C" has told you only half of what you need.
The other half is how far that could be from the truth. pyair2stream can tell you
that, and it can also test whether its own answer is trustworthy at your river.

This guide explains how, for water scientists who are not statisticians. It
covers what each result means, when to use it, how to read it and how to report
it. The settings are in the [User Guide](../USER_GUIDE.md) (§11–§13), the exact
calculations in [METHODS.md](METHODS.md), and the reasoning behind the
statistical choices in [ERROR_MODEL.md](ERROR_MODEL.md).

**Three rules cover most of what follows:**

> 1. Compute weekly means, yearly peaks and counts **in each simulation**, never
>    from the daily band. For the mean of a whole season or year, take the range from
>    the hidden years ([section 7](#7-weekly-means-yearly-peaks-days-above-a-limit)).
> 2. **Test** your ranges on years the model was not fitted to.
> 3. **Correct** yearly statistics, such as the summer peak, for the model's
>    average error in them.

**Contents**

1. [Which tool answers your question?](#1-which-tool-answers-your-question)
2. [Where uncertainty comes from](#2-where-uncertainty-comes-from)
3. [Words you will meet](#3-words-you-will-meet)
4. [How a range is made](#4-how-a-range-is-made)
5. [The model's errors: their size and how long they last](#5-the-models-errors-their-size-and-how-long-they-last)
6. [Daily ranges](#6-daily-ranges)
7. [Weekly means, yearly peaks, days above a limit](#7-weekly-means-yearly-peaks-days-above-a-limit)
8. [Testing on hidden years: cross-validation](#8-testing-on-hidden-years-cross-validation)
9. [Correcting yearly statistics](#9-correcting-yearly-statistics)
10. [Comparing two scenarios](#10-comparing-two-scenarios)
11. [How well are the parameters known?](#11-how-well-are-the-parameters-known)
12. [Is the model biased in some months?](#12-is-the-model-biased-in-some-months)
13. [90%, 95% or 99%?](#13-90-95-or-99)
14. [Common mistakes](#14-common-mistakes)
15. [Reporting a result](#15-reporting-a-result)

The examples below use the Mentue, a small Swiss river, unless they say otherwise.
"V" numbers refer to the checks in the [validation report](../validation/REPORT.md).

---

## 1. Which tool answers your question?

| Your question | What to use | Section |
|---|---|---|
| How far could a daily prediction be from the truth? | a daily 90% range | [6](#6-daily-ranges) |
| What range for a weekly mean, a yearly peak or a number of warm days? | the same quantity computed in 1,000 simulations | [7](#7-weekly-means-yearly-peaks-days-above-a-limit) |
| What range for the mean of a summer or a year? | the model's errors in hidden years | [7](#7-weekly-means-yearly-peaks-days-above-a-limit) |
| How likely is it that a limit was exceeded? | the share of simulations above it, corrected | [7](#7-weekly-means-yearly-peaks-days-above-a-limit), [9](#9-correcting-yearly-statistics) |
| What difference would less flow, or warmer air, make? | two paired simulations | [10](#10-comparing-two-scenarios) |
| Can I trust these ranges at my river? | cross-validation | [8](#8-testing-on-hidden-years-cross-validation) |
| My ranges are too narrow. What now? | a margin from cross-validation | [6](#widening-a-range-that-is-too-narrow) |
| How well do my data fix the parameters? | parameter ranges | [11](#11-how-well-are-the-parameters-known) |

There are two kinds of tool here. Some *make* a range: a `DE-MCMC` calibration
followed by a `FORWARD` prediction. Others *test* it: cross-validation. A result
you intend to rely on needs both.

## 2. Where uncertainty comes from

Even the best-fitting model is wrong by a few tenths of a degree on most days: on
the Mentue, by about 0.6 °C typically. There are two reasons:

- **The parameters are not known exactly.** They were fitted to a limited record,
  and other values would fit almost as well.
- **The model is a simplification, and measurements are imperfect.** One equation
  driven by air temperature and flow cannot represent shading, groundwater, a
  reservoir release or an exceptional heatwave.

For daily values, the second matters far more. In Figure 1, the uncertainty of the
parameters alone gives a band 0.45 °C wide. Adding the model's daily errors makes
it 2.1 °C wide, and it then contains the measurements.

![A summer predicted from earlier years: the dark band (parameters only) is narrow; the light band (parameters plus daily error) is about five times wider and contains the measurements.](figures/U02_sources.png)

*Figure 1. Summer 2011, predicted from a calibration on 2002–2009. Dark: a 90%
range from parameter uncertainty only. Light: with the model's daily errors. Dots:
measurements, which the prediction did not use.*

**What is not included.** Your input data are taken as exact, so errors in a
projected air temperature or an estimated flow are not part of the range. The
river is also assumed to behave as it did during calibration, with no new dam or
loss of shading. If either matters, examine it separately, for example by running
several versions of the inputs.

## 3. Words you will meet

| Word | Meaning |
|---|---|
| **Error** (residual) | simulated minus measured water temperature on a day; positive means the model is too warm |
| **Bias** | the average error. A model can have small errors overall and still be biased in summer. |
| **90% range** (interval, band) | a range that should contain the true value 9 times out of 10 |
| **Coverage** | how often a range really did contain the measured value. A trustworthy 90% range has a coverage close to 90%. |
| **Simulation, series** | one possible history of daily water temperature. A prediction consists of 1,000 of them (the "ensemble"). |
| **Hidden year** (held-out year) | a year kept out of the fitting, so that the model can be tested on it |
| **Chain** | the collection of parameter sets, found by `DE-MCMC`, that fit the data about equally well |
| **σ** (sigma) | the typical size of the model's daily error, in °C |
| **ρ** (rho) | how long errors last: 0 means each day's error is new; close to 1 means errors last for weeks |

## 4. How a range is made

![Seven boxes: calibrate, parameter uncertainty, error model, 1000 simulated series, your statistic, check, correct and report.](figures/U01_pipeline.png)

*Figure 2. From calibration to a reported probability.*

1. **Calibrate.** Find the parameters that fit the measurements best.
2. **Collect other good parameter sets.** Thousands of sets that also fit well are
   gathered by a guided random search called MCMC (Markov chain Monte Carlo).
   Sets that fit better are collected more often.
3. **Measure the model's errors:** how large they are and how long they last.
4. **Make 1,000 simulations.** Each uses one of the parameter sets and adds random
   errors like the real ones. Each is a plausible version of what happened.
5. **Compute your quantity in each simulation**, whether it is a daily value, a
   weekly mean or a yearly peak. The spread of the 1,000 answers is its
   uncertainty.
6. **Test it** by repeating the procedure on hidden years.
7. **Correct** yearly statistics for any bias the test found, **and report.**

Steps 1 to 3 are a `DE-MCMC` run, 4 is a `FORWARD` run, and 6 is a
cross-validation run. `pyair2stream.Model` does them with `calibrate()`,
`predict()` and `check()`.

## 5. The model's errors: their size and how long they last

Model errors come in runs. If the model is too warm today, it will probably be too
warm tomorrow. In Figure 3, the real errors (top) drift for days and weeks, quite
unlike random errors that are new every day (middle).

![Three panels: the real errors of one year form runs; independent random errors of the same size do not; AR(1) errors do.](figures/U03_errors_persist.png)

*Figure 3. Top: the model's real errors in 2006. Middle: random errors of the same
size, new every day. Bottom: errors that persist, as pyair2stream simulates them.*

This matters as soon as your question covers more than one day. Errors that are
new each day cancel out in a weekly mean, but errors that last do not. A method
that ignores persistence gives ranges for weekly means that are far too narrow: on
the Swiss rivers, its "90%" ranges contained only 39–59% of the measured values
(V5).

pyair2stream therefore simulates errors that persist. It measures their size (σ)
and persistence (ρ) from the calibration. By default it measures persistence from
one week to the next (`rho_timescale: "weekly"`), which captures the slow drifts
as well as the day-to-day part. **Keep this default.** The
[technical note](ERROR_MODEL.md) explains the choice, the evidence and the
alternatives.

**You need daily measurements for this.** Persistence can only be measured from
days in a row. With readings every other day or once a week, the program warns you
(`Falling back to rho=0.0`) and `summary.md` marks ρ as "not measured". Ranges for
the parameters and for anything longer than a day are then too narrow. Say so if
you use them.

## 6. Daily ranges

A daily 90% range is a band that should contain the measured temperature on 9 days
out of 10. Use it to show how uncertain a daily prediction is, or to fill gaps in
a record honestly. Do not use it for anything that spans several days
([section 7](#7-weekly-means-yearly-peaks-days-above-a-limit)).

**Judging it.** The run reports the band's coverage: the share of measured days
inside it. For the calibration years this is close to 90% almost automatically,
because the error size was measured there. The coverage that counts is the one in
years the model was *not* fitted to.

**What to expect.** In later years, 90% ranges contained:

| Rivers | Days | 30-day means |
|---|---|---|
| 3 Swiss rivers (V5, V19) | 87.8% | 89.9% |
| 23 rivers in British Columbia (V18) | 86.9% | 84.8% |
| 30 rivers in the north-eastern United States (V20) | 90.8% | 90.7% |

So ranges for new years are close to what they claim, but often a little too
narrow, because the model's errors tend to be slightly larger in years it has not
seen. Single rivers vary more than these averages. This is why you should test
your own.

### Widening a range that is too narrow

If cross-validation shows that your ranges contain too few measurements, you can
widen them by a **margin**. The idea is simple. Look at how far the measurements of
the hidden years fell outside their range, find the distance that would have been
enough for 90% of them, and add it to both edges. (Statisticians call this
*conformal prediction*.) If the ranges were already right, the margin is close to
zero.

| 90% ranges in later years | Days, without → with margin | 30-day means, without → with margin |
|---|---|---|
| 3 Swiss rivers (V19) | 87.8% → 88.9% | 89.9% → 89.8% |
| 23 rivers in British Columbia (V19) | 86.9% → 90.7% | 84.8% → 92.1% |
| 30 rivers in the north-eastern United States (V20) | 90.8% → 91.9% | 90.7% → 93.0% |

The United States test is the strongest evidence. The method was fixed, and the
pass criteria written down, before any model was run on those rivers.

Keep in mind:

- The margin assumes that future misses will be like those in the hidden years. It
  needs at least 3 hidden years, and with fewer than about 5 it is uncertain.
- The same margin applies all year. Check the season you care about.
- Report `inside_after` from `cv_conformal_margins.csv`. It tests the widened
  range on each hidden year, using a margin from the other years only.
- It does not apply to yearly statistics (use [section 9](#9-correcting-yearly-statistics))
  or to differences between scenarios.

[Example 02](../examples/02_uncertainty/README.md) shows both the range and the
margin.

## 7. Weekly means, yearly peaks, days above a limit

**Compute the quantity in each simulation first, then look at the spread.** The
daily band cannot give you these answers, because it treats each day on its own.

![Left: three simulated series wander inside the daily band. Right: the number of days above 18 °C in 2011, counted in each series, has a 90% range of 13 to 26 days; counting the days on which the band's lower or upper edge is above 18 °C would give 9 and 33.](figures/U06_band_vs_statistic.png)

*Figure 4. How many days were above 18 °C in 2011? Counted in each simulation, the
90% range is 13 to 26 days, and 21 were measured. Counting the days on which the
band's edges are above 18 °C gives 9 and 33, a much wider range that has no stated
probability.*

No real year sits at the upper edge of the band every day. Simulations behave like
real years; the band's edges do not.

The **probability that a limit was exceeded** is the share of simulations in which
it was. If the highest weekly mean is above 20 °C in 350 of 1,000 simulations, the
probability is 0.35. Two things to remember:

- **It is a probability, not a verdict.** A value near 0.5 means the model cannot
  tell, and that is a legitimate finding.
- **It has a small sampling error** of about ±0.03 with 1,000 simulations. If the
  answer is close to a threshold that matters, use more (`n_samples`).

**The mean of a whole season or year needs one more step.** Whole years can run warmer or
colder than the model, for reasons it does not see. The simulations hardly allow for this,
because their errors fade within weeks. Ranges for a mean over more than about a month are
therefore too narrow if you take them from the simulations. Use what the hidden years show
instead: how far off the model's summer (or yearly) means were in years it was not fitted
to. `scenario.correct_mean` turns those errors into a range for a new year.

| 90% ranges contained the measured mean | Summer, as simulated | Summer, from hidden years | Year, as simulated | Year, from hidden years |
|---|---|---|---|---|
| in hidden years | 79% | 90% | 74% | 90% |
| in later years | 87% | 96% | 84% | 96% |

*Over 50 rivers in three regions ([V21](../validation/REPORT.md#v21)). "Summer" is the four
warmest months.*

The range from the hidden years is wider, typically 1.4 °C instead of 0.8 °C for a yearly
mean. It assumes that new years are off by about as much as the hidden ones were. That
holds only for so long: on 77 other Swiss rivers, such ranges held in 89–90% of hidden
years but 84–85% of later ones, and less often the more years had passed since the
calibration ([report](../validation/reports/CAMELS_CH_LATER_YEARS.md)).

The [User Guide](../USER_GUIDE.md#weekly-means-yearly-peaks-and-counts-of-days)
has the code. If your standard defines its statistic differently, for example with
fixed weeks or a season, compute it that way in each simulation.

## 8. Testing on hidden years: cross-validation

A model always fits the years it was fitted to. What matters is how it does in
other years. Cross-validation answers this with the data you already have. It hides
one year's water temperatures, fits the model to the rest, predicts the hidden
year, and repeats for every year.

The hidden year's air temperature and flow are not hidden, because any real
prediction would have them too. The model never sees the temperatures it is asked
to predict. Hiding the inputs as well makes no practical difference (V12).

**How to read the results**

| Question | Look at |
|---|---|
| How large are errors in new years? | `cv_error_by_fold.png` |
| Do the ranges contain what they should? | `cv_interval_coverage.csv`: at 90%, about 90% of hidden days should be inside |
| Do the ranges for yearly peaks hold? Is there a bias? | `cv_yearly_statistics_summary.csv` |

**Allow for luck.** A few years cannot test a range precisely. Even a perfect 90%
range will not contain exactly 9 of every 10 years, just as ten coin tosses rarely
give exactly five heads. With 10 hidden years, anything from 7 to 10 inside is
consistent with a correct 90% range (Figure 5). The summary file gives this
expected range for your number of years. With fewer than about 5 hidden years, the
test says little.

![Two bar charts of the chance of k years inside a correct 90% range: for 10 years, 7 to 10 are expected; for 48 years, 39 to 47.](figures/U09_chance.png)

*Figure 5. How many years a correct 90% range contains by chance alone.*

**Limits.** Cross-validation uses measured air temperature and flow. Predictions
from climate projections or another station's data carry those errors as well. It
also uses later years to predict earlier ones, so it cannot show that a river is slowly
drifting away from the model. On 77 Swiss rivers the number of warm days was on average 4
higher than predicted in hidden years, but 14 higher in later years. For predictions of the
future, test the model on your most recent years too, and recalibrate as new years arrive
([User Guide](../USER_GUIDE.md#predict-only-a-few-years-beyond-the-calibration)).

## 9. Correcting yearly statistics

The model is fitted to the whole year, and it can be consistently too warm or too
cool on the few hottest days. On the Mentue, version 8 puts the yearly peak
0.6–0.8 °C too high (Figure 6). A 90% range cannot fix this, because it is centred
in the wrong place.

![Mean deviation of the yearly peak, with 95% intervals, for three rivers and two model versions; several intervals exclude zero, in both directions.](figures/U10_bias_at_peaks.png)

*Figure 6. The model's average error in the yearly peak, in hidden years (measured
minus predicted). Orange: errors too consistent to be chance.*

The remedy uses cross-validation:

1. In each hidden year, compare the measured statistic with the predicted one.
2. Average those differences.
3. Shift every simulated value by that average. Because an average of a few years is
   itself uncertain, the shift includes a random allowance for that.

**Figure 7 shows the effect.** In eight hidden years, the measured highest weekly
mean was on average 0.65 °C below the prediction. After the correction, the
probability that 2011 exceeded 20 °C falls from 0.77 to 0.35. The measured value
was 19.8 °C.

![Left: deviations of eight held-out years, mean -0.65 °C with its 95% interval. Right: the 2011 highest 7-day mean before and after correction; the probability of exceeding 20 °C falls from 0.77 to 0.35; the measured value was 19.8 °C.](figures/U11_correction.png)

*Figure 7. Left: the differences in the eight hidden years. Right: the prediction for
2011 before and after the correction.*

**Does it work?** Over 48 hidden years on three Swiss rivers, uncorrected 90%
ranges for yearly statistics contained the measured value in 73–92% of years, and
corrected ones in 85–94% (V11). It worked less well in British Columbia, where
corrected 90% ranges contained the highest daily mean in 81% of years and the
number of warm days in 76% (V18). On 77 more Swiss rivers they contained the yearly peaks
in 88–91% of years, hidden or later, but the number of warm days in only 85% of hidden and
76% of later years ([report](../validation/reports/CAMELS_CH_DAY_COUNTS.md)). Treat counts
of warm days with the most caution: near the threshold, a few tenths of a degree change the
count by many days.

**Always apply the correction to yearly statistics**, not only when the bias looks
large. Deciding after seeing the result would let the result choose the method. Use
the same definition, threshold and season in the test as in your question. The
correction assumes that the bias is the same in the years you predict as in the
hidden years.

## 10. Comparing two scenarios

Suppose you ask how much warmer a river would be with 30% less flow. Each scenario
alone has a wide range, and the two overlap almost completely (Figure 8, left). But
most of that width is shared: a parameter set that makes the river warm in one
scenario makes it warm in the other.

So **pair** the runs. Simulation 1 of both scenarios uses the same parameters and
the same errors, and so does simulation 2, and so on. Subtract them pair by pair,
and what they share cancels. What remains is the uncertainty of the *change*.

![Left: the June-August mean under both scenarios, two overlapping wide histograms. Right: the paired difference is +0.00 to +0.05 °C; an unpaired difference would be -0.52 to +0.59 °C.](figures/U12_paired.png)

*Figure 8. Left: the mean of June to August 2011 in both scenarios. Right: the change.
Paired, it is 0.00 to +0.05 °C. Without pairing it would be −0.52 to +0.59 °C, and you
could not tell warming from cooling.*

It is like testing a diet: weigh the same people before and after, rather than two
different groups.

`Model.predict(..., paired_with=...)` sets this up
([example 04](../examples/04_scenario/README.md)). The range covers only the
uncertainty of the parameters. It does not cover the possibility that the model
responds to flow in the wrong way, so compare model versions, and be careful with
flows outside those seen in calibration.

## 11. How well are the parameters known?

`parameter_significance_*.csv` gives a range for each parameter. In tests with
known parameters, the 90% ranges contained the true values 93–98% of the time (V4),
so they err slightly on the cautious side.

**Do not interpret single parameters too literally.** Several parameters trade off:
raising `a2` can be offset by raising `a3`, with almost the same fit (Figure 9).
Hydrologists call this equifinality. It has two consequences:

- Rely on the model's predictions, which take the trade-offs into account, rather
  than on single parameter values.
- Do not combine the ends of several ranges. A high `a2` with a low `a3` does not
  fit the data.

![Left: a2 and a3 from the chain lie along a narrow diagonal (correlation 0.99). Right: the histogram of a7 with its 90% interval 0.590 to 0.613.](figures/U13_parameters.png)

*Figure 9. Left: `a2` and `a3` trade off; every point fits about equally well.
Right: the seasonal timing `a7` is known precisely.*

**Has the search finished?** The random search must run long enough to explore all
the good parameter sets. The program checks this with standard diagnostics and says
"MCMC converged". If it does not converge, it stops with an error. That usually
means the data cannot fix all the parameters, so try a simpler model version.

**Is a parameter needed?** The column `Significantly_Diff_From_Zero` says whether
its 95% range excludes zero. It is left blank where the question makes no sense,
such as for the seasonal timing `a7`, or where the parameter's bounds do not allow
both signs. To ask whether your river needs the *seasonal term*, compare version 5
with version 3 by cross-validation.

**Two other results are easy to misread:**

- Cross-validation also gives parameter ranges (the `jackknife` rows of
  `cv_results.csv`). They are a useful second opinion. If they disagree strongly
  with the `DE-MCMC` ranges, the parameter is poorly known. The row `std` is *not* an
  uncertainty and is far too small.
- The sensitivity analysis shows how strongly the simulation reacts to each
  parameter, not how well the parameter is known.

## 12. Is the model biased in some months?

A model can score well over the year and still be too warm in summer and too cool in
spring. If your limit applies in summer, the summer error matters more than the
yearly score.

`bias_by_month_*.png` shows the average error in each month with a 95% interval,
and `cv_bias_by_month.png` does the same for hidden years. If a month's interval
does not include zero, the model is consistently off in that month. Try another
model version. On the Rhône, for example, version 5 ignores flow and was too warm
every summer. If a bias remains, report it. A model that is too warm overstates the
chance that a warm-water limit was exceeded.

## 13. 90%, 95% or 99%?

A 90% range should miss the truth 1 time in 10, a 95% range 1 in 20, and a 99% range
1 in 100. The higher the level, the more it depends on rare, large errors, which are
the hardest to describe. This is how often ranges for days really held in later years:

| Rivers | 80% | 90% | 95% | 99% |
|---|---|---|---|---|
| Swiss rivers, lowest to highest (V5) | 75–80% | 85–90% | 91–95% | 95–99.5% |
| British Columbia (V18) | 76.7% | 86.9% | 92.0% | 97.0% |
| the same, widened by the margins (V19) | 80.3% | 90.7% | 95.6% | 98.9% |
| North-eastern United States (V20) | 83.0% | 90.8% | 94.5% | 97.7% |
| the same, widened by the margins (V20) | 83.5% | 91.9% | 95.8% | 98.8% |

- **90%** (the default) is a sound choice.
- **95%** is reasonable if you check it at your site and widen it if necessary.
- **99%** is not advisable. Without the margins, these ranges missed two to three
  times as many days as they should, or more.

Choose the level *before* you look at the results. It does not affect the
probability that a limit was exceeded, which is always computed from all the
simulations.

## 14. Common mistakes

| Mistake | Instead |
|---|---|
| Reading a weekly mean, yearly peak or day count off the daily band | Compute it in each simulation ([section 7](#7-weekly-means-yearly-peaks-days-above-a-limit)) |
| Taking the range of a summer or yearly mean from the simulations | Take it from the hidden years ([section 7](#7-weekly-means-yearly-peaks-days-above-a-limit)) |
| Quoting the coverage in the calibration years as evidence | Quote the coverage in hidden or later years ([section 6](#6-daily-ranges)) |
| Reporting an uncorrected probability for a yearly peak | Test and correct it ([section 9](#9-correcting-yearly-statistics)) |
| Correcting only when the bias looks large | Always correct yearly statistics |
| Calling 8 of 10 years inside a 90% range a failure | Compare with what chance allows ([section 8](#8-testing-on-hidden-years-cross-validation)) |
| Subtracting two scenarios that were not paired | Pair them ([section 10](#10-comparing-two-scenarios)) |
| Recalculating the mean discharge from a scenario's flows | Keep the calibration's `Qmedia`; otherwise the change cancels out |
| Testing a range only on days when the limit was exceeded | Those days were picked partly because the model was too cool, so the range will look worse than it is. Test on the days *predicted* to be hottest. |
| Setting `noise_model: "iid"` for weekly quantities | Keep the default ([section 5](#5-the-models-errors-their-size-and-how-long-they-last)) |
| Combining the ends of several parameter ranges | Use the predictions ([section 11](#11-how-well-are-the-parameters-known)) |
| Using results from a run that did not converge | Try a simpler version or more steps |

## 15. Reporting a result

Reviewers, regulators and courts tend to ask the same questions about a model
result. Here is what you can answer.

| They ask | You can answer |
|---|---|
| Has the method been tested? | Yes. A [validation suite](../validation/README.md) of 21 checks covers the software and its ranges on real rivers in three regions. Failures are reported. |
| How often is it wrong? | The coverage of its ranges is known for those rivers ([section 13](#13-90-95-or-99)), and for yours through cross-validation. |
| Is it based on accepted methods? | Mostly. Each part has a published basis. Three approximations are pyair2stream's own: how persistence is measured, how it enters the parameter ranges, and the correction of yearly statistics. They are [documented](ERROR_MODEL.md) and tested. |
| Can it be repeated? | Yes, exactly, given the settings file with `random_seed`, the input files and the software version. |

### What to state

- the calibration years, the model version, and how the model was tested;
- the result as a probability or a range, not as yes or no;
- the coverage at the level you report, in years not used for calibration;
- for a yearly statistic, both the corrected and the uncorrected value;
- the limits that apply: daily means only, inputs taken as exact, and a river
  assumed to behave as it did during calibration.

### An example

> The model (pyair2stream 0.6.0, version 8, random seed 42) was calibrated on
> 2002–2009 and tested by leave-one-year-out cross-validation (8 years). It gives a
> probability of 0.35 that the highest 7-day mean water temperature in 2011 exceeded
> 20 °C; the 90% range for that statistic is 18.8–20.7 °C. This allows for the
> model's average error in the statistic in the test years (−0.65 °C, 95% interval
> −1.05 to −0.26 °C). Without that correction, the probability would be 0.77.

[Example 03](../examples/03_compliance/README.md) shows every step behind this
statement. Before you submit a result, go through the
[checklist in the User Guide](../USER_GUIDE.md#14-checklist-for-results-that-support-a-decision).

### Further reading

The published methods behind each part are listed in
[METHODS.md §18](METHODS.md#18-references). Good starting points are Klemeš (1986) on
testing hydrological models on independent periods, Beven (2006) on why many
parameter sets fit equally well, Wilks (2011) on probability forecasts, and Jakeman
et al. (2006) and US EPA (2009) on good practice with environmental models.
