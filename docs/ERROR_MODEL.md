# The statistical choices behind the uncertainty estimates

**Who this is for.** Statisticians, reviewers, and anyone who has to defend the method.
It gives the reasons for pyair2stream's defaults, the evidence for them, the
alternatives that were considered, and the known weaknesses. **You do not need it to use
the software**: read the [uncertainty guide](UNCERTAINTY.md) instead.
[METHODS.md](METHODS.md) lists the exact calculation steps.

"V" numbers refer to the checks in the [validation report](../validation/REPORT.md).

**Contents**

1. [Summary](#1-summary)
2. [Error persistence: the problem](#2-error-persistence-the-problem)
3. [How ρ is estimated](#3-how-ρ-is-estimated)
4. [Why the weekly scale: predictions](#4-why-the-weekly-scale-predictions)
5. [Why the weekly scale: parameters](#5-why-the-weekly-scale-parameters)
6. [The evidence](#6-the-evidence)
7. [The choice of likelihood](#7-the-choice-of-likelihood)
8. [One error size all year](#8-one-error-size-all-year)
9. [The design of the cross-validation](#9-the-design-of-the-cross-validation)
10. [When the conformal margins are valid](#10-when-the-conformal-margins-are-valid)
11. [Criticisms and alternatives](#11-criticisms-and-alternatives)
12. [What each part rests on](#12-what-each-part-rests-on)

---

## 1. Summary

| Choice | Default | Reason |
|---|---|---|
| Error model | AR(1) errors, normal, constant size σ | the simplest model in which errors persist |
| Persistence ρ | measured from week to week (`rho_timescale: "weekly"`) | keeps the slow part of real errors, on which multi-day quantities depend |
| Likelihood | least squares with an effective number of independent days | stays centred on the best fit; its parameter intervals held in tests |
| Size of errors | the same all year | a seasonal size did not give better intervals |
| Test | leave-one-year-out, with the year's inputs kept | the standard design; hiding the inputs changed nothing |
| Yearly statistics | always corrected for bias found in held-out years | the model can be biased at the peaks |

Three of these are **pyair2stream's own approximations**, rather than published methods
under those names: the weekly ρ, its use in the least-squares likelihood, and the
correction of yearly statistics. Each is built from published parts ([section
12](#12-what-each-part-rests-on)) and tested in the validation suite.

## 2. Error persistence: the problem

The error model is a first-order autoregressive (AR(1)) process: each day's error is ρ
times the previous day's, plus something new. Its correlation therefore falls by the
same factor, ρ, every day.

Real model errors have **two memories** (Figure 1):

- a *fast* part that fades within a day or two, such as a single day's weather that the
  model misses;
- a *slow* part that lasts for weeks, such as a summer in which the model runs slightly
  warm throughout.

![The correlation of the real errors falls quickly over the first days, then slowly over weeks; the daily-rho curve follows the first days only; the weekly-rho curve lies above the real one for ten days and below it after.](figures/U04_autocorrelation.png)

*Figure 1. The correlation of the Mentue's errors with those k days later. ρ from
consecutive days (orange) follows only the fast part. ρ from consecutive weeks (blue,
the default) lies above the real correlation for about ten days, and below it after.*

A single ρ cannot reproduce both, so it has to be chosen for the quantities it will be
used for. Those are mostly aggregates: 7-day means, runs of warm days, yearly peaks,
counts of days above a threshold, and the information content of a long record. For an
aggregate, what matters is how errors average out (Figure 2).

![Typical error of an average over 1 to 90 days: real errors decline slowly; independent errors decline fast; the weekly-rho curve is slightly above the real one up to a month and close to it at one to two months; the daily-rho curve falls below it beyond a week.](figures/U05_averaging.png)

*Figure 2. The typical error of an average over 1 to 90 days on the Mentue. Independent
errors (dashed) average out quickly; real errors (black) do not.*

## 3. How ρ is estimated

![Top: eight weeks of daily errors, with the mean error of each 7-day window. Bottom: the daily estimate correlates consecutive days (0.70); the weekly estimate correlates consecutive 7-day means (0.52) and converts that to rho = 0.86; the default is the larger, 0.86.](figures/U15_rho_how.png)

*Figure 3. The two estimates on the Mentue (version 8).*

Let eₜ be the error (simulated − measured) on scored day t at the best fit, within one
continuous segment, with the warm-up year excluded.

- **Daily estimate, ρ₁.** The Pearson correlation of (eₜ₋₁, eₜ) over all pairs of
  consecutive scored days, clipped to [0, 0.99]. With fewer than 30 pairs, ρ₁ = 0, with
  a warning.
- **Weekly estimate, ρ₇.** For every start day s for which days s … s + 13 are all
  scored, take the mean error over the first 7 days and over the next 7. Let r₇ be the
  Pearson correlation of these pairs over all s. Then ρ₇ solves g₇(ρ) = r₇, where

  `g_m(ρ) = Σ_{d=1}^{2m−1} (m − |d − m|) ρ^d / [m + 2 Σ_{k=1}^{m−1} (m − k) ρ^k]`

  is the correlation between the means of two adjacent m-day blocks of a stationary
  AR(1) process.
- **Default** (`rho_timescale: "weekly"`): ρ = max(ρ₁, ρ₇). With `"daily"`, ρ = ρ₁.

*Where g_m comes from.* The numerator is the covariance of the two block sums divided by
the variance of one day: there are m − |d − m| pairs of days that are d apart across the
two blocks. The denominator is the variance of one block sum, scaled the same way. g_m
is continuous and strictly increasing on [0, 1), with g_m(0) = 0 and g_m → 1 as ρ → 1,
so the solution is unique. It is found by Brent's method.

*Details.* Every start day is used, so the pairs overlap and the result does not depend
on the day the weeks start. If r₇ ≤ 0, ρ₇ = 0. If r₇ ≥ g₇(0.99) = 0.954, ρ₇ = 0.99, and
a warning says that such long persistence usually means a systematic error. With fewer
than 140 pairs (about 21 complete weeks), ρ₇ is not computed and ρ₁ is used, with a
warning.

*What kind of estimate it is.* ρ₇ is a moment estimate. It gives the AR(1) that
reproduces one property of the real errors: how strongly their 7-day means are related
from one week to the next. It is not a maximum-likelihood estimate, and it does not
claim that the errors are AR(1). If they are, ρ₁ and ρ₇ estimate the same number (in V4,
0.69 with the daily and 0.70 with the default rule, on data made with 0.70).

*Precision.* g₇(0.3) = 0.05, g₇(0.5) = 0.12, g₇(0.7) = 0.26 and g₇(0.86) = 0.52. The
curve is steep at high ρ, so ρ₇ is not sensitive to sampling error there: on the Mentue,
r₇ = 0.52 ± 0.05 gives ρ₇ = 0.86 ± 0.02.

![Left: the curve that converts the correlation of consecutive 7-day means into rho, with the daily rho of 0.70 implying 0.25 and the measured 0.52 giving 0.86. Right: for six river and version cases, the measured correlation of consecutive 7-day mean errors (0.52 to 0.81) against what the daily rho implies (0.25 to 0.51).](figures/U16_rho_conversion.png)

*Figure 4. Left: the conversion g₇. Right: on three Swiss rivers, versions 5 and 8, the
errors of consecutive weeks correlate 0.52–0.81, about twice what the daily ρ implies
(0.25–0.51). That gap is the slow part. It gives ρ₇ = 0.86–0.95, against ρ₁ =
0.70–0.86.*

**Why the larger of the two?** Errors are never less persistent than consecutive days
show. When errors are only weakly correlated, r₇ is small and imprecise, because g₇ is
flat near zero, and ρ₁ then sets a floor. For AR(1) errors, taking the larger changes
nothing (V4, V9).

**Where ρ is used**

| Use | How |
|---|---|
| Likelihood | sets the effective number of independent days, and so the width of the parameter intervals ([METHODS §12](METHODS.md#12-parameter-and-prediction-uncertainty-de-mcmc)) |
| Simulated errors (DE-MCMC band, `FORWARD` runs) | eₜ = ρ eₜ₋₁ + σ √(1 − ρ²) zₜ, with zₜ standard normal, started from its stationary distribution in each segment |
| Cross-validation checks | each fold uses its own σ and ρ |

## 4. Why the weekly scale: predictions

The variance of the mean of m consecutive errors depends on every correlation up to lag
m (Bayley and Hammersley, 1946):

  `Var(ē_m) = σ²/m · [1 + 2 Σ_{k=1}^{m−1} (1 − k/m) r_k]`

With ρ from consecutive days, an AR(1)'s correlation dies out within two weeks (0.70¹⁴ ≈
0.007). The slow part of the real errors does not (Figure 5).

![Three panels over two years: real errors with their 30-day mean; AR(1) errors with the daily rho, whose 30-day mean stays close to zero; AR(1) errors with the weekly rho, whose 30-day mean drifts like the real one.](figures/U17_rho_series.png)

*Figure 5. The same daily error size with different persistence (Mentue). The typical
error of a 30-day mean is 0.34 °C for the real errors, 0.26 °C with the daily ρ and 0.37
°C with the weekly ρ.*

The table compares four ways to choose a single ρ. It gives the typical error of an
average that each implies, divided by the real one. A value of 1 is right, below 1 means
ranges that are too narrow. The ranges are over six cases: three rivers, versions 5 and
8.

| Averaging period | from consecutive days ("daily") | matching the variance of 7-day means | from consecutive weeks ("weekly", default) | from consecutive 30-day means |
|---|---|---|---|---|
| ρ itself | 0.70–0.86 | 0.73–0.88 | 0.86–0.95 | 0.94–0.96 |
| 1 day | 1.00 | 1.00 | 1.00 | 1.00 |
| 7 days | 0.94–0.98 | 1.00 | 1.09–1.17 | 1.09–1.26 |
| 14 days | 0.84–0.90 | 0.90–0.94 | 1.08–1.17 | 1.09–1.38 |
| 30 days | 0.70–0.77 | 0.75–0.81 | 1.02–1.11 | 1.07–1.46 |
| 60 days | 0.61–0.68 | 0.65–0.73 | 0.94–1.07 | 1.07–1.46 |
| 90 days | 0.58–0.70 | 0.62–0.76 | 0.91–1.15 | 1.16–1.42 |

![For averages over 1 to 90 days, the typical error each single-rho choice gives, divided by the real one, on six river and version cases: month-to-month persistence too wide; weekly closest to 1; matching the size of a 7-day mean and the daily rho too narrow beyond two weeks.](figures/U19_rho_scales.png)

*Figure 6. The same comparison. Bands: the six cases. Lines: their median.*

- The daily ρ is about right for a single 7-day mean but understates the variance of 30-
  to 90-day means by a factor of 1.7 to 3.
- The weekly ρ is the only one of the four that stays within about 20% of the real
  errors from 1 to 90 days. Its cost is that ranges for 7- to 14-day means are 8–17%
  wider than needed.
- Matching the *variance* of a 7-day mean gets that one quantity right, but not how
  weeks hang together, on which yearly peaks, counts and monthly means depend.
- Matching a month makes everything shorter too wide.

A week is also practical. It is the shortest scale at which the slow part dominates, a
few years of data give thousands of overlapping pairs, and many temperature standards
are set on 7-day means. Noise models that understate slow variability are known to give
intervals that are too narrow (Poppick et al., 2017), and ignoring error persistence
understates the uncertainty of aggregated quantities (Evin et al., 2014; McInerney et
al., 2020).

## 5. Why the weekly scale: parameters

Persistent errors also carry less information. For consecutive days, n measured days
count as about n(1 − ρ)/(1 + ρ) independent ones. With the default ρ, the Mentue's 2,907
days count as about 220 instead of about 520 with the daily ρ. On the three Swiss rivers
this makes the parameter intervals 1.5–1.8 times wider than the daily ρ would.

![Independent days per day measured fall from 1 at rho 0 towards 0 as rho approaches 1; at rho 0.86, 2907 days count as 221.](figures/U14_effective_n.png)

*Figure 7. The effective number of independent days.*

Strictly, each parameter needs its own allowance. With correlated errors, the sampling
covariance of least-squares estimates is the "sandwich" σ²(JᵀJ)⁻¹ JᵀRJ (JᵀJ)⁻¹, where R
is the correlation matrix of the errors and J the sensitivity of the simulated
temperature to each parameter on each day. A parameter's variance then needs to be
widened by about 1 + 2·Σ_k r_J(k)·r_e(k), where r_J is the autocorrelation of its
sensitivity and r_e that of the errors:

- parameters whose effect varies slowly (the constant `a1`, the seasonal `a6` and `a7`)
  need the full allowance for slow errors;
- parameters whose effect varies from day to day (`a2` and `a3`) need much less.

pyair2stream uses one factor, (1 + ρ)/(1 − ρ), for all parameters, so it must be large
enough for the slowest. V4 compares this formula with the measured spread of estimates,
and the two agree closely. With fast-plus-slow errors, the daily ρ made `a7`'s interval
about 1.6 times too narrow (measured 1.56): its 90% interval contained the truth 63% of the time. The weekly ρ gave 93%.

**The cost** is that intervals for `a2` and `a3` are two to three times wider than
necessary. This happens with either ρ, because it follows from using a single effective
sample size. An interval that is too wide errs on the side of caution; one that is too
narrow claims more than the data show.

## 6. The evidence

| Test | Weekly ρ (default) | Daily ρ | Check |
|---|---|---|---|
| AR(1) errors, synthetic: 90% parameter intervals containing the truth | 98.0% | 98.0% | V4 E, G |
| Fast + slow errors, synthetic: 90% parameter intervals | 98.7% | 88.0% | V4 H, I |
| the same, interval of `a7` alone | 93% | 63% | V4 H, I |
| the same, 90% ranges of yearly peaks and counts | 89–96% | 78–89% | V9 A |
| Real rivers, later years: days inside 90% intervals | 84.8–90.0% | 84.8–89.2% | V5 |
| the same, 7-day means | 87.2–92.9% | 80.8–88.5% | V5 |
| the same, 90% ranges of yearly peaks and counts | 80–93% | 60–87% | V9 B |
| 23 rivers in British Columbia, later years: 30-day means | 84.8% | 81.9% | V18 |

The synthetic fast-plus-slow errors are built like the real ones: 60% of the variance
has ρ = 0.55 and 40% has ρ = 0.96. All tests on real rivers use years not used for
calibration.

![For seven tests, the share inside the 90% range with the weekly and the daily rho: synthetic AR(1) errors, the same; synthetic fast plus slow errors, the weekly rho holds and the daily rho does not; real rivers, daily values the same, 7-day means and yearly statistics better with the weekly rho.](figures/U18_rho_evidence.png)

*Figure 8. The same tests as a figure.*

**Where it still falls short.** When each year's errors were also shifted by a random
offset, as real years seem to be, 90% ranges for 30-day means held only 83–85% of the
time (V4, cases L and M). In British Columbia, the ranges of 30-day means were too
narrow as well (V18). This is the purpose of the [conformal
margins](#10-when-the-conformal-margins-are-valid).

## 7. The choice of likelihood

pyair2stream uses one likelihood: least squares with the effective number of independent
days. In tests, its 90% parameter intervals contained the truth 93–98% of the time (V4),
and the band stayed within 0.01 °C of the best fit (V5).

Earlier versions also offered two alternatives. Both did worse, so version 0.6.0 removed
them before the first release on PyPI. The results are in the last validation run that
included them:

| Removed setting | What it assumed | What the tests showed |
|---|---|---|
| `likelihood: "exact"` | errors persist; the exact AR(1) density | version 8's 90% parameter intervals contained the truth 76% of the time ([V4](https://github.com/LukeAFullard/pyair2stream/blob/5c6f058713b2c361d708b372e93820b4b73ef0d4/validation/reports/V4.md), case D). On real rivers it moved the band by up to 0.11 °C, to cooler values ([V5](https://github.com/LukeAFullard/pyair2stream/blob/5c6f058713b2c361d708b372e93820b4b73ef0d4/validation/reports/V5.md)). |
| `noise_model: "iid"` | every day's error is new | with persistent errors, parameter intervals contained the truth 69% of the time ([V4](https://github.com/LukeAFullard/pyair2stream/blob/5c6f058713b2c361d708b372e93820b4b73ef0d4/validation/reports/V4.md), case C), and 90% ranges for 7-day means held 39–59% of the time ([V5](https://github.com/LukeAFullard/pyair2stream/blob/5c6f058713b2c361d708b372e93820b4b73ef0d4/validation/reports/V5.md)) |

The exact AR(1) likelihood would be the natural choice if the model were exactly right.
It weighs day-to-day *changes* in the error far more than its overall *level*. On real
rivers, where the model is never exactly right, this moved the parameters away from the
best fit, to slightly worse and cooler predictions. For a limit on warm water, a cooler
band would understate the chance of exceedance. Version 8's parameters also trade off,
which makes that posterior far from normal.

To see what independent errors would do to a prediction, set `ar1_rho: 0` in a `FORWARD`
run. V5 still makes that comparison.

The least-squares likelihood is centred on the criterion the original authors calibrated
with, and widened for persistence. It is an adjusted likelihood in the sense of Pauli et
al. (2011) and Ribatet et al. (2012).

The sampler itself was cross-checked against emcee's stretch move. The parameters
published by Piccolroaz et al. (2016) lie inside the DE-MCMC intervals for 76 of 81
values. The 5 outside are all of version 8 on the Mentue, where many combinations fit
almost equally well (V2).

## 8. One error size all year

σ is the same all year. An alternative, a size measured for each calendar month and
interpolated smoothly between months, was tested by leave-one-year-out cross-validation
on the three Swiss rivers (versions 5 and 8, 96 held-out years, the same calibrations).

The size of the errors varied only mildly over the year (monthly sizes 0.7–1.5 times the
yearly one, in no common pattern).

- **Version 8.** The seasonal size made 90% intervals hold *less* often on the hottest
  10% of days (87.6% against 91.1%; chosen by air temperature, 87.8% against 91.0%) and
  for each year's highest daily mean (72% of years against 80%). The interval score,
  which rewards narrow intervals that hold, was the same (2.80 °C).
- **Version 5.** It improved the interval score by 3–5%, but not the coverage on the
  hottest days (84% against 85%). Version 5 underestimates the peaks, and a different
  error size cannot remove a bias.

The constant size was therefore kept.

**Heavier tails.** Real errors are occasionally larger than a normal distribution
allows. This matters little up to 95%, but 99% daily intervals held on only 98.0–98.2%
of held-out days (V11).

## 9. The design of the cross-validation

**Why the hidden year keeps its inputs.** Each fold hides the held-out year's water
temperatures, which are what is predicted, and keeps its air temperature and discharge,
from which it is predicted. This is the standard design. Cross-validation hides the
responses of the held-out cases and predicts them from their own predictors (Stone,
1974; Hastie et al., 2009, §7.10), and a hydrological split-sample test simulates the
test period from its measured inputs (Klemeš, 1986; Coron et al., 2012).

It is not "leakage", which means using information about the answer that would not be
available in a real prediction (Kaufman et al., 2012). A prediction always has its
inputs. The model never uses measured water temperature, and every step that does
(calibration, σ and ρ, and the day-of-year climatology of gap-tolerant mode) is repeated
inside each fold.

**V12 tested the alternatives** on 96 held-out river-years:

| Alternative | Largest change in any year's RMSE |
|---|---|
| hiding the inputs too (in gap-tolerant mode) | 0.005 °C |
| a 60-day buffer around the year (h-block cross-validation; Burman et al., 1994) | 0.008 °C |
| for comparison: another random seed for the optimizer | 0.008 °C |

Neither alternative measurably changed the coverage of 90% intervals or the mean error
of yearly statistics.

**What it does not test**

- *Errors in the inputs.* It measures skill given correct inputs, like the "perfect
  predictor" experiments of climate downscaling (Gutiérrez et al., 2019).
- *Forecasting a changing future.* Each fold is calibrated on later as well as earlier
  years, as is usual in hydrology. Where a record changes over time, only a test that
  keeps time order is fully honest (Arlot and Celisse, 2010, §8.3). In V12, calibrating
  on earlier years only was as accurate (RMSE 0.787 against 0.785 °C), but its 90%
  intervals held on 87.1% of days against 89.6%.

**The PIT.** For each hidden year and statistic, the check records the share of
simulations below the measured value: the probability integral transform. If the
predictions are right, these values spread evenly between 0 and 1 over many years. Their
pattern shows what is wrong when they do not (Figure 9). This is a standard check of
probability forecasts (Dawid, 1984; Hamill, 2001; Gneiting et al., 2007; Laio and Tamea,
2007).

![Left: one year's simulations with the measured value at the 31st percentile. Right: four PIT histograms: flat (right), U-shaped (too narrow), humped (too wide), sloping (biased).](figures/U08_pit.png)

*Figure 9. Left: one hidden year with a PIT of 0.31. Right: the patterns to expect
(illustration).*

**Jackknife intervals** depend on the optimizer's randomness. Where parameters trade
off, one fold can end on a distant parameter set with almost the same fit, and that fold
alone widens the interval. In V12, another seed changed the jackknife standard errors by
a factor of 0.65 to 1.41 (median over the parameters, for each river and version), and
those of single parameters by a factor of 0.10 to 1.46.

## 10. When the conformal margins are valid

The margins are split conformal prediction (Vovk et al., 2005; Lei et al., 2018), in the
form that adjusts an existing interval (conformalized quantile regression; Romano et
al., 2019). The calculation is in [METHODS
§13](METHODS.md#widening-intervals-conformal-margins).

**The guarantee, and why it does not strictly apply.** A split conformal interval
contains a new value with at least the stated probability if the calibration cases and
the new case are exchangeable. Daily values of one year are not. So the units here are
whole years, and the misses of a predicted year are assumed to be like those of the
held-out years. For dependent data whose behaviour does not change over time, coverage
approaches the stated level as the record grows (Oliveira et al., 2024). It is **not
guaranteed for a short record**. The exact finite-sample version needs at least L/(1 −
L) units (9 years for 90%, 19 for 95%), so it is not used.

**Other limits**

- If the model's errors change over time, past misses do not describe future ones.
- The margin is the same all year.
- It comes from simulations without parameter uncertainty and is added to a `FORWARD`
  range that includes it, so it errs slightly on the wide side.
- It does not apply to scenario differences, where the error cancels, or to yearly
  statistics, for which the bias correction is the method.
- A 99% margin rests on the few largest misses and is uncertain: it held on 98.9% of
  days in British Columbia but 97.0% in Switzerland.

**Cost.** In British Columbia the median margin for days was 0.21 °C. It widened 90%
intervals from 2.78 to 3.13 °C on average, and raised coverage in later years from 86.9%
to 90.7% of days. In summer, coverage rose from 83.4% to 88.8%, and in the 2021 heat
dome from 81.6% to 86.0% (V19).

**A test fixed in advance (V20).** After V19 the method was frozen. V20 and its pass
criteria were written before any model was run on 30 rivers of the north-eastern United
States, chosen by a fixed rule from USGS records. With the margins, every criterion was
met.

**Single rivers.** Averages over rivers hide differences between them. V18 to V20 test
whether rivers differ by more than chance as in a meta-analysis: each river's share with
a sampling variance, Cochran's Q, I², the standard deviation of the rivers' true shares
(DerSimonian and Laird, 1986) and a 95% prediction range for a new river (Higgins et
al., 2009). Confidence intervals for the shares resample rivers and months or years
together, because rivers share their weather (the pigeonhole bootstrap; Owen, 2007).

| 90% intervals for days in later years, with margins | Expected coverage on a new river |
|---|---|
| north-eastern United States (V20) | 88–98% |
| British Columbia (V19, computed in V20) | 88–97% |
| 81 Swiss rivers ([CAMELS-CH](../validation/reports/CAMELS_CH.md), exploratory) | 83–95% |

In held-out years without margins, the United States rivers did differ (a standard
deviation of 3.8 points; a new river 80–96%), while those of British Columbia did not.
In held-out years with margins, rivers look alike almost by construction, because each
margin comes from the same river's other years. The later years are the real test.
Shifts shared by the months of one year are left out of a river's sampling variance, so
the differences between rivers are, if anything, overstated.

## 11. Criticisms and alternatives

**"The AR(1) model is knowingly wrong, and ρ₇ is not a likelihood estimate."** True. The
aim is not to estimate the parameter of a true AR(1), but to choose the one-parameter
error model whose aggregates behave like those of the real errors. The choice is judged
by coverage in years not used for calibration ([section 6](#6-the-evidence)). When
errors are AR(1), nothing is lost.

**"A two-part error model, fast plus slow, would be more faithful."** It would. The sum
of two AR(1) processes is an ARMA(2,1) process (Box et al., 2015), and sums of AR(1)
components can approximate much longer memories (Granger, 1980). It is not implemented,
for three reasons:

- it adds two parameters to be estimated jointly with up to eight model parameters;
- a few years of data contain only a few dozen independent slow episodes, so the slow
  part would be poorly known;
- the effective sample size and the likelihood would need new forms and their own
  validation.

It remains the natural refinement.

**"Parameter-specific widths would avoid over-wide intervals for `a2` and `a3`."**
Adjusting the posterior towards the sandwich covariance would do this (Ribatet et al.,
2012). It is not implemented. Predictions are not affected.

**"Errors shift from year to year, which no AR(1) shows."** True, and it matters for the
mean of a season or a year. In V21 the held-out errors of such means were 1.1 to 1.7 times
as large as the error model gives. Ranges of these means are therefore not taken from the
simulations but from the held-out years' own errors, with the prediction interval of a
normal sample ([METHODS §13](METHODS.md#the-mean-of-a-season-or-a-year)). Its 90% ranges
held in 90% of held-out years. In later years they held in 96%, above V21's upper limit of
95%, so they err on the wide side. The approach was chosen knowing V18's yearly errors in
British Columbia; its criteria were committed before V21 was run.

**"Later years are not exchangeable with the calibration years."** True for some rivers. On
77 Swiss rivers that played no part in the development, all corrections based on held-out
years held close to their stated level in held-out years, but those of season means, yearly
means and counts of warm days held less often the longer ago the calibration was. The
measured temperatures were above the predicted ones on 92% of these rivers. No correction
estimated within the calibration years can see such a drift. We therefore advise recent
calibration years and a test on the latest ones
([report](../validation/reports/CAMELS_CH_LATER_YEARS.md); exploratory).

**"A block bootstrap would need no error model."** It needs a block length, which is the
same kind of choice (Künsch, 1989). Long blocks leave few independent blocks in a few
years of data, and resampling cannot produce errors larger than those already seen. It
would be a reasonable cross-check.

**"Is ρ tuned to pass the tests?"** No. ρ is measured on the calibration years only, by
a rule fixed in advance. Every prediction and every fold uses the σ and ρ of its own
calibration data. Choosing ρ to maximise coverage would make the test meaningless. The
rule was chosen on the three Swiss rivers; V18 and V20 tested it on 53 others.

**"Doesn't it get the first few days wrong?"** A little. It overstates how strongly an
error carries over to the next few days, which makes ranges for 3- to 14-day averages
5–17% wider than needed. Single-day ranges are not affected.

**"Does it overlap with the correction of yearly statistics?"** No. ρ sets the *spread*
of the simulations. The correction moves their *centre* by the average error in that
statistic. Both are needed.

**"How much does my conclusion depend on it?"** Run again with `rho_timescale: "daily"`
and compare. Daily ranges hardly change. Ranges for weekly or longer quantities become
narrower, and probabilities more extreme. If your conclusion changes, say so. The daily
setting also reproduces results made with version 0.4.1 or earlier.

**If your measurements are not daily.** Neither estimate can be made from, say, weekly
readings, and ρ falls back to 0. If you know ρ from a comparable site with daily
measurements, you can set `uncertainty_options.ar1_rho` in the `FORWARD` run, and
justify it. The parameter intervals of the `DE-MCMC` run are not changed by it.

## 12. What each part rests on

When a result is used in a permit or a hearing, experts are commonly asked whether the
method has been tested, whether its error rate is known, whether it rests on published
methods, and whether the result can be reproduced. In US courts these are the Daubert
factors (Daubert v. Merrell Dow Pharmaceuticals, 1993). Guidance on environmental models
asks much the same (Jakeman et al., 2006; Refsgaard et al., 2007; US EPA, 2009).

| Part | Published basis | What is pyair2stream's own | Evidence |
|---|---|---|---|
| The model | Toffolon and Piccolroaz (2015); Piccolroaz et al. (2016); Callahan and Moore (2025) | a Python version | V1, V2, V13, V15 |
| MCMC calibration | Kuczera and Parent (1998); ter Braak (2006); Vrugt et al. (2009); Foreman-Mackey et al. (2013); Gelman et al. (2013) | – | V4 |
| Autocorrelated error model | Sorooshian and Dracup (1980); Schoups and Vrugt (2010); Evin et al. (2014) | ρ chosen at the weekly scale | V4, V5, V9, V18 |
| Effective sample size in the likelihood | Bayley and Hammersley (1946); Zwiers and von Storch (1995); Pauli et al. (2011); Ribatet et al. (2012) | its use with the least-squares likelihood | V4 |
| Prediction intervals checked by coverage | Gelman et al. (2013); Laio and Tamea (2007); Renard et al. (2010) | – | V5, V18, V20 |
| Probabilities from an ensemble | Wilks (2011) | – | V9 |
| Cross-validation and the PIT | Stone (1974); Klemeš (1986); Hastie et al. (2009); Coron et al. (2012); Dawid (1984); Gneiting et al. (2007) | – | V11, V12 |
| Jackknife parameter intervals | Künsch (1989); Efron and Tibshirani (1993) | – | V4, V12 |
| Correction of yearly statistics | Glahn and Lowry (1972); Gneiting et al. (2005) | a shift with its own uncertainty, from held-out years | V9, V11 |
| Paired scenarios | common random numbers (Law, 2015) | – | V8 |
| Range of a season's or a year's mean | the prediction interval for a normal sample | held-out years' errors as the sample | V21 |
| Conformal margins (optional) | Vovk et al. (2005); Lei et al. (2018); Romano et al. (2019); Oliveira et al. (2024) | whole years as the units | V19, V20 |

Full references are in [METHODS §18](METHODS.md#18-references). The numbers in sections
2 to 5 come from `docs/figures/make_uncertainty_figures.py`, which calibrates versions 5
and 8 on the three Swiss rivers (DE, seed 42), and from the validation suite.
