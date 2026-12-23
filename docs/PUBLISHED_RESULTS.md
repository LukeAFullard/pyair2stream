# Reproducing published air2stream results

pyair2stream has been checked against every published set of air2stream results whose
data are openly available: three papers, two by the model's authors and one by an
independent group. This page records what was reproduced, and the errors or missing
details found in the publications, with the evidence for each.

**Read this if** you want to repeat, compare with, or use parameters from one of these
studies. In each section, "What to know" gives the practical message first.

| Study | Rivers | Method | Reproduced? | Problems found |
|---|---|---|---|---|
| [Toffolon and Piccolroaz (2015)](#1-toffolon-and-piccolroaz-2015) | 3 Swiss | `RK4` | all 30 errors; all 15 parameter sets | the Rhône's calibration and validation periods are misprinted |
| [Piccolroaz et al. (2016)](#2-piccolroaz-et-al-2016) | 3 of 38 Swiss (those distributed) | `CRN` | all 30 errors; 11 of 15 parameter sets | optimiser settings and validation discharge scaling not stated; 4 of 15 parameter sets are not the best fit |
| [Callahan and Moore (2025)](#3-callahan-and-moore-2025) | 23 in British Columbia | `CRN` | 45 of 46 daily series; none of the parameter sets, though pyair2stream's fits are as good or better | one record read with its seasons ten months out of phase; two calibrations far from the best fit |

None of these problems affects what pyair2stream computes: every published result is
reproduced once the publication's actual procedure is followed. The evidence is in the
[validation report](../validation/REPORT.md), checks V13, V2 and V15.

## 1. Toffolon and Piccolroaz (2015)

> Toffolon, M. and Piccolroaz, S. (2015). A hybrid model for river water temperature as
> a function of air temperature and discharge. *Environmental Research Letters*, 10,
> 114011. https://doi.org/10.1088/1748-9326/10/11/114011

**What to know**

- These parameters belong to `RK4`. Use `integrator: "RK4"` with them.
- To repeat the Rhône results, calibrate on 1984–2004 and validate on 2005–2013, not on
  the periods printed in the paper.

**Data and method.** Three Swiss rivers (Mentue, Rhône at Sion, Dischmabach),
distributed with the original code ([data/switzerland/](../data/switzerland/README.md)).
Calibration was by particle swarm (1,000 particles, 1,000 iterations), minimising RMSE,
with fourth-order Runge–Kutta and simulated temperatures below 0 °C set to 0 °C. The
published parameters and errors are transcribed in
`data/switzerland/published/Toffolon_Piccolroaz_ERL2015.csv`.

**Reproduced** ([V13](../validation/REPORT.md#v13)). With `RK4`, all 30 published errors
(5 versions, 3 rivers, calibration and validation) are reproduced within their rounding
(largest difference 0.006 °C). pyair2stream's own calibration returns the published
parameters, each within 1% of its range, in all 15 cases. With `CRN` the published
errors are missed by up to 0.32 °C.

**Problem: the Rhône's periods are misprinted.** Table 1 gives 1984–2003 for calibration
and 2004–2013 for validation. With that split the published errors are missed by up to
0.013 °C, also by versions 3 and 5, which do not use discharge. With 1984–2004 and
2005–2013, the split of the distributed data (also used in the 2016 paper), all ten
Rhône values are reproduced.

## 2. Piccolroaz et al. (2016)

> Piccolroaz, S., Calamita, E., Majone, B., Gallice, A., Siviglia, A. and Toffolon, M.
> (2016). Prediction of river water temperature: a comparison between a new family of
> hybrid models and statistical approaches. *Hydrological Processes*, 30, 3901–3917.
> https://doi.org/10.1002/hyp.10913

**What to know**

- These parameters belong to `CRN`, the default. With `RK4`, 8 of the 15 published
  parameter sets make the simulation unstable.
- Do not interpret single parameter values of versions 7 and 8 on the Mentue and the
  Rhône: other values fit slightly better and predict the same.
- The published validation errors use a mean discharge recalculated from the validation
  period. pyair2stream keeps the calibration's.

**Data and method.** 38 Swiss rivers. The data of three are distributed with the code,
and the published parameters and errors of all 38 are in `data/switzerland/published/`.
Calibration was by particle swarm, minimising RMSE, with Crank–Nicolson; two thirds of
each record were used for calibration.

**Reproduced** ([V2](../validation/REPORT.md#v2)). All 30 published errors of the three
rivers, to within 0.0005 °C. pyair2stream's calibration matches or improves on the
published fit in all 15 cases. The published parameters lie inside its 90% intervals for
76 of 81 values.

**Problems**

1. **The optimiser's settings are not stated.** The program distributed with the paper
   uses 500 particles and 500 iterations in its example, and seeds its random numbers
   from the clock, so every run differs. Run three times as distributed, it returned the
   published parameters every time in only 6 to 10 of the 15 cases, depending on the
   validation run (7 in the latest). The others cannot be reproduced exactly by anyone
   (V2, part D).
2. **In four cases the published parameters are not the best fit.** For versions 7 and 8
   on the Mentue and the Rhône, recalibration with the same objective, method, ranges
   and data finds parameters that fit better (Mentue, version 8: RMSE 0.633 against
   0.645 °C). The original program, scoring both, agrees. The parameters trade off along
   a flat valley, and the published sets are points where the optimiser stopped. Both
   sets predict the validation years within 0.002 °C of each other (V2, part C).
3. **The scaling of discharge in the validation period is not stated.** The original
   program recalculates `Qmedia` from the validation data. The published validation
   errors are reproduced only this way. The effect here is at most 0.009 °C (V2, part
   A).
4. **A minor inconsistency in the code's documentation.** The distributed input file
   uses `CRN` ("CRN is the suggested choice"), but the example in its readme shows `RK4`
   (V2, part E).

## 3. Callahan and Moore (2025)

> Callahan, L. and Moore, R. D. (2025). Evaluation of the hybrid air2stream model for
> simulating daily stream temperature during extreme summer heat wave and autumn drought
> conditions. *Hydrological Processes*, 39(1), e70033. https://doi.org/10.1002/hyp.70033

> Moore, R. D. and Callahan, L. (2024). Data sets and scripts (version 1). Zenodo.
> https://doi.org/10.5281/zenodo.14502248 (CC BY 4.0)

**What to know**

- Do not use the published parameters of station 08GA077: its calibration record was
  read with its seasons out of phase.
- Treat the published parameters of 08HA002 and 08KH006 with caution: they are far from
  the best fit.
- At the other stations the published parameters are consistent with the data, but
  single values should not be interpreted.

**Data and method.** 23 stations in British Columbia, 2011–2022
([data/british_columbia/](../data/british_columbia/README.md)), with air temperature
from the ERA5 reanalysis, version 8 and Crank–Nicolson. Calibration ran up to 2020, and
validation covered 2021 and 2022, including the 2021 heat dome and the 2022 autumn
drought. The authors published their inputs, parameters and simulated series, which is
what made a day-by-day check possible.

**Reproduced** ([V15](../validation/REPORT.md#v15)). Given the published parameters and
inputs, 45 of the 46 series (23 stations, two periods) are reproduced to within 0.00013
°C on every day. The mean RMSE in the 2021 heat dome is 1.42 °C from the published
series and from pyair2stream's alike.

**pyair2stream's own calibration fits at least as well at every station** (V15, part C),
with the same objective, ranges and years:

| RMSE | pyair2stream better | the same | pyair2stream worse | mean, published → pyair2stream |
|---|---|---|---|---|
| Calibration years | 22 stations, by 0.005–0.15 °C (0.74 °C at 08GA077) | 1 | none | 0.95 → 0.86 °C |
| 2021–2022 (not used by either) | 17 stations, by up to 0.48 °C | 1 | 5 stations, by at most 0.05 °C | 1.05 → 0.97 °C |

Without 08GA077 the means are 0.92 → 0.86 °C and 1.04 → 0.97 °C.

### Problem: one record read ten months out of phase

The calibration record of station 08GA077 (Seymour River below Orchid Creek) starts on 1
November 2012. The original program assumes that every record starts on 1 January, and
takes the time of year from the row number rather than the date. So this station was
calibrated with its seasonal term ten months out of phase, and its parameters compensate
for that.

- With the true dates, pyair2stream's simulation differs from the published one by up to
  3.3 °C. Read as if the record began on 1 January, it matches to 0.00001 °C.
- The validation record does start on 1 January, so the same parameters were then run in
  phase: the published validation RMSE is 1.44 °C.
- Calibrated with the correct dates, the station gives an RMSE of 0.84 °C in the
  calibration years and 0.96 °C in 2021–2022.

The other 22 stations are not affected, but averages over stations include this one.

### Problem: two calibrations far from the best fit

| Station | Published values outside pyair2stream's 90% intervals | RMSE, calibration years (published → recalibrated) | RMSE, 2021–2022 |
|---|---|---|---|
| 08HA002, Cowichan River at Lake Cowichan (regulated) | 7 of 8 | 0.87 → 0.72 °C | 1.09 → 0.76 °C |
| 08KH006, Quesnel River near Quesnel | 7 of 8 | 1.15 → 1.05 °C | 1.18 → 1.08 °C |

For example, `a5` at 08HA002 is published as 17.0, where the best fit is 0.42 and the
90% interval is 0.27 to 1.58. At 08KH006 it is 4.30, where the best fit is 0.06 and the
interval 0.09 to 2.13. (The best fit can lie just outside an interval when a parameter
is near its bound.) The dataset does not record how the calibrations were made, so the
reason cannot be determined. For 08KH006 the uncertainty run needed 127,000 steps, more
than V15's limit of 100,000 ([V15 supplement](../validation/reports/V15_long_chain.md)).

### Parameters at the other stations

pyair2stream's calibration does not return the published parameter values (within 1% of
their range) at any station, although it fits every one at least as well. This is
expected: many combinations fit these data almost equally well.

- **The published values are plausible.** At the 17 stations where the DE-MCMC run
  converged, 122 of 136 published values lie inside its 90% intervals. Of the 14
  outside, 7 belong to 08HA002, six lie at a bound of the parameter ranges (`a4` near −1
  at five stations, `a6` near 10 at one), and one is the seasonal timing of 08GA077.
- **They are not where a least-squares calibration lands.** The jackknife intervals,
  which show how far the best fit moves when a year is left out, contain only 42 of
  those 136 values.
- **Many published calibrations stopped on a bound.** `a4` lies at or within 0.04 of its
  lower bound, −1, at 14 of the 23 stations.
- **Six stations are poorly determined.** At 08FF003, 08HA069, 08JA017, 08KH006, 08LF051
  and 08MF040 the sampler had not converged after 100,000 steps (split-R̂ 1.012–2.22,
  where 1.01 is required). The jackknife intervals there contain 8 of 48 published
  values.

The comparison is with the published dataset. The paper's text could not be retrieved
automatically, so the summary statistics in it were not compared.

## Conventions of the original program behind these problems

The published results depend on these behaviours of the Fortran program, which the
papers do not state. pyair2stream can reproduce each, but by default does what the last
column says ([METHODS §17](METHODS.md#17-differences-from-the-fortran-original)).

| Original program | Consequence | pyair2stream |
|---|---|---|
| Takes the time of year from the row number | a record that does not start on 1 January is silently simulated with shifted seasons | uses the dates, so a record may start on any day |
| Recalculates `Qmedia` from the validation data | parameters are validated with another discharge scaling than they were fitted with, using information from the period predicted | keeps the calibration's `Qmedia` |
| Seeds its random numbers from the clock | runs cannot be repeated; where parameters trade off, each run returns different ones | `random_seed` makes runs identical |
| Does not record which solution method the parameters belong to | parameters give other results, or diverge, with another method | records the method with every calibration, and refuses a different one in a prediction run |

## What a publication should state

To make air2stream results reproducible, state:

- the model version and the solution method (integrator);
- the optimiser, its settings and its random seed, or that it was seeded from the clock;
- the calibration and validation dates;
- how discharge was scaled in the validation period;
- how missing data were handled.

Where possible, publish the inputs, the parameters and the simulated series, as Callahan
and Moore did.
