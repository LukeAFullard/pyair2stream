# Validation: does pyair2stream work?

This page summarises the evidence that pyair2stream computes what it claims, and shows
how far its predictions and uncertainty ranges can be trusted. It is written for users.
The details are in the [full report](REPORT.md) and in one report per check in
[reports/](reports/).

There are 21 checks, V1 to V21. Each one states its question, method and pass criteria
before its result, and runs the package as a user would.

**Contents:** [In brief](#in-brief) · [Where it falls short](#where-it-falls-short) · [What was found](#what-was-found) · [All 21 checks](#all-21-checks) · [Running the suite](#running-the-suite) · [Data](#data)

## In brief

- **The software matches the original.** It gives the same results as the original
  Fortran program and reproduces the results of three published studies.
- **The model predicts new years well.** Its typical daily error is about 0.7 °C on
  three Swiss rivers and 1.0 °C on 23 rivers in British Columbia (medians, version 8).
  For daily temperatures it beats every regression tried on 23 of 26 rivers.
- **Its uncertainty ranges are nearly right for single days,** and slightly too narrow
  for monthly means. An optional margin, measured at your own site, corrects this.
- **Yearly peaks need a correction,** which the package provides.
- **Rivers differ.** These are averages over rivers, so test the model on your own data.

## Where it falls short

Six checks miss at least one of their criteria. This is what that means for you:

| Check | What was missed | What to do |
|---|---|---|
| [V5](REPORT.md#v5) | On some rivers, 95% and 99% daily ranges were too narrow in later years (they held on 91–95% and 95–99.5% of days). On the Rhône, version 5's 90% ranges held on 84.8% of days. | Report 90% ranges, or check higher levels at your site. |
| [V9](REPORT.md#v9) | For version 5, the probability that a yearly peak exceeded a limit was no better than going by past years. Version 8's was better. | Use version 8 for yearly peaks, and correct them. |
| [V10](REPORT.md#v10) | On the Rhône, whose summer temperature depends on flow, version 5 did not beat simple alternatives. One of its uncertainty runs did not converge. | Use version 7 or 8 where flow matters. |
| [V14](REPORT.md#v14) | On the hottest days of the Swiss rivers, version 5's 90% ranges held on only 83–84% of days. Version 8's held on 91%. | Use version 8 for questions about hot days. |
| [V18](REPORT.md#v18) | In British Columbia, 90% ranges held on 85% of 30-day means in later years and 82% in held-out years, and 95% ranges on 92% of days. Corrected 90% ranges held for the highest daily mean in 81% of years, and for days above a threshold in 76%. | Use the conformal margins for ranges. Treat the single hottest day and counts of warm days with caution. |
| [V21](REPORT.md#v21) | In later years, corrected 90% ranges for the mean of a season or a year held in 96% of cases, just above the accepted 95%: they are slightly too wide. | Use them all the same. Ranges taken straight from the simulations are too narrow (74–87%). |

Other limits seen in the checks:

- 99% daily ranges are too narrow, because real errors are sometimes larger than the
  error model allows (V5, V11).
- Calibrating on weekly or monthly means needs the minimum of `a2` and `a3` set to 0
  (V4).
- Errors are largest just below large lakes, which the model does not represent
  ([CAMELS-CH](reports/CAMELS_CH.md)).
- A calibration ages. On 77 Swiss rivers, ranges for season means, yearly means and counts
  of warm days held clearly less often from about 6 years after the calibration
  ([report](reports/CAMELS_CH_LATER_YEARS.md)). Calibrate with recent years.
- The checks cannot show that the model suits *your* river. Calibrate on some years and
  test on others, as the [examples](../examples/README.md) do.

## What was found

### The software

- **Same as the Fortran** (V1). Water temperatures agree to 5×10⁻⁶ °C, the precision of
  the Fortran's printed output, for every model version and solution method. Calibration
  scores and weekly and monthly averages agree too, with and without gaps.
- **Reproduces published studies.** All 30 published errors in each of the original
  authors' 2015 and 2016 papers (V13, V2), and an independent group's daily simulations
  for 23 rivers in British Columbia (V15). One of that group's 46 series matches only
  when a date error in their run is repeated.
  [PUBLISHED_RESULTS.md](../docs/PUBLISHED_RESULTS.md) has the details and the errors
  found in those studies.
- **Finds a known answer** (V3). On data made from known parameters, predictions for
  other years are within 0.04 °C of the truth.
- **Exact tools** (V8). Scenario differences and threshold counts are exact where the
  answer is known.
- **Numerically sound** (V6). The default method is within 0.04–0.10 °C (RMS) of the
  equation's exact solution, and calibrating with the other stable method changes
  predictions by less than 0.03 °C. Unstable runs are stopped.
- **Copes with gaps** (V7). With 9 patterns of missing data, predictions stayed within
  0.03–0.06 °C of a known truth.

### Predictions for new years

- **Better than a regression** (V17). In years not used for fitting, version 8's median
  daily error was 0.74 °C on the Swiss rivers (best regression 0.89 °C) and 0.96 °C in
  British Columbia (1.17 °C). For yearly peaks and the hottest days its lead was
  smaller: it did better on 13 and 16 of the 23 British Columbia rivers, and on the
  Swiss yearly peaks a straight line on air temperature did about as well.
- **Warmer or lower-flow years** (V10). Calibrated on the coolest or highest-flow years,
  the model predicted the warmest or lowest-flow years at most 0.07 °C worse than when
  calibrated on average years.
- **Short records** (V16). Any 3 consecutive years predicted later years almost as well
  as the whole record of 7 to 21 years (median error at most 0.03 °C larger). One
  unusual year could make predictions up to 0.18 °C worse.

### Uncertainty ranges

How often 90% ranges contained the measured value in later years, not used for
calibration, without and with the optional
[margins](../docs/UNCERTAINTY.md#widening-a-range-that-is-too-narrow) (95% confidence
intervals in brackets):

| Rivers | Days, without | Days, with | 30-day means, without | 30-day means, with |
|---|---|---|---|---|
| 3 Swiss rivers (V19) | 87.8% | 88.9% (85–93%) | 89.9% | 89.8% (85–95%) |
| 23 in British Columbia (V18, V19) | 86.9% (82–91%) | 90.7% (86–94%) | 84.8% (77–92%) | 92.1% (86–97%) |
| 30 in the north-eastern United States (V20) | 90.8% (89–93%) | 91.9% (90–94%) | 90.7% (87–94%) | 93.0% (90–96%) |

*Later years: rivers whose uncertainty run converged (17 of the 23 in British Columbia,
29 of the 30 in the United States).*

- **V20 is the strongest test.** The method was frozen and the pass criteria written
  down before any model was run on those rivers, which were chosen by a fixed rule. With
  the margins, every criterion was met. Without them, 95% ranges in held-out years held
  on 91.9% of days and 91.1% of 30-day means, just short of the accepted 92.5%.
- **Single rivers vary.** With the margins, a new river's 90% ranges are expected to
  hold on about 88–98% of days in the United States region and 88–97% in British
  Columbia, but 83–95% on 81 Swiss rivers.
- **When the model is exactly right,** 90% ranges held on 89–91% of days, and 90%
  parameter ranges contained the true values 93–98% of the time (V4). If each year's
  errors were also shifted at random, as real years seem to be, ranges for 30-day means
  held only 83–85% of the time.
- **The test itself is fair** (V12). Hiding a year's air temperature and flow as well as
  its water temperature changed no year's error by more than 0.01 °C.

### Means of whole seasons and years

Whole years run warmer or colder than the model, by more than its simulations allow. Over
the rivers of all three regions, 90% ranges taken straight from the simulations held in
79% of held-out years for the mean of the warmest four months and 74% for the yearly mean.
[Ranges from the held-out years](../docs/UNCERTAINTY.md#7-weekly-means-yearly-peaks-days-above-a-limit)
held in 90% of both. In later years the shares were 87% and 84%, and 96% of both (V21).

### Yearly peaks and probabilities

- The model can be consistently too warm or too cool on the hottest days. Uncorrected
  90% ranges for yearly statistics held in 73–92% of years on the Swiss rivers. After
  the [correction](../docs/UNCERTAINTY.md#9-correcting-yearly-statistics) they held in
  85–94% (V11).
- When the model is exactly right, stated probabilities come true as often as stated
  (V9).

### 81 Swiss rivers (exploratory)

With default settings, on every CAMELS-CH river with at least 3 complete years, the
median error in held-out years was 0.87 °C, and 90% ranges held on 87.5% of days
(85.7–89.2%), with or without margins. On 33 rivers they held on less than 88%. No
criteria were fixed in advance, so this is not one of the 21 checks. See
[reports/CAMELS_CH.md](reports/CAMELS_CH.md).

### 77 Swiss rivers: counts of warm days, and later years

A test outside the suite, with criteria fixed in advance, on rivers that played no part in
developing the methods. It asked whether counts of warm days should take their spread from
the held-out years, as season means do, an idea that V21 had suggested. **It failed, and the
idea was dropped.** In later years its 90% ranges held in 75% of cases, and those of the
present correction in 76%. Ranges of yearly peaks held in 88–91%, in held-out and later years
alike. See [reports/CAMELS_CH_DAY_COUNTS.md](reports/CAMELS_CH_DAY_COUNTS.md).

The reason for the poor later years was looked for afterwards: the rivers warmed more than
the model predicted, and the ranges held less often the more years had passed since the
calibration. See [reports/CAMELS_CH_LATER_YEARS.md](reports/CAMELS_CH_LATER_YEARS.md).

## All 21 checks

| Check | Question | Result |
|---|---|---|
| [V1](REPORT.md#v1) | Same temperatures and scores as the original Fortran? | pass |
| [V2](REPORT.md#v2) | Reproduces Piccolroaz et al. (2016)? | pass |
| [V3](REPORT.md#v3) | Does calibration recover a known truth? | pass |
| [V4](REPORT.md#v4) | Do the ranges hold as often as stated on synthetic data, for every likelihood and level? | pass |
| [V5](REPORT.md#v5) | How well are later years predicted on real rivers, and do the ranges hold? | **fail** |
| [V6](REPORT.md#v6) | Are the numerical methods accurate, and are runs that go wrong stopped? | pass |
| [V7](REPORT.md#v7) | Do gaps in the record bias the result? | pass |
| [V8](REPORT.md#v8) | Do the workflow and scenario tools give exact answers? | pass |
| [V9](REPORT.md#v9) | Do stated probabilities for yearly statistics come true, and beat going by past years? | **fail** |
| [V10](REPORT.md#v10) | Are warmer or lower-flow years than those calibrated on still predicted? | **fail** |
| [V11](REPORT.md#v11) | Do ranges of yearly statistics hold, before and after the correction? | pass |
| [V12](REPORT.md#v12) | Does the design of the cross-validation flatter the model? | pass |
| [V13](REPORT.md#v13) | Reproduces Toffolon and Piccolroaz (2015)? | pass |
| [V14](REPORT.md#v14) | Do the ranges hold on the hottest days? | **fail** |
| [V15](REPORT.md#v15) | Reproduces the simulations of Callahan and Moore (2025), day by day? | pass |
| [V16](REPORT.md#v16) | How many years of data does a calibration need? | pass |
| [V17](REPORT.md#v17) | Is the model better than a regression on air temperature? | pass |
| [V18](REPORT.md#v18) | Do the ranges hold on 23 rivers not used to develop the error model? | **fail** |
| [V19](REPORT.md#v19) | Do the conformal margins fix ranges that are too narrow, without spoiling good ones? | pass |
| [V20](REPORT.md#v20) | Does the frozen method hold on 30 new rivers, with criteria fixed in advance? | pass |
| [V21](REPORT.md#v21) | Do ranges for the mean of a whole season or year hold? | **fail** |

## Running the suite

From the repository's top folder:

```bash
pip install -e ".[examples]"
```

```bash
python validation/run_all.py --quick    # a reduced version of every check, about 2 minutes
```

```bash
python validation/run_all.py            # the full suite, 4 to 5 hours on 4 cores
```

```bash
python validation/run_all.py --only V2 V6
```

- **V1 needs `gfortran`** and the Fortran source (`git submodule update --init`).
  Without them it is reported as not run.
- **The quick run** (also run by CI) shows that every check works. It uses too few cases
  to judge coverage: V4 and V14 report it without judging, and V5 leaves its interval
  part out.
- **What it writes:** `REPORT.md`, `reports/`, `results/` (every table as CSV) and
  `figures/`. Do not edit these by hand. Scratch files go to `work/`, which is not kept.
- **`--only`** keeps the other checks' earlier reports. `REPORT.md` says which run each
  comes from.
- **Run times.** V18 takes about 1 hour 25 minutes, V4 about 50 minutes, V15 and V2
  about 40 minutes each, V20 about half an hour, V9, V12 and V21 about a quarter of an
  hour each, and the others under 10 minutes. V19 takes 4 minutes after V18; on its own it
  repeats V18's runs. V15 and V18 save each station's results as they go, and resume if
  stopped, provided the code has not changed.

**Will I get the same numbers?** Yes, with the same software versions on the same kind
of processor, because every random step is seeded. There are two exceptions. On another
processor the last digits can differ, and the MCMC checks amplify that slightly. And in
V2 parts D and E the original Fortran calibrates, which seeds its random numbers from
the clock. A rerun of the full suite reproduced every other table exactly.

**These scripts are not part of the suite.** A run of the suite keeps their reports:

- `v15_long_chain.py` reruns V15's uncertainty run for one station with a higher step
  limit (`python validation/v15_long_chain.py 08KH006 --steps 500000`, about half an
  hour) and writes `reports/V15_long_chain.md`.
- `camels_ch_regional.py` summarises a run of the [CAMELS-CH
  notebook](../notebooks/colab_camels_ch_assessment.ipynb) (`python
  validation/camels_ch_regional.py <the notebook's results folder>`, seconds; the
  notebook itself takes about 3 hours on 4 cores). It writes `reports/CAMELS_CH.md`,
  `results/CAMELS_CH_*.csv` and `figures/CAMELS_CH_regional.png`.
- `camels_ch_day_counts.py` tests ranges for counts of warm days on 77 rivers of the same
  data (`python validation/camels_ch_day_counts.py <folder for the downloads>`; downloads
  430 MB, then about 15 minutes on 4 cores). `camels_ch_later_years.py` then groups its
  later years by the time since calibration (seconds).

## Data

| Rivers | Used by | Source |
|---|---|---|
| [3 in Switzerland](../data/switzerland/README.md) | most checks | distributed with the original air2stream, with the published parameters and errors |
| [23 in British Columbia](../data/british_columbia/README.md) | V15, V17, V18, V19, V21 | Callahan and Moore (2025), https://doi.org/10.5281/zenodo.14502248, CC BY 4.0 |
| [30 in the north-eastern United States](../data/usa_northeast/README.md) | V20, V21 | USGS National Water Information System and Daymet, chosen by the rule in `download.py` |

Each folder's README gives the sources, periods and licence.
