# Counts of warm days on Swiss rivers new to the method (CAMELS-CH)

Not part of the validation suite. Produced by `python validation/camels_ch_day_counts.py` at commit 7f312d5 (14 minutes). Data: CAMELS-CH (Höge et al., 2023; doi:10.5281/zenodo.15025258) and CAMELS-CH-Chem (doi:10.5281/zenodo.16158375), both CC BY 4.0.

**FAIL** (later years, 80%: 61.7%; later years, 90%: 74.5%). **DO NOT ADOPT**: interval score worse; mean distance from the stated level 8.9% against 9.4% with the present correction.

## Question

The correction of yearly counts of days above a threshold (scenario.correct_statistic) keeps the spread of the simulations. It was the weakest method in V18. An exploratory table of V21 suggested taking the spread from the held-out years instead (spread="held-out"). The 56 rivers of V21 suggested the change, so they cannot also confirm it. This script tests it, unchanged, on the other rivers of CAMELS-CH. Those rivers were used once before, for the coverage of daily ranges (camels_ch_regional.py), never for yearly statistics.

## Criteria

Fixed in this file, and committed, before any result for the other rivers was seen:

- PASS, if the 80% and 90% ranges of the number of days above the threshold, with spread="held-out" and pooled
  over the rivers, hold in 70%-90% and 85%-95% of river-years, both in held-out and in later years (as V21).
- ADOPT (recommend spread="held-out" for counts of days), if in held-out and in later years alike the mean interval
  score of its 90% ranges is not worse than with the present correction, and if over the 80% and 90% levels
  and both parts its shares are on average closer to the stated level. The interval score adds the width of a range to a
  penalty for each miss, so a range that is merely wider does not win.

## Method

77 rivers with at least five well-measured years (180 days), without the three rivers on which the package was developed and without rivers that have days without flow (one). The last quarter of these years is predicted from up to 10 calibration years before it (version 8, Crank-Nicolson, NSE, DE, gap-tolerant). Leave-one-year-out cross-validation of the calibration years gives the deviations; a held-out year is judged with the other years' only. The threshold is the 90th percentile of the river's measured temperatures in the calibration years. 95% confidence intervals resample rivers and years together. Several gauges lie on the same river, so they are not fully independent.

## Days above the threshold

| part | level | method | rivers | river-years | share inside | 95% CI | mean interval score |
|---|---|---|---|---|---|---|---|
| held-out | 50 | as simulated | 77 | 729 | 46.5% | 38.3-54.8% | 29.19 |
| held-out | 50 | present correction | 77 | 729 | 51.7% | 43.4-60.1% | 27.95 |
| held-out | 50 | spread of held-out years | 77 | 729 | 51.9% | 44.5-59.5% | 28.35 |
| later | 50 | as simulated | 77 | 499 | 26.1% | 17.2-37.7% | 52.29 |
| later | 50 | present correction | 77 | 499 | 37.3% | 27.0-50.8% | 43.12 |
| later | 50 | spread of held-out years | 77 | 499 | 36.3% | 26.4-49.5% | 43.34 |
| held-out | 80 | as simulated | 77 | 729 | 74.6% | 67.2-81.4% | 40.75 |
| held-out | 80 | present correction | 77 | 729 | 77.4% | 68.3-85.1% | 41.46 |
| held-out | 80 | spread of held-out years | 77 | 729 | 81.9% | 74.9-88.0% | 41.53 |
| later | 80 | as simulated | 77 | 499 | 50.3% | 39.1-64.3% | 81.39 |
| later | 80 | present correction | 77 | 499 | 63.3% | 52.7-75.9% | 65.23 |
| later | 80 | spread of held-out years | 77 | 499 | 61.7% | 50.8-74.0% | 65.48 |
| held-out | 90 | as simulated | 77 | 729 | 85.7% | 78.6-91.5% | 49.93 |
| held-out | 90 | present correction | 77 | 729 | 85.2% | 77.2-91.7% | 51.07 |
| held-out | 90 | spread of held-out years | 77 | 729 | 89.8% | 84.7-94.0% | 51.72 |
| later | 90 | as simulated | 77 | 499 | 62.7% | 51.2-76.6% | 110.43 |
| later | 90 | present correction | 77 | 499 | 76.4% | 67.2-86.5% | 85.76 |
| later | 90 | spread of held-out years | 77 | 499 | 74.5% | 63.8-85.7% | 82.21 |
| held-out | 95 | as simulated | 77 | 729 | 91.6% | 85.4-96.2% | 61.10 |
| held-out | 95 | present correction | 77 | 729 | 90.9% | 85.3-95.6% | 61.15 |
| held-out | 95 | spread of held-out years | 77 | 729 | 94.4% | 89.6-97.9% | 62.52 |
| later | 95 | as simulated | 77 | 499 | 70.1% | 59.5-82.2% | 148.39 |
| later | 95 | present correction | 77 | 499 | 82.8% | 74.4-91.2% | 113.58 |
| later | 95 | spread of held-out years | 77 | 499 | 85.8% | 78.4-93.2% | 100.72 |

## Reported, not judged

| part | statistic | level | method | rivers | river-years | share inside | 95% CI | mean interval score |
|---|---|---|---|---|---|---|---|---|
| held-out | season mean | 90 | as simulated | 77 | 729 | 85.5% | 78.7-91.0% |  |
| held-out | season mean | 90 | spread of held-out years | 77 | 729 | 88.8% | 82.4-93.9% |  |
| held-out | yearly mean | 90 | as simulated | 76 | 724 | 82.9% | 76.1-88.9% |  |
| held-out | yearly mean | 90 | spread of held-out years | 76 | 724 | 89.8% | 84.5-94.3% |  |
| later | season mean | 90 | as simulated | 77 | 499 | 66.3% | 54.7-79.4% |  |
| later | season mean | 90 | spread of held-out years | 77 | 499 | 83.6% | 72.9-93.7% |  |
| later | yearly mean | 90 | as simulated | 77 | 498 | 70.3% | 57.7-83.4% |  |
| later | yearly mean | 90 | spread of held-out years | 77 | 498 | 84.7% | 75.1-93.9% |  |
| held-out | highest daily mean | 90 | as simulated | 77 | 729 | 74.5% | 65.2-82.2% | 4.37 |
| held-out | highest daily mean | 90 | present correction | 77 | 729 | 87.8% | 82.2-92.5% | 3.27 |
| held-out | highest daily mean | 90 | spread of held-out years | 77 | 729 | 90.7% | 85.3-94.9% | 3.60 |
| held-out | highest 7-day mean | 90 | as simulated | 77 | 729 | 80.0% | 72.1-86.9% | 3.53 |
| held-out | highest 7-day mean | 90 | present correction | 77 | 729 | 90.0% | 84.5-94.8% | 3.11 |
| held-out | highest 7-day mean | 90 | spread of held-out years | 77 | 729 | 91.1% | 85.8-95.5% | 3.47 |
| later | highest daily mean | 90 | as simulated | 77 | 499 | 67.5% | 57.1-78.6% | 5.35 |
| later | highest daily mean | 90 | present correction | 77 | 499 | 88.8% | 81.7-95.0% | 3.00 |
| later | highest daily mean | 90 | spread of held-out years | 77 | 499 | 90.4% | 83.9-96.0% | 3.26 |
| later | highest 7-day mean | 90 | as simulated | 77 | 499 | 77.6% | 67.9-87.2% | 3.71 |
| later | highest 7-day mean | 90 | present correction | 77 | 499 | 90.6% | 83.8-96.5% | 2.63 |
| later | highest 7-day mean | 90 | spread of held-out years | 77 | 499 | 91.6% | 85.4-96.8% | 2.98 |

Files: [all levels](../results/CAMELS_CH_DAY_COUNTS_summary.csv), [each river and year at 90%](../results/CAMELS_CH_DAY_COUNTS_years.csv).
