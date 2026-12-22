# Why ranges held less often in later years on the Swiss rivers (CAMELS-CH)

**Exploratory: looked at after the results of [the test on counts of warm days](CAMELS_CH_DAY_COUNTS.md) were known. Not judged.** Produced by `python validation/camels_ch_later_years.py`.

In 92% of 77 rivers, later years were on average warmer than predicted (median +0.15 °C for the yearly mean). The ranges are the recommended ones: `correct_statistic` for days above the threshold and the highest 7-day mean, `correct_mean` for season and yearly means.

## By years since the calibration years, all rivers

| years since calibration | rivers | river-years | days above threshold: measured minus predicted | days above threshold: 90% range held | season mean: measured minus predicted | season mean: 90% range held | yearly mean: measured minus predicted | yearly mean: 90% range held | highest 7-day mean: measured minus predicted | highest 7-day mean: 90% range held |
|---|---|---|---|---|---|---|---|---|---|---|
| 1-3 | 77 | 221 | +10.5 days | 83% | +0.24 °C | 88% | +0.10 °C | 89% | +0.14 °C | 95% |
| 4-5 | 68 | 114 | +9.3 days | 82% | +0.26 °C | 89% | +0.15 °C | 86% | +0.05 °C | 89% |
| 6-8 | 37 | 104 | +20.7 days | 62% | +0.55 °C | 71% | +0.23 °C | 76% | +0.45 °C | 83% |
| 9 or more | 31 | 60 | +20.8 days | 63% | +0.55 °C | 80% | +0.23 °C | 83% | +0.61 °C | 92% |

## The same, only the rivers with at least 9 later years

Here every row has the same rivers, so the change along the rows is not a change of rivers.

| years since calibration | rivers | river-years | days above threshold: measured minus predicted | days above threshold: 90% range held | season mean: measured minus predicted | season mean: 90% range held | yearly mean: measured minus predicted | yearly mean: 90% range held | highest 7-day mean: measured minus predicted | highest 7-day mean: 90% range held |
|---|---|---|---|---|---|---|---|---|---|---|
| 1-3 | 31 | 93 | +10.3 days | 86% | +0.20 °C | 98% | +0.05 °C | 99% | +0.50 °C | 99% |
| 4-5 | 31 | 62 | +9.8 days | 85% | +0.27 °C | 94% | +0.09 °C | 89% | +0.15 °C | 85% |
| 6-8 | 31 | 93 | +21.0 days | 66% | +0.57 °C | 75% | +0.22 °C | 79% | +0.47 °C | 85% |
| 9 or more | 31 | 60 | +20.8 days | 63% | +0.55 °C | 80% | +0.23 °C | 83% | +0.61 °C | 92% |

## The same calendar years (2018 to 2020), by when the calibration years ended

Here both rows have the same weather, but not the same rivers.

| calibration years ended | rivers | river-years | days above threshold: measured minus predicted | days above threshold: 90% range held | season mean: measured minus predicted | season mean: 90% range held | yearly mean: measured minus predicted | yearly mean: 90% range held | highest 7-day mean: measured minus predicted | highest 7-day mean: 90% range held |
|---|---|---|---|---|---|---|---|---|---|---|
| 2010 to 2012 | 33 | 99 | +21.4 days | 57% | +0.61 °C | 70% | +0.29 °C | 71% | +0.62 °C | 81% |
| 2013 to 2019 | 42 | 119 | +10.4 days | 82% | +0.30 °C | 76% | +0.21 °C | 79% | -0.09 °C | 91% |
