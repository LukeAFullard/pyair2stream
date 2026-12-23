# 05 Gaps: what to do with missing data

**Question:** my records have gaps. What should I do?

**Answer:** it depends on what is missing, and how the gaps are spread:

| Missing | What to do |
|---|---|
| water temperature | nothing: the model fills it |
| air temperature or flow, for weeks to a year | use gap-tolerant mode |
| air temperature or flow, single days here and there | fill the days, or use gap-tolerant mode with a shorter warm-up |
| air temperature or flow, on one day in five or more | fill the days, from a nearby station if you can |

(Flow matters only for versions 4, 7 and 8.) Whatever you choose, **say what you did**,
and how many days were filled or dropped.

This page shows each case on the Mentue's 2002–2009 record, after removing data on
purpose. Because the removed values are known, it can show how well each approach does.

**Contents:** [Run it](#run-it) · [Check the data first](#check-the-data-first) · [Missing water temperature](#missing-water-temperature-nothing-to-do) · [Missing air temperature or flow](#missing-air-temperature-or-flow-fill-or-split) · [When does gap-tolerant mode work?](#when-does-gap-tolerant-mode-work)

## Run it

```bash
python examples/05_gaps/run.py          # about two minutes
```

```bash
python examples/05_gaps/gap_study.py    # the test of gap-tolerant mode: about ten minutes
```

`run.py` runs four calibrations and draws the figures of the first sections.
`gap_study.py` runs about 130 and draws those of the last. It also needs `openpyxl`
(`pip install ".[examples]"`).

## Check the data first

A run checks every file before it calibrates. You can make the same check yourself with
`pyair2stream.analyze_timeseries`. Here, three weeks (July 2005) and ten single days of
air temperature have been removed:

```
--- Checks a run would make (calibration file, version 8, gap_tolerant false) ---
A run would STOP on this data:
  - The series of observed air temperature in gappy_calibration.csv must be complete:
    31 day(s) have no value (first: 2003-04-19, line 475). Fill them, or set gap_tolerant: true.
```

A real run stops with the same message (in Python, a `ValueError`). The full report is
in `output/data_check.txt`.

## Missing water temperature: nothing to do

The model does not need water temperature to run, only to score the fit. Days without a
measurement are left out of the score. Leave them empty in your file, or write `-999`.

The simulation still covers every day, so the model **fills the gaps** in your record.
Here the measurements of July and August 2006 were hidden from the calibration
([`water_gaps.yaml`](water_gaps.yaml)), and the model's values compared with them:

| Hidden days | RMSE | Mean error | Largest error |
|---|---|---|---|
| 62 | 0.44 °C | −0.10 °C | 1.40 °C |

![The model fills July and August 2006, close to the hidden measurements](figures/water_gap_filled.png)

*Grey circles: the hidden measurements. Orange: the model.*

**Where to find the filled record:** `filled_water_temperature_calibration.csv` in the
output folder. The `source` column says where each value comes from: `measured`,
`model`, or `none` where the model did not run. After a `DE-MCMC` run, or a prediction
with ranges ([example 02](../02_uncertainty/README.md)), the file also has a 90% range
for each day.

Harder tests, with up to half the days removed, whole winters, a whole year, or all but
one day a week, still gave predictions within 0.06 °C of a known truth
([V7](../../validation/REPORT.md#v7)).

## Missing air temperature or flow: fill or split

The model needs these on every day it runs. There are two ways forward.

### Option 1: fill the gaps

Use a nearby station if you can. For a day or two, a straight line between the
neighbouring days is close to the truth ([`filled.yaml`](filled.yaml)). Over weeks, it
invents weather that did not happen. In the three-week gap it missed the real air
temperature by 2.9 °C on average, and by up to 6.5 °C:

![Air temperature in July 2005, measured and interpolated across a three-week gap](figures/air_gap_interpolated.png)

*Black: the measured air temperature, removed for the example. Blue: the straight line
that filled the gap.*

### Option 2: gap-tolerant mode

`gap_tolerant: true` ([`gap_tolerant.yaml`](gap_tolerant.yaml)) splits the record at
each gap and restarts the model after it. This has a cost:

- **Warm-up.** The first 15 days of each stretch (`warmup_drop_days`) are not scored,
  because the restart is only approximate.
- **Short stretches.** Stretches shorter than 30 days (`min_segment_days`) are dropped.

Here the record split into 12 stretches, and 196 measured days were not scored:

![The 2002-2009 record in gap-tolerant mode: scored days, unscored warm-up days after each gap, and the gaps](figures/gap_tolerant_stretches.png)

*Blue: days scored. Orange: measured days not scored, the first 15 after each gap. Red:
days without air temperature.*

`gaps_summary.txt` in the output lists the stretches used. The [User Guide
§10](../../USER_GUIDE.md#10-gap-tolerant-mode) has the details.

### The two compared

| Approach | Days scored in calibration | Validation NSE | Validation RMSE |
|---|---|---|---|
| Gaps filled with a straight line | 2,907 | 0.982 | 0.78 °C |
| Gap-tolerant mode | 2,711 | 0.982 | 0.78 °C |

With only 31 days missing out of 2,922, the choice did not matter: the predictions
differ by less than 0.05 °C on every scored day.

## When does gap-tolerant mode work?

`gap_study.py` removes air temperature from the record in many ways, and calibrates each
time.

**In short:**

- **Gaps of a month to a year: it works well,** better than filling. Even a missing year
  changed the predictions by at most 0.07 °C.
- **Scattered single days, up to about one in ten: it works if you shorten the warm-up**
  to the length the run suggests. Filling the days is as good or better.
- **One day in five or more: it loses most of the record.** Fill the days instead.
- **It gives no water temperatures inside a gap** in air temperature or flow, because
  the model does not run there.

**How harm is measured.** Each calibration's predictions for 2010–2012 are compared with
those of the calibration on the complete record. The numbers below are the typical (RMS)
difference. For scale, the model's own typical error in those years is 0.78 °C.

These results are for one river, with water temperature measured on every day. The test
removed air temperature; a gap in flow splits the record in the same way.

### Long gaps: a month to a year

Gaps of four lengths were each placed at four points in the record. Each was left as a
gap, or filled with a straight line, or with the seasonal average (the mean for that day
of the year in the other years, smoothed over 15 days).

| Gap | Gap-tolerant mode | Filled with a straight line | Filled with the seasonal average |
|---|---|---|---|
| a month | 0.01 °C (0.03) | 0.02 °C (0.04) | 0.01 °C (0.03) |
| a quarter | 0.02 °C (0.04) | 0.10 °C (0.12) | 0.06 °C (0.12) |
| half a year | 0.03 °C (0.06) | 0.22 °C (0.49) | 0.07 °C (0.12) |
| a year | 0.05 °C (0.07) | 1.15 °C (1.55) | 0.12 °C (0.16) |

*Change in the predictions: the mean of the four placements, with the largest in
brackets.*

![The change in the predictions for 2010-2012 for each gap length and approach](figures/long_gaps.png)

*Each circle is one placement, and the bar is their mean. The triangle marks values off
the scale.*

- **A straight line is fine for a month, but poor beyond.** Over a quarter or more it
  misses the seasons: from one summer to the next, it keeps the winter warm.
- **The seasonal average** has the right season but not the real weather. The model is
  then fitted to water temperatures that followed the real weather.
- If you need water temperatures inside such a gap, get air temperature for those days
  from a nearby station.

### Many short gaps: shorten the warm-up

Here 1% to 20% of single days were removed at random, three times each.

| Days missing at random | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|
| Measured days scored, warm-up 15 days (default) | 82% | 71% | 36% | 13% | 1% |
| Measured days scored, warm-up 4 days | 94% | 91% | 76% | 57% | 27% |
| Change in the predictions, warm-up 15 days | 0.04 °C | 0.07 °C | 0.09 °C | 0.24 °C | 5.2 °C (failed) |
| Change in the predictions, warm-up 4 days | 0.01 °C | 0.03 °C | 0.03 °C | 0.06 °C | 0.15 °C |
| Change in the predictions, filled with a straight line | 0.01 °C | 0.01 °C | 0.01 °C | 0.01 °C | 0.03 °C |

![Share of measured days scored, and change in the calibrated model, against the share of days missing at random](figures/scattered_warmup.png)

*Left: the share of measured days scored. Right: the change in the predictions (mean of
three draws). The triangle marks a value off the scale.*

- **With the default warm-up, scattered gaps waste most of the record,** because each
  missing day costs the 15 days after it.
- **For single missing days, a straight line changed the model least.** Air temperature
  changes little from one day to the next.

**To shorten the warm-up,** run gap-tolerant mode once with the defaults. If the warm-up
is much longer than the river needs, the run tells you what to set:

```
Note: the calibrated model forgets its restart within about 4 days.
warmup_drop_days: 4 and min_segment_days: 8 would score 2157 measured days
instead of 916. Consider them and calibrate again; see USER_GUIDE.md §10.
```

**Do not set it to 0.** The first days after a restart start from the measured
temperature, so scoring them makes the fit look better than it is. With 20% of days
missing, the run reported an RMSE of 0.53 °C where the honest value was 0.64 °C.

### How long must the warm-up be?

After a gap, a gap-tolerant calibration restarts from the measured water temperature. If
there is none, it uses the average for that date. (A gap-tolerant prediction run starts
from the temperature at which the model is in balance.) The test restarted the model on
every day of the record, and followed the error this caused:

| Days after the restart | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Restart from the measured water temperature | 0.49 °C | 0.15 °C | 0.05 °C | 0.02 °C | 0.01 °C | 0.00 °C |
| Restart from the average for the date | 1.47 °C | 0.46 °C | 0.15 °C | 0.05 °C | 0.02 °C | 0.01 °C |
| Start in balance (prediction runs) | 0.71 °C | 0.23 °C | 0.08 °C | 0.03 °C | 0.01 °C | 0.00 °C |

![The difference from a run without a restart, by day after the restart](figures/restart_memory.png)

*Solid: the average restart. Dashed: 19 restarts in 20 are below this line.*

The Mentue forgets its restart within 3–4 days. The run works this time out from the
fitted model, as 3/B days, where B is how fast the water returns to its balance ([User
Guide §9.1](../../USER_GUIDE.md#91-numerical-stability-and-the-choice-of-integrator)).
From published parameters it is 2–3 days on the three Swiss rivers, 2–5 days on 9
rain-fed, glacier-fed and mixed rivers in British Columbia, and 3–11 days on 14 snowmelt
rivers there. So the default of 15 days is safe, but often longer than needed.

## Next

[Example 06](../06_cross_validation/README.md) checks how stable the model is from year
to year.
