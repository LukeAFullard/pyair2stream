# 07 Preparing your data: from raw logger files to daily input files

**Question:** my data are separate raw files, with readings every hour or every 15
minutes and the usual faults. How do I turn them into the daily files pyair2stream
needs, and know that they are right?

**Answer:** use two helpers. `merge_timeseries` turns raw files into one daily file, and
`analyze_timeseries` checks a daily file exactly as a run would, before you run
anything.

**In short:**

1. Merge the raw files with `merge_timeseries`, and read its warnings.
2. Tell it which codes mean "missing" (`na_values`), and how many readings a day needs
   (`min_readings_per_day`).
3. Check the merged file with `analyze_timeseries`, using the settings of your run.
4. Fill short gaps in air temperature and flow. For long ones see [example
   05](../05_gaps/README.md).
5. Check again, then split the file into calibration and validation years.

Keep the raw files, and record what you filled or left out.

## Run it

```bash
python examples/07_preparing_data/run.py
```

This takes under a minute. It first makes three raw files from the Mentue's daily data
(2002–2012), with faults added on purpose, so that the right answer is known:

| File | Readings | Faults added |
|---|---|---|
| `air_station.csv` | air temperature, hourly, dates like `15.06.2005 14:00` | a three-day outage; 6 unreadable timestamps; 4 readings coded `ERR`; one day with daytime readings only |
| `river_logger.csv` | water temperature, every 15 minutes | three days of sensor fault coded `-999`; the days missing in the original data |
| `flow_gauge.csv` | flow, daily means | none |

## Step 1: merge the raw files

Describe each file by its name, its time and value columns, and the standard column it
becomes:

```python
import pyair2stream

files = [
    {"file_path": "raw/air_station.csv", "date_col": "timestamp", "value_col": "air_temp",
     "standard_col_name": "T_air", "date_format": "%d.%m.%Y %H:%M"},
    {"file_path": "raw/river_logger.csv", "date_col": "Time", "value_col": "Tw",
     "standard_col_name": "T_water"},
    {"file_path": "raw/flow_gauge.csv", "date_col": "date", "value_col": "Q",
     "standard_col_name": "Discharge"},
]
merged = pyair2stream.merge_timeseries(files, output_file="merged.csv")
```

The first attempt stops, and says why:

```
Warning: 6 row(s) of raw/air_station.csv have a time in column 'timestamp' that cannot be read,
  and were left out (first: '##.##.#### ##:##' on line 55710).
ValueError: Column 'air_temp' in raw/air_station.csv has 4 value(s) that are not numbers
  (first: 'ERR' on line 509). Correct them, or name such codes as missing with na_values ...
```

`ERR` is this station's code for a failed reading. Name it as missing, and ask for at
least 20 of the 24 hourly readings (and 80 of the 96 quarter-hourly ones) before a daily
mean is used:

```python
files[0].update(na_values=["ERR"], min_readings_per_day=20)
files[1].update(min_readings_per_day=80)
merged = pyair2stream.merge_timeseries(files, output_file="merged.csv")
```

```
Note: 1 day(s) of raw/air_station.csv have fewer than 20 readings and are left blank
  (first: 2005-06-15 with 9).
Note: 288 value(s) of -999 in column 'Tw' of raw/river_logger.csv are treated as missing.
Note: T_air has no value on 4 of the 4018 days from 2002-01-01 to 2012-12-31 (first: 2004-03-10).
Note: T_water has no value on 19 of the 4018 days from 2002-01-01 to 2012-12-31 (first: 2002-01-01).
```

**Why ask for a minimum number of readings?** On 15 June 2005 the station recorded only
from 9:00 to 17:00. The mean of those readings is 2.7 °C too warm, because the cool
night is missing. Without a minimum, such a day would be used, with a warning. With it,
the day is left blank.

![Three days of hourly readings: two full days whose mean equals the true daily mean, and a day with daytime readings only whose mean is 2.7 °C too warm](figures/daytime_only_day.png)

*Grey: hourly readings. Red: their mean. Dashed: the true daily mean.*

## Step 2: check the file as a run would

```python
summary, report = pyair2stream.analyze_timeseries(merged, version=8, source="merged.csv")
print(report)
```

```
--- Checks a run would make (calibration file, version 8, gap_tolerant false) ---
A run would STOP on this data:
  - The series of observed air temperature in merged.csv must be complete: 4 day(s) have no
    value (first: 2004-03-10, line 801). Fill them, or set gap_tolerant: true.
```

These are the three days of the outage and the day with daytime readings only. The gaps
in water temperature are fine, because the model does not need it on every day.

## Step 3: fill short gaps, and check again

Over a few days, a straight line is reasonable:

```python
filled = merged.copy()
filled["T_air"] = filled["T_air"].interpolate(limit=3, limit_area="inside")
summary, report = pyair2stream.analyze_timeseries(filled, version=8, source="filled.csv")
```

```
A run would accept this data.
```

![Air temperature in March 2004: the logger outage, filled by a straight line](figures/outage_filled.png)

*The three days of the outage, filled by a straight line. The true daily means (black)
were colder.*

`limit=3` stops a long gap from being filled completely, but pandas still fills its
first three days. The second check reports the days that remain.

**How close is the result to the original daily data?** Water temperature and flow are
identical. Air temperature differs only by rounding (median 0.001 °C), except on the
four filled days (by up to 3.1 °C).

## Step 4: split the file and run the model

```python
import pandas as pd

dates = pd.to_datetime(filled.Date)
filled[dates.dt.year <= 2009].to_csv("calibration.csv", index=False)
filled[dates.dt.year >= 2010].to_csv("validation.csv", index=False)
```

[`config.yaml`](config.yaml) is example 01's settings file, pointing at these files:

```python
result = pyair2stream.run("examples/07_preparing_data/config.yaml")
result.scores["validation"]       # NSE, RMSE, ...
```

The validation scores (NSE 0.982, RMSE 0.78 °C) are the same as in [example
01](../01_quickstart/README.md), which used the original data.

## Next

[Example 08](../08_climate/README.md) runs the model on a warmer climate.
