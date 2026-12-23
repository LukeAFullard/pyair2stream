"""
Why ranges held less often in later years on the Swiss rivers (CAMELS-CH): an exploratory look, after the fact.

    python validation/camels_ch_later_years.py

Reads results/CAMELS_CH_DAY_COUNTS_years.csv, written by camels_ch_day_counts.py, and groups its later years by how many
years had passed since the calibration years. Nothing here was planned before those results were seen, and nothing is
judged. Writes reports/CAMELS_CH_LATER_YEARS.md. Takes seconds.
"""

import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import RESULTS  # noqa: E402
from run_all import REPORTS, md_table  # noqa: E402

SHOWN = {"days above threshold": ("inside shifted", "{:+.1f} days"), "season mean": ("inside corrected", "{:+.2f} °C"),
         "yearly mean": ("inside corrected", "{:+.2f} °C"), "highest 7-day mean": ("inside shifted", "{:+.2f} °C")}


def summary(df, group):
    rows = []
    for name, g in df.groupby(group, observed=True):
        row = {group: name, "rivers": g.station.nunique(), "river-years": len(g[g.statistic == "season mean"])}
        for what, (inside, fmt) in SHOWN.items():
            s = g[g.statistic == what]
            row[f"{what}: measured minus predicted"] = fmt.format(s.deviation.mean())
            row[f"{what}: 90% range held"] = f"{s[inside].astype(bool).mean():.0%}"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(os.path.join(RESULTS, "CAMELS_CH_DAY_COUNTS_years.csv"))
    df = df[df.part == "later"].copy()
    first = df.groupby("station").year.transform("min")
    df["years since calibration"] = pd.cut(df.year - first + 1, [0, 3, 5, 8, 99], labels=["1-3", "4-5", "6-8", "9 or more"])
    long = df[df.groupby("station").year.transform("nunique") >= 9]
    # The same calendar years, for rivers calibrated long before them and shortly before them.
    recent = df[df.year.between(2018, 2020)].copy()
    recent["calibration years ended"] = first[recent.index].map(
        lambda y: "2010 to 2012" if y <= 2013 else "2013 to 2019")
    dev = df[df.statistic == "yearly mean"].groupby("station").deviation.mean()
    lines = ["# Why ranges held less often in later years on the Swiss rivers (CAMELS-CH)", "",
             "**Exploratory: looked at after the results of [the test on counts of warm days](CAMELS_CH_DAY_COUNTS.md) were "
             "known. Not judged.** Produced by `python validation/camels_ch_later_years.py`.", "",
             f"In {(dev > 0).mean():.0%} of {len(dev)} rivers, later years were on average warmer than predicted (median "
             f"{dev.median():+.2f} °C for the yearly mean). The ranges are the recommended ones: `correct_statistic` for days "
             "above the threshold and the highest 7-day mean, `correct_mean` for season and yearly means.", "",
             "## By years since the calibration years, all rivers", "", md_table(summary(df, "years since calibration")), "",
             "## The same, only the rivers with at least 9 later years", "",
             "Here every row has the same rivers, so the change along the rows is not a change of rivers.", "",
             md_table(summary(long, "years since calibration")), "",
             "## The same calendar years (2018 to 2020), by when the calibration years ended", "",
             "Here both rows have the same weather, but not the same rivers.", "",
             md_table(summary(recent, "calibration years ended")), ""]
    with open(os.path.join(REPORTS, "CAMELS_CH_LATER_YEARS.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
