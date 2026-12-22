"""
Counts of warm days on Swiss rivers that played no part in finding the method (CAMELS-CH).

    python validation/camels_ch_day_counts.py <folder for the downloads>

The correction of yearly counts of days above a threshold (scenario.correct_statistic) keeps the spread of the
simulations. It was the weakest method in V18. An exploratory table of V21 suggested taking the spread from the
held-out years instead (spread="held-out"). The 56 rivers of V21 suggested the change, so they cannot also
confirm it. This script tests it, unchanged, on the other rivers of CAMELS-CH. Those rivers were
used once before, for the coverage of daily ranges (camels_ch_regional.py), never for yearly statistics.

Before this, the script was tried on the three development rivers only (19 to 30 river-years, too few to tell).

Rivers with days without flow are left out, because version 8 cannot simulate them. This rule was added after a first
run had stopped at such a river (gauge 2608), before any result had been computed or seen.

Fixed in this file, and committed, before any result for the other rivers was seen:

- PASS, if the 80% and 90% ranges of the number of days above the threshold, with spread="held-out" and pooled
  over the rivers, hold in 70%-90% and 85%-95% of river-years, both in held-out and in later years (as V21).
- ADOPT (recommend spread="held-out" for counts of days), if in held-out and in later years alike the mean interval
  score of its 90% ranges is not worse than with the present correction, and if over the 80% and 90% levels
  and both parts its shares are on average closer to the stated level. The interval score adds the width of a range to a
  penalty for each miss, so a range that is merely wider does not win.

Everything else is reported, not judged: yearly peaks, and V21's season and yearly means, for which these rivers are
new too. Not part of the validation suite, because it downloads 430 MB (CC BY 4.0) from Zenodo.
After this test the option spread="held-out" was removed from scenario.correct_statistic (it is in the git history); its
range is scenario.held_out_range.
Writes reports/CAMELS_CH_DAY_COUNTS.md and results/CAMELS_CH_DAY_COUNTS_*.csv.
"""

import hashlib
import io
import os
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MPLBACKEND", "Agg")

from common import AUTHORS_BOUNDS, DE_SETTINGS, RESULTS, WORK, Timer, accepted_real, daily, load, quiet, simulate  # noqa: E402
from run_all import REPORTS, md_table  # noqa: E402
from v18_bc_intervals import _resumable  # noqa: E402
from v21_long_means import LEVELS_TESTED, PERIODS, _pool, evaluate  # noqa: E402

ARCHIVES = {     # file: (address, md5)
    "camels_ch.zip": ("https://zenodo.org/api/records/15025258/files/camels_ch.zip/content",
                      "04f909d9904375647d030c4ab8ddfdbe"),
    "camels-ch-chem.zip": ("https://zenodo.org/api/records/16158375/files/camels-ch-chem.zip/content",
                           "93055f34c0a4745b66ba6c940271b1bf")}
DEVELOPMENT = (2011, 2327, 2369)      # Rhône at Sion, Dischmabach, Mentue: the rivers of V4 to V14
CALIBRATION_YEARS = 10                # the most recent before the later years: a record of ordinary length
LATER_SHARE = 0.25                    # the last quarter of the well-measured years, as in the notebook
WELL_MEASURED = 180                   # days
COUNTS = "days above threshold"
JUDGED = (80, 90)
NEW, OLD, NONE = "spread of held-out years", "present correction", "as simulated"


def download(folder):
    os.makedirs(folder, exist_ok=True)
    for name, (url, md5) in ARCHIVES.items():
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            print(f"Downloading {name} ...", flush=True)
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)
        h = hashlib.md5()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != md5:
            raise RuntimeError(f"{path} is not the published file (md5 {h.hexdigest()}); delete it and try again")


def _files(gauge):
    return [os.path.join(WORK, "camels_ch", f"{gauge}_{part}.csv") for part in ("calibration", "later")]


def write_rivers(folder, only=None):
    """Write each river's calibration and later years as input files; returns the gauges."""
    out = []
    os.makedirs(os.path.join(WORK, "camels_ch"), exist_ok=True)
    chem_name = "stream_water_chemistry/timeseries/daily/camels_ch_chem_daily_"
    obs_name = "camels_ch/timeseries/observation_based/CAMELS_CH_obs_based_"
    with zipfile.ZipFile(os.path.join(folder, "camels-ch-chem.zip")) as chem, \
            zipfile.ZipFile(os.path.join(folder, "camels_ch.zip")) as ch:
        def gauges(z, prefix):
            return {int(n[len(prefix):-4]): n for n in z.namelist() if n.startswith(prefix) and n.endswith(".csv")}
        water, inputs = gauges(chem, chem_name), gauges(ch, obs_name)
        for gauge in only or sorted((set(water) & set(inputs)) - set(DEVELOPMENT)):
            w = pd.read_csv(io.BytesIO(chem.read(water[gauge])), usecols=["date", "temp_sensor"], encoding="latin-1")
            x = pd.read_csv(io.BytesIO(ch.read(inputs[gauge])), encoding="latin-1",
                            usecols=["date", "temperature_mean(degC)", "discharge_vol(m3/s)"])
            w["date"], x["date"] = pd.to_datetime(w.date), pd.to_datetime(x.date)
            df = x.drop_duplicates("date").merge(w.drop_duplicates("date"), on="date", how="left").set_index("date")
            df = df.reindex(pd.date_range(df.index.min(), df.index.max()))
            df = df.rename(columns={"temperature_mean(degC)": "T_air", "discharge_vol(m3/s)": "Discharge",
                                    "temp_sensor": "T_water"})[["T_air", "T_water", "Discharge"]]
            days = df.notna().all(axis=1).groupby(df.index.year).sum()
            years = [int(y) for y in days.index[days >= WELL_MEASURED]]
            if len(years) < 5:          # one later year and four held-out years at least
                continue
            n_later = max(1, round(len(years) * LATER_SHARE))
            first_later = years[-n_later]
            first = max(years[0], first_later - CALIBRATION_YEARS)
            if (df[f"{first}-01-01":f"{years[-1]}-12-31"].Discharge <= 0).any():
                print(f"Gauge {gauge} is left out: days without flow, which version 8 cannot simulate.")
                continue
            for path, a, b in zip(_files(gauge), (first, first_later), (first_later - 1, years[-1])):
                df[f"{a}-01-01":f"{b}-12-31"].rename_axis("Date").to_csv(path, date_format="%Y-%m-%d", float_format="%.4f")
            out.append(gauge)
    return out


def river(args):
    (gauge,) = args
    cal_csv, later_csv = _files(gauge)
    from pyair2stream.cross_validation import FoldResult, _fold_error_model, cross_validate
    from pyair2stream.model import call_model
    from pyair2stream.optimization import DE_mode
    q = pd.read_csv(cal_csv).Discharge
    base = {"version": 8, "integrator": "CRN", "objective_function": "NSE", "random_seed": 1, "run_mode": "DE",
            "gap_tolerant": True, "Qmedia": float(q[q > 0].mean()), "parameter_bounds": AUTHORS_BOUNDS,
            "optimization": dict(DE_SETTINGS), "uncertainty_options": {"noise_model": "ar1"}}
    tag = f"camels_{gauge}"
    data = load({**base, "paths": {"input_data": cal_csv}, "cross_validation": {"enabled": True, "unit": "year"}}, tag)
    with quiet():
        _, folds = cross_validate(data, "DE", return_folds=True)
    cal = load({**base, "paths": {"input_data": cal_csv}}, tag + "_cal")
    with quiet():
        DE_mode(cal, seed=1)
        cal.par[:] = cal.par_best[:]
        call_model(cal)
    sigma, rho = _fold_error_model(cal)
    later = simulate(later_csv, 8, cal.par_best, "CRN", base["Qmedia"], name=tag + "_later", gap_tolerant=True)
    obs, sim = daily(later)
    if later.eval_mask is not None:
        obs = np.where(later.eval_mask[365:], obs, np.nan)
    dates = pd.DatetimeIndex(pd.read_csv(later_csv).Date)
    if len(dates) != len(obs):
        raise RuntimeError(f"{gauge}: {len(obs)} simulated days for {len(dates)} later days")
    fold = FoldResult(fold_id=len(folds), label="later", held_out_start=dates[0], held_out_end=dates[-1],
                      n_obs_held_out=int(np.isfinite(obs).sum()), par_best=cal.par_best, nse=np.nan, kge=np.nan,
                      rmse=np.nan, obs_held_out=np.where(np.isfinite(obs), obs, -999.0),
                      sim_held_out=np.where(np.isfinite(sim), sim, -999.0), dates_held_out=dates, sigma=sigma, rho=rho,
                      ice_floor=float(cal.Tice_cover))
    return evaluate(folds, fold, "CAMELS-CH", str(gauge))


def tables(df):
    """The share inside and the mean interval score of each method, for every statistic, part and level."""
    methods = {NONE: ("inside", "score"), OLD: ("inside shifted", "score shifted"),
               NEW: ("inside corrected", "score corrected")}
    rows = []
    for (part, what, lev), g in df.groupby(["part", "statistic", "level"], sort=False):
        for method, (inside, score) in methods.items():
            if what in PERIODS and method == OLD:
                continue
            share, ci = _pool(g, inside)
            rows.append({"part": part, "statistic": what, "level": lev, "method": method, "rivers": g.station.nunique(),
                         "river-years": len(g), "share inside": share, "95% CI": ci, "mean interval score": g[score].mean()})
    return pd.DataFrame(rows)


def judge(t):
    c = t[t.statistic == COUNTS].set_index(["part", "level", "method"])
    fails = [f"{part} years, {lev}%: {c.loc[(part, lev, NEW), 'share inside']:.1%}" for part in ("held-out", "later")
             for lev in JUDGED if not accepted_real(lev)[0] <= c.loc[(part, lev, NEW), "share inside"] <= accepted_real(lev)[1]]
    score_ok = all(c.loc[(part, 90, NEW), "mean interval score"] <= c.loc[(part, 90, OLD), "mean interval score"]
                   for part in ("held-out", "later"))
    off = {m: float(np.mean([abs(c.loc[(part, lev, m), "share inside"] - lev / 100) for part in ("held-out", "later")
                             for lev in JUDGED])) for m in (OLD, NEW)}
    return fails, score_ok and off[NEW] < off[OLD], score_ok, off


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    download(sys.argv[1])
    rivers = write_rivers(sys.argv[1])
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    with Timer() as timer, ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as ex:
        out = list(ex.map(_resumable, [(river, (g,)) for g in rivers]))
    df = pd.DataFrame([r for rows, _ in out for r in rows])
    t = tables(df)
    fails, adopt, score_ok, off = judge(t)
    df[df.level == 90].drop(columns=["level"]).to_csv(os.path.join(RESULTS, "CAMELS_CH_DAY_COUNTS_years.csv"), index=False)
    t.to_csv(os.path.join(RESULTS, "CAMELS_CH_DAY_COUNTS_summary.csv"), index=False)
    shown = t.copy()
    shown["share inside"] = shown["share inside"].map("{:.1%}".format)
    shown["mean interval score"] = shown["mean interval score"].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    counts = shown[shown.statistic == COUNTS].drop(columns="statistic")
    intro = __doc__.split("\n\n")
    lines = ["# Counts of warm days on Swiss rivers new to the method (CAMELS-CH)", "",
             f"Not part of the validation suite. Produced by `python validation/camels_ch_day_counts.py` at commit {commit} "
             f"({timer.seconds / 60:.0f} minutes). Data: CAMELS-CH (Höge et al., 2023; doi:10.5281/zenodo.15025258) and "
             "CAMELS-CH-Chem (doi:10.5281/zenodo.16158375), both CC BY 4.0.", "",
             f"**{'PASS' if not fails else 'FAIL'}**" + ("" if not fails else " (" + "; ".join(fails) + ")") + ". "
             f"**{'ADOPT' if adopt else 'DO NOT ADOPT'}**: interval score {'not worse' if score_ok else 'worse'}; mean distance "
             f"from the stated level {off[NEW]:.1%} against {off[OLD]:.1%} with the present correction.", "",
             "## Question", "", intro[2].replace("\n", " "), "", "## Criteria", "", intro[5], "", intro[6], "",
             "## Method", "",
             f"{len(rivers)} rivers with at least five well-measured years ({WELL_MEASURED} days), without the three rivers on "
             f"which the package was developed and without rivers that have days without flow (one). The last quarter of these years is predicted from up to {CALIBRATION_YEARS} "
             "calibration years before it (version 8, Crank-Nicolson, NSE, DE, gap-tolerant). Leave-one-year-out cross-validation "
             "of the calibration years gives the deviations; a held-out year is judged with the other years' only. The threshold "
             "is the 90th percentile of the river's measured temperatures in the calibration years. 95% confidence intervals "
             "resample rivers and years together. Several gauges lie on the same river, so they are not fully independent.", "",
             "## Days above the threshold", "", md_table(counts), "", "## Reported, not judged", "",
             md_table(shown[(shown.statistic != COUNTS) & (shown.level == 90)]), "",
             "Files: [all levels](../results/CAMELS_CH_DAY_COUNTS_summary.csv), "
             "[each river and year at 90%](../results/CAMELS_CH_DAY_COUNTS_years.csv).", ""]
    with open(os.path.join(REPORTS, "CAMELS_CH_DAY_COUNTS.md"), "w") as f:
        f.write("\n".join(lines))
    print(lines[4])


if __name__ == "__main__":
    main()
