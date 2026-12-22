"""
V21 - The means of whole seasons and whole years.

V18 and V20 (part C) found that whole years run warmer or colder than the model by more than the error
model allows, so ranges of a season's or a year's mean taken straight from the simulations are too narrow.
The package's remedy (scenario.season_means, held_out_range and correct_mean; docs/METHODS.md §13) takes
the bias and the spread from the held-out years of a cross-validation instead. This check tests it on the
56 rivers of the three regions. The remedy was chosen knowing the yearly mean errors that V18 reports for
British Columbia, so it is not independent of those; the pass criterion was fixed in this file, and
committed, before the check was first run.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import (RIVERS, Result, Section, Timer, accepted_real, daily, format_ci, load,
                    pigeonhole_interval, plot_style, quiet, river_csv, save_figure, simulate, BLUE, INK2, ORANGE)
from v15_british_columbia import _load as _bc_data, _write
from v18_bc_intervals import _calibration_config, _resumable
from v19_conformal import _swiss_config
from v20_usa_northeast import DATA as USA, _config as _usa_config, stations as usa_stations

REGIONS = {"CH": "Switzerland", "BC": "British Columbia", "US": "north-eastern United States"}
LEVELS_TESTED = (50, 80, 90, 95)
JUDGED = (80, 90)                   # with about 150 later river-years, 95% cannot be judged to 2.5 points
PERIODS = ("season mean", "yearly mean")


def _rivers(quick):
    ts, _, _ = _bc_data()
    rivers = {"CH": list(RIVERS), "BC": sorted(ts.station_number.unique()), "US": usa_stations()}
    return [(region, st) for region, sts in rivers.items() for st in (sts[1:2] if quick else sts)]


def _settings(region, st, tag, quick, **extra):
    if region == "BC":
        return _calibration_config(st, tag, quick, **{"uncertainty_options": {"noise_model": "ar1"}, **extra})
    return (_swiss_config if region == "CH" else _usa_config)(st, tag, quick, **extra)


def _later_file(region, st):
    if region == "CH":
        return river_csv(st, "validation")
    if region == "US":
        return os.path.join(USA, f"{st}_later.csv")
    ts, _, _ = _bc_data()
    val = ts[(ts.station_number == st) & (ts.period == "validation")].sort_values("date").reset_index(drop=True)
    return _write(st, "validation", val, tag="21")[0]


def _river(args):
    """One river: leave-one-year-out cross-validation of the calibration years, then a calibration on all
    of them and a prediction of the later years. Returns one row per year, statistic and level."""
    region, st, quick = args
    from pyair2stream.cross_validation import FoldResult, _fold_error_model, cross_validate
    from pyair2stream.model import call_model
    from pyair2stream.optimization import DE_mode
    tag = f"v21_{region}_{st}"
    data = load(_settings(region, st, tag, quick, run_mode="DE", cross_validation={
        "enabled": True, "unit": "year", "min_train_years": 0, "skip_first_year": True}), tag)
    if quick:       # the last five years only
        data.cross_validation.min_train_years = max(0, len(set(data.date[365:, 0])) - 6)
    with quiet():
        _, folds = cross_validate(data, "DE", return_folds=True)
    cfg = _settings(region, st, tag + "_cal", quick, run_mode="DE")
    cal = load(cfg, tag + "_cal")
    with quiet():
        DE_mode(cal, seed=1)
        cal.par[:] = cal.par_best[:]
        call_model(cal)
    sigma, rho = _fold_error_model(cal)
    path = _later_file(region, st)
    later = simulate(path, 8, cal.par_best, "CRN", cfg["Qmedia"], name=tag + "_later")
    obs, sim = daily(later)
    dates = pd.DatetimeIndex(pd.read_csv(path).Date)
    if len(dates) != len(obs):
        raise RuntimeError(f"{st}: {len(obs)} simulated days for {len(dates)} later days")
    later_fold = FoldResult(fold_id=len(folds), label="later", held_out_start=dates[0], held_out_end=dates[-1],
                            n_obs_held_out=int(np.isfinite(obs).sum()), par_best=cal.par_best, nse=np.nan, kge=np.nan,
                            rmse=np.nan, obs_held_out=np.where(np.isfinite(obs), obs, -999.0), sim_held_out=sim,
                            dates_held_out=dates, sigma=sigma, rho=rho, ice_floor=float(cal.Tice_cover))
    return evaluate(folds, later_fold, region, st)


def _score(lower, upper, value, level):
    """The interval score (Gneiting and Raftery, 2007): the width, plus 2/alpha times any miss. Lower is better."""
    return float(upper - lower + 2 / (1 - level / 100) * (max(lower - value, 0) + max(value - upper, 0)))


def evaluate(folds, later_fold, region, st):
    """One row per year, statistic and level, for a river's held-out years (`folds`) and later years."""
    from pyair2stream import scenario
    from pyair2stream.cross_validation import check_long_means, check_yearly_statistics
    rows = []
    with quiet():
        held = {lev: check_long_means(folds, level=lev, seed=1)[0] for lev in LEVELS_TESTED}
        months = next((m for m in held[90].season_months if m != "all"), None)
        months = [int(m) for m in months.split()] if months else None
        new = {lev: check_long_means([later_fold], season_months=months, level=lev, seed=1)[0] for lev in LEVELS_TESTED}
        # Yearly peaks and counts of days (reported only).
        peaks, _, peak_sims = check_yearly_statistics(folds, seed=1, return_simulations=True)
        new_peaks, new_sims = None, {}
        if len(peaks):
            new_peaks, _, new_sims = check_yearly_statistics(
                [later_fold], threshold=float(peaks.threshold.iloc[0]),
                season_months=[int(m) for m in peaks.season_months.iloc[0].split()], seed=1, return_simulations=True)

    def add(part, r, what, lev, inside, corrected, simulated_sd=np.nan, width=np.nan, width_corrected=np.nan, shifted=None,
            scores=(np.nan, np.nan, np.nan)):
        rows.append({"region": region, "station": st, "part": part, "year": int(r.year), "statistic": what, "level": lev,
                     "deviation": float(r.deviation), "simulated sd": simulated_sd, "inside": bool(inside),
                     "inside corrected": corrected, "width": width, "width corrected": width_corrected,
                     "inside shifted": shifted, **dict(zip(("score", "score shifted", "score corrected"), scores))})
    for lev in LEVELS_TESTED:
        for r in held[lev].itertuples():
            if r.inside_corrected is not None and np.isfinite(r.corrected_lower):
                add("held-out", r, r.period, lev, r.inside, bool(r.inside_corrected), r.simulated_sd, r.upper - r.lower,
                    r.corrected_upper - r.corrected_lower)
        for r in new[lev].itertuples():
            dev = held[lev][held[lev].period == r.period].deviation
            if len(dev) >= scenario.MIN_DEVIATIONS:
                lo, hi = scenario.held_out_range(r.median, dev, lev, lower=later_fold.ice_floor)
                add("later", r, r.period, lev, r.inside, bool(lo <= r.measured <= hi), r.simulated_sd, r.upper - r.lower,
                    float(hi - lo))
        for part, table, sims in (("held-out", peaks, peak_sims), ("later", new_peaks, new_sims)):
            for r in (table.itertuples() if table is not None else ()):
                dev = peaks[(peaks.statistic == r.statistic) & ((peaks.year != r.year) | (part == "later"))].deviation
                if len(dev) < scenario.MIN_DEVIATIONS:
                    continue
                floor = 0.0 if r.statistic == scenario.YEARLY_STATISTICS[2] else None
                values = sims[(r.year, r.statistic)]
                lo0, hi0 = scenario.central_range(values, lev)
                lo, hi = scenario.held_out_range(r.median, dev, lev, lower=floor)
                slo, shi = scenario.central_range(scenario.correct_statistic(values, dev, seed=int(r.year), lower=floor), lev)
                add(part, r, r.statistic, lev, lo0 <= r.measured <= hi0, bool(lo <= r.measured <= hi),
                    width=float(hi0 - lo0), width_corrected=float(hi - lo), shifted=bool(slo <= r.measured <= shi),
                    scores=[_score(a, b, r.measured, lev) for a, b in ((lo0, hi0), (slo, shi), (lo, hi))])
    return rows


def _pool(g, col):
    """Share inside, and its 95% confidence interval with rivers and years resampled together."""
    k = g[col].astype(bool)
    return float(k.mean()), format_ci(pigeonhole_interval(zip(g.region + g.station, g.year, k.astype(int),
                                                              np.ones(len(g), int))))


def run(ctx) -> Result:
    rivers = _rivers(ctx.quick)
    res = Result(
        code="V21", title="The means of whole seasons and years",
        question="How often do 90% ranges of a season's and a year's mean water temperature hold, taken straight "
                 "from the simulations, and with the bias and spread of the held-out years (scenario.correct_mean)?",
        method=f"{len(rivers)} rivers: 3 in Switzerland, 23 in British Columbia, 30 in the north-eastern United States, "
               "with the settings of V18 to V20 (version 8, Crank-Nicolson). (A) Later years, never used: the "
               "calibration years are calibrated with DE and the later years predicted; the correction uses the "
               "deviations of the held-out years of (B). (B) Held-out years: leave-one-year-out cross-validation "
               "of the calibration years (every year but the first), each judged with the deviations of the river's other "
               "years only. The season is the four months in which the river is warmest. A season or a year counts "
               "if at least 80% of its days were measured, and if at least 3 (other) held-out years count. The "
               "simulations carry the error model but not the parameters' uncertainty, which would widen the "
               "uncorrected ranges slightly; the corrected ranges do not use the simulations' spread. "
               "95% confidence intervals resample rivers and years together.",
        criterion="Fixed in this file before the check was first run. Pooled over the rivers, the corrected "
                  f"{' and '.join(f'{x}%' for x in JUDGED)} ranges of season means and of yearly means hold within the "
                  "accepted range (a miss rate between half and 1.5 times the stated one, as V18 to V20: "
                  + ", ".join("{:.0%}-{:.0%} at {}%".format(*accepted_real(x), x) for x in JUDGED)
                  + "), in the later years (A) and in the held-out years (B). The uncorrected ranges, the 50% and 95% "
                  "levels, single regions, and the yearly peaks and counts are reported, not judged.")
    with Timer() as t:
        with ProcessPoolExecutor(max_workers=ctx.workers) as ex:
            out = list(ex.map(_resumable, [(_river, (region, st, ctx.quick)) for region, st in rivers]))
    res.seconds = t.seconds
    df = pd.DataFrame([r for rows, _ in out for r in rows])
    parts = (("later", "A. Later years"), ("held-out", "B. Held-out years"))

    def table(statistics, columns, by_region=False):
        rows = []
        for part, _ in parts:
            for region in ([None, *REGIONS] if by_region else [None]):
                for what in statistics:
                    for lev in ((90,) if by_region else LEVELS_TESTED):
                        g = df[(df.part == part) & (df.statistic == what) & (df.level == lev)]
                        g = g if region is None else g[g.region == region]
                        if g.empty:
                            continue
                        row = {"part": part, **({"region": REGIONS.get(region, "all")} if by_region else {}),
                               "statistic": what, "level": f"{lev}%", "rivers": g.station.nunique(), "river-years": len(g)}
                        for col, name in columns.items():
                            share, ci = _pool(g, col)
                            row[name] = share
                            row[f"{name}: 95% CI"] = ci
                        if "inside shifted" not in columns:
                            row["mean width, as simulated (°C)"] = round(float(g.width.mean()), 2)
                            row["mean width, corrected (°C)"] = round(float(g["width corrected"].mean()), 2)
                        rows.append(row)
        return pd.DataFrame(rows)
    main_cols = {"inside": "inside, as simulated", "inside corrected": "inside, corrected"}
    pooled = table(PERIODS, main_cols)

    def share(part, what, lev, name="inside, corrected"):
        g = pooled[(pooled.part == part) & (pooled.statistic == what) & (pooled.level == f"{lev}%")]
        return float(g[name].iloc[0]) if len(g) else np.nan
    fails = []
    for part, _ in parts:
        for what in PERIODS:
            for lev in JUDGED:
                x, (lo, hi) = share(part, what, lev), accepted_real(lev)
                if not lo <= x <= hi:
                    fails.append(f"{part} years, {what}, {lev}%: {x:.1%} (accepted {lo:.0%}-{hi:.0%})")
    res.passed = True if ctx.quick else not fails

    def line(part):
        return "; ".join(f"{what} {share(part, what, 90, 'inside, as simulated'):.0%} -> {share(part, what, 90):.0%}"
                         for what in PERIODS)
    res.summary = (f"{len(rivers)} rivers. Share of years inside the 90% range, as simulated -> corrected: later years "
                   f"{line('later')}; held-out years {line('held-out')}. "
                   + ("Quick run: reported, not judged." if ctx.quick else "Criteria met." if not fails
                      else "Criteria not met: " + "; ".join(fails) + "."))

    def fmt(tab):
        tab = tab.copy()
        for c in tab.columns:
            if c.startswith("inside") and not c.endswith("CI"):
                tab[c] = tab[c].map("{:.1%}".format)
        return tab
    g = df[(df.level == 90) & df.statistic.isin(PERIODS)]
    size = []
    for (part, region, what), h in g.groupby(["part", "region", "statistic"], sort=False):
        size.append({"part": part, "region": REGIONS[region], "statistic": what, "river-years": len(h),
                     "SD of the errors (°C)": round(float(np.sqrt(np.mean(h.deviation ** 2))), 2),
                     "SD the error model gives (°C)": round(float(np.sqrt(np.mean(h["simulated sd"] ** 2))), 2)})
    res.sections.append(Section(
        "Season and yearly means", "Share of river-years whose measured mean lies inside the range, pooled over the rivers.",
        figures=[_figure(pooled)], tables=[("All levels", fmt(pooled)),
                                           ("90% ranges by region", fmt(table(PERIODS, main_cols, by_region=True))),
                                           ("Size of the errors of a season's or a year's mean (root mean square)",
                                            pd.DataFrame(size))]))
    from pyair2stream.scenario import YEARLY_STATISTICS
    res.sections.append(Section(
        "Yearly peaks and counts (exploratory)",
        "The same idea applied to the statistics that scenario.correct_statistic corrects: its shift keeps the "
        "simulations' spread; the held-out range replaces it by the spread of the held-out years' errors. Not judged.",
        tables=[("Ranges of yearly peaks and counts of days", fmt(table(YEARLY_STATISTICS, {
            "inside": "inside, as simulated", "inside shifted": "inside, correct_statistic",
            "inside corrected": "inside, held-out range"})))]))
    res.notes.append(
        "Do not read the range of a season's or a year's mean from the simulations. Run a cross-validation with the "
        "season of your question and use scenario.correct_mean. The correction assumes that new years are off by as "
        "much as the held-out years were, and with few years it is wide.")
    return res


def _figure(pooled):
    import matplotlib.pyplot as plt
    plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), sharey=True, layout="constrained")
    for ax, (part, title) in zip(axes, (("later", "Later years"), ("held-out", "Held-out years"))):
        g = pooled[pooled.part == part]
        ax.plot([45, 100], [45, 100], color=INK2, lw=1, ls=(0, (4, 3)))
        for what, marker in zip(PERIODS, ("o", "s")):
            h = g[g.statistic == what]
            x = h.level.str.rstrip("%").astype(float)
            ax.plot(x, 100 * h["inside, as simulated"], marker=marker, color=ORANGE, lw=1.2, mfc="none",
                    label=f"{what}, as simulated")
            ax.plot(x, 100 * h["inside, corrected"], marker=marker, color=BLUE, lw=1.2, label=f"{what}, corrected")
        ax.set(title=title, xlabel="Stated level (%)", xticks=LEVELS_TESTED)
    axes[0].set_ylabel("Share of river-years inside (%)")
    axes[1].legend(loc="lower right")
    return save_figure(fig, "V21_levels.png"), ("Share of measured season and yearly means inside the predicted range, "
                                            "taken straight from the simulations (orange) and corrected with the held-out "
                                            "years (blue), against the stated level (dashed line).")
