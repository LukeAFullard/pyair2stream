"""Exploratory regional check on CAMELS-CH: summarise a run of the notebook
notebooks/colab_camels_ch_assessment.ipynb.

Not part of run_all.py, and not judged: unlike V20, no criteria were fixed before the models were run.
The notebook downloads the data, calibrates every qualifying river (DE-MCMC), runs year-by-year
cross-validation with conformal margins and checks the later years held out of calibration. This
script reads its results folder and writes:

    validation/results/CAMELS_CH_rivers.csv         one row per river: skill, parameters, convergence,
                                                    coverage, and the CAMELS-CH attributes used
    validation/results/CAMELS_CH_cells.csv          per river and calendar month of the later years:
                                                    scored days, and days inside the 90% intervals
                                                    without and with the margins
    validation/results/CAMELS_CH_correlations.csv   the notebook's Spearman correlations, with
                                                    Benjamini-Hochberg q values
    validation/reports/CAMELS_CH.md                 the summary quoted in the paper
    validation/figures/CAMELS_CH_regional.png       coverage by river, and skill against elevation

Usage:
    python validation/camels_ch_regional.py <notebook work folder>/results [--commit <sha of the run>]

The per-day counts are rebuilt from each river's validation envelopes and inputs, scoring the days
the package scores (measured, not within 15 days of the start or of a gap); every river's count and
coverage must equal the ones the package wrote, or the script stops.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (BLUE, FIGURES, INK2, MUTED, ORANGE, RESULTS, VALIDATION, format_ci,  # noqa: E402
                    heterogeneity, pigeonhole_interval, plot_style)

VERSION = 8
WARMUP = 15                                   # io.read_Tseries: days not scored after a start or a gap
NEW_RIVER_V20 = (0.88, 0.98)                  # V20 (reports/V20.md): a new river's later-year days, margins
RIVER_COLUMNS = [
    "gauge_id", "gauge_name", "water_body_name", "gauge_lon", "gauge_lat", "area", "elev_mean", "glacier_frac",
    "frac_snow", "bio_geo_dominant", "n_cal_years", "n_val_years", "first_twat_date", "last_twat_date",
    "std_twat", "cal_NSE", "cal_RMSE", "cv_NSE", "cv_RMSE", "val_N", "val_NSE", "val_RMSE",
    "val_zero_flow_days", "val_cov_raw", "val_cov_conformal", "cv_cov_before_1d", "cv_cov_after_1d",
    "conformal_margin_1d", "mcmc_converged", "mcmc_steps_run", "mcmc_max_split_rhat", "mcmc_max_autocorr_time",
    "ar1_rho", "residual_sigma"] + [f"a{k}" for k in range(1, 9)] + [f"a{k}_post_w90" for k in range(1, 9)] + [
    "elapsed_sec"]
BOUNDS = {"min": [-5.0, -5.0, -5.0, -1.0, 0.0, 0.0, 0.0, -1.0],   # the notebook's PARAM_BOUNDS
          "max": [15.0, 1.5, 5.0, 1.0, 20.0, 10.0, 1.0, 5.0]}


def _scored(m: pd.DataFrame) -> np.ndarray:
    """Days the package scores: measured, and not within WARMUP days of the start or of a gap (a day
    without air temperature or without positive discharge)."""
    gap = (m.T_air.isna() | m.Discharge.isna() | (m.Discharge <= 0)).to_numpy()
    ok = np.ones(len(m), bool)
    restart = 0
    for i in range(len(m)):
        if gap[i]:
            ok[i], restart = False, i + 1
        elif i < restart + WARMUP:
            ok[i] = False
    return ok & m.T_water.notna().to_numpy() & np.isfinite(m.Twat_mod_lower.to_numpy())


def river_cells(river_dir: str) -> pd.DataFrame:
    gid = int(os.path.basename(river_dir))
    obs = pd.read_csv(os.path.join(river_dir, "inputs", "validation.csv"), parse_dates=["Date"])
    env_path, = glob.glob(os.path.join(river_dir, "validation", "Forward_Prediction_Envelopes_*.csv"))
    meta_path, = glob.glob(os.path.join(river_dir, "validation", "Forward_Prediction_Ensemble_*_meta.json"))
    env = pd.read_csv(env_path)
    env["Date"] = pd.to_datetime(dict(year=env.Year, month=env.Month, day=env.Day))
    m = obs.merge(env, on="Date")
    if len(m) != len(obs):
        raise RuntimeError(f"{gid}: {len(m)} days of envelopes for {len(obs)} days of input")
    # The notebook leaves zero-flow days out as gaps (val_zero_flow_days); the scoring above does too.
    ok = _scored(m)
    t = m.T_water.to_numpy()
    raw = (t >= m.Twat_mod_lower.to_numpy()) & (t <= m.Twat_mod_upper.to_numpy())
    conf = (t >= m.Twat_mod_lower_conformal.to_numpy()) & (t <= m.Twat_mod_upper_conformal.to_numpy())
    meta = json.load(open(meta_path))
    n = int(ok.sum())
    if (n != meta["interval_coverage_n_days"] or abs(raw[ok].mean() - meta["interval_coverage"]) > 1e-9
            or abs(conf[ok].mean() - meta["conformal_interval_coverage"]) > 1e-9):
        raise RuntimeError(f"{gid}: rebuilt counts differ from the package's ({n} days, {raw[ok].mean():.4f}, "
                           f"{conf[ok].mean():.4f})")
    d = pd.DataFrame({"gauge_id": gid, "month": m.Date.dt.strftime("%Y-%m"), "ok": ok,
                      "raw": raw & ok, "conf": conf & ok})
    g = d.groupby(["gauge_id", "month"], as_index=False).agg(n=("ok", "sum"), inside_no_margin=("raw", "sum"),
                                                              inside_with_margin=("conf", "sum"))
    return g[g.n > 0]


def bh_q(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p values (q)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("results", help="the notebook's results folder (holding all_rivers_parameters_and_metrics.csv)")
    ap.add_argument("--commit", default="", help="the pyair2stream commit the notebook ran with, for the report")
    args = ap.parse_args()

    rivers = pd.read_csv(os.path.join(args.results, "all_rivers_parameters_and_metrics.csv"))
    rivers = rivers[rivers.version == VERSION].reset_index(drop=True)
    if "val_zero_flow_days" not in rivers:
        rivers["val_zero_flow_days"] = np.nan
    cor = pd.read_csv(os.path.join(args.results, "spatial_parameter_correlations.csv"))
    cor = cor[cor.version == VERSION].copy()
    cells = pd.concat([river_cells(os.path.join(args.results, f"v{VERSION}", "rivers", str(g)))
                       for g in sorted(rivers.gauge_id)], ignore_index=True)

    out = rivers[[c for c in RIVER_COLUMNS if c in rivers]].copy()
    out.to_csv(os.path.join(RESULTS, "CAMELS_CH_rivers.csv"), index=False)
    cells.to_csv(os.path.join(RESULTS, "CAMELS_CH_cells.csv"), index=False)
    cor["q_bh"] = bh_q(cor.p_value)
    cor.to_csv(os.path.join(RESULTS, "CAMELS_CH_correlations.csv"), index=False)

    r = rivers
    n_riv = len(r)
    conv = r.mcmc_converged.astype(bool)
    cells["year"] = cells.month.str[:4]

    def pooled(sub, col, block="month"):
        k, n = sub[col].sum(), sub.n.sum()
        ci = pigeonhole_interval(zip(sub.gauge_id, sub[block], sub[col], sub.n))
        return k / n, ci

    def het(sub, col, block):
        return heterogeneity(zip(sub.gauge_id, sub[block], sub[col], sub.n))

    cov = {}
    for name, sub in (("all", cells), ("converged", cells[cells.gauge_id.isin(r.gauge_id[conv])])):
        for col in ("inside_no_margin", "inside_with_margin"):
            cov[name, col] = pooled(sub, col)
    h_month = {col: het(cells, col, "month") for col in ("inside_no_margin", "inside_with_margin")}
    h_year = {col: het(cells, col, "year") for col in ("inside_no_margin", "inside_with_margin")}
    summer = cells[cells.month.str[5:].astype(int).isin((6, 7, 8))]
    cov["summer", "inside_with_margin"] = pooled(summer, "inside_with_margin")
    cov["summer", "inside_no_margin"] = pooled(summer, "inside_no_margin")

    per = cells.groupby("gauge_id")[["n", "inside_no_margin", "inside_with_margin"]].sum()
    per_raw, per_conf = per.inside_no_margin / per.n, per.inside_with_margin / per.n
    lo20, hi20 = NEW_RIVER_V20

    sp = lambda a, b: stats.spearmanr(r[a], r[b], nan_policy="omit")[0]  # noqa: E731
    at_bound = {f"a{k + 1}": int(((r[f"a{k + 1}"] - BOUNDS["min"][k]).abs() < 1e-3).sum()
                                 + ((r[f"a{k + 1}"] - BOUNDS["max"][k]).abs() < 1e-3).sum()) for k in range(8)}
    at_bound = {k: v for k, v in at_bound.items() if v}
    w90 = {f"a{k + 1}": float(np.median(r[f"a{k + 1}_post_w90"] / (BOUNDS["max"][k] - BOUNDS["min"][k])))
           for k in range(8)}
    par = cor[cor.target.str.fullmatch(r"a\d")]
    worst = r.sort_values("val_RMSE", ascending=False).head(6)

    def med_range(c, d=2):
        x = r[c].dropna()
        return f"{x.median():.{d}f} ({x.min():.{d}f} to {x.max():.{d}f})"

    def share_line(key):
        (s, ci) = cov[key]
        return f"{pct(s)} ({format_ci(ci)})"

    def het_line(h):
        lo, hi = h["new river"]
        return (f"Q = {h['Q']:.0f} ({h['df']} df), I2 = {h['I2']:.0%}, SD of rivers' true shares "
                f"{h['tau'] * 100:.1f} points, a new river {lo * 100:.0f}-{hi * 100:.0f}%")

    nc = r[~conv]
    lines = [
        "# CAMELS-CH: an exploratory regional check (81 Swiss rivers)",
        "",
        "Not part of the validation suite, and not judged: no criteria were fixed before the models were run "
        "(compare V20). Produced by `python validation/camels_ch_regional.py` from a run of "
        "[notebooks/colab_camels_ch_assessment.ipynb](../../notebooks/colab_camels_ch_assessment.ipynb)"
        + (f" at commit {args.commit}" if args.commit else "") + " with its default settings: model version 8, "
        "Crank-Nicolson, NSE objective, DE then DE-MCMC (at most 20,000 steps, `strict_convergence: false`), "
        "AR(1) errors, year-by-year cross-validation with conformal margins, and the last quarter of each river's "
        "complete years (at least 180 measured days) held out, from 1 January of the first held-out year. "
        "Data: CAMELS-CH (Höge et al., 2023; doi:10.5281/zenodo.15025258) and CAMELS-CH-Chem "
        "(doi:10.5281/zenodo.16158375), both CC BY 4.0; 81 of 86 matched gauges have at least 3 complete years.",
        "",
        "## Skill",
        "",
        f"- Rivers: {n_riv}; held-out years per river {r.n_val_years.min()}-{r.n_val_years.max()} "
        f"(median {r.n_val_years.median():.0f}).",
        f"- Calibration NSE {med_range('cal_NSE')}; held-out NSE {med_range('val_NSE')}.",
        f"- Held-out RMSE (°C) {med_range('val_RMSE')}; cross-validation RMSE {med_range('cv_RMSE')}; "
        f"held-out minus calibration RMSE, median {(r.val_RMSE - r.cal_RMSE).median():+.2f} °C; "
        f"Spearman rho between held-out and cross-validation RMSE {sp('val_RMSE', 'cv_RMSE'):.2f}.",
        f"- With mean catchment elevation (Spearman rho): calibration NSE {sp('cal_NSE', 'elev_mean'):+.2f}, held-out "
        f"NSE {sp('val_NSE', 'elev_mean'):+.2f}, held-out RMSE {sp('val_RMSE', 'elev_mean'):+.2f}, standard "
        f"deviation of the measured water temperature {sp('std_twat', 'elev_mean'):+.2f}. NSE falls with elevation "
        "because the water temperature varies less, not because the errors grow.",
        f"- Held-out RMSE with catchment area: rho {sp('val_RMSE', 'area'):+.2f}. Largest held-out RMSE: "
        + "; ".join(f"{w.gauge_name.replace('_', ' ')} ({w.water_body_name}, {w.area:,.0f} km², {w.val_RMSE:.2f} °C)"
                    for w in worst.itertuples()) + ".",
        "",
        "## Convergence and parameters",
        "",
        f"- DE-MCMC converged (split-Rhat < 1.01, at least 50 autocorrelation times after burn-in) within 20,000 "
        f"steps at {int(conv.sum())} of {n_riv} rivers. Not converged: "
        + "; ".join(f"{x.gauge_name.replace('_', ' ')} (split-Rhat {x.mcmc_max_split_rhat:.3f}, "
                    f"tau {x.mcmc_max_autocorr_time:.0f})" for x in nc.itertuples()) + ".",
        "- Best fits at a bound of the notebook's ranges: " + ", ".join(f"{k} at {v} rivers" for k, v in at_bound.items())
        + ". Median width of the 90% posterior interval as a share of the allowed range: "
        + ", ".join(f"{k} {v:.0%}" for k, v in w90.items()) + ".",
        f"- Spearman correlations of parameters and skill with {cor.attribute.nunique()} catchment attributes: "
        f"{len(cor)} tests, {int((cor.p_value < 0.05).sum())} with p < 0.05, {int((cor.q_bh < 0.05).sum())} with "
        f"Benjamini-Hochberg q < 0.05, {int((cor.p_value < 0.05 / len(cor)).sum())} after Bonferroni. Parameters "
        f"alone: {len(par)} tests, {int((par.p_value < 0.05).sum())} with p < 0.05, {int((par.q_bh < 0.05).sum())} "
        f"with q < 0.05; the largest |rho| is {par.spearman_rho.abs().max():.2f}.",
        "",
        "## 90% intervals on the held-out years",
        "",
        "Share of scored days inside the 90% interval without -> with the conformal margins (95% confidence "
        "intervals: rivers and calendar months resampled together, pigeonhole bootstrap).",
        "",
        "| rivers | days | without margins | with margins |",
        "|---|---|---|---|",
        f"| all {n_riv} | {int(cells.n.sum()):,} | {share_line(('all', 'inside_no_margin'))} | "
        f"{share_line(('all', 'inside_with_margin'))} |",
        f"| {int(conv.sum())} converged | {int(cells[cells.gauge_id.isin(r.gauge_id[conv])].n.sum()):,} | "
        f"{share_line(('converged', 'inside_no_margin'))} | {share_line(('converged', 'inside_with_margin'))} |",
        f"| all, June-August | {int(summer.n.sum()):,} | {share_line(('summer', 'inside_no_margin'))} | "
        f"{share_line(('summer', 'inside_with_margin'))} |",
        "",
        f"- In cross-validation (held-out years inside the calibration period) the margins bring the median river to "
        f"{pct(r.cv_cov_after_1d.median())} (from {pct(r.cv_cov_before_1d.median())}); on the later years the "
        f"median river holds {pct(per_raw.median())} without and {pct(per_conf.median())} with them.",
        f"- Rivers with the margins: below 85% {int((per_conf < 0.85).sum())}, below {lo20:.0%} "
        f"{int((per_conf < lo20).sum())}, above {hi20:.0%} {int((per_conf > hi20).sum())}, of {n_riv}. V20 (30 rivers "
        f"in the north-eastern United States) put a new river's later-year days at {lo20:.0%}-{hi20:.0%}. Lowest: "
        + "; ".join(f"{rivers.set_index('gauge_id').gauge_name[g].replace('_', ' ')} {pct(v, 0)}"
                    for g, v in per_conf.sort_values().head(4).items()) + ".",
        f"- Differences between rivers, with the margins: months as blocks {het_line(h_month['inside_with_margin'])}; "
        f"years as blocks {het_line(h_year['inside_with_margin'])}. Without the margins, years as blocks: "
        f"{het_line(h_year['inside_no_margin'])}.",
        "",
        f"Run time: median {r.elapsed_sec.median() / 60:.1f} min per river ({r.elapsed_sec.min() / 60:.1f} to "
        f"{r.elapsed_sec.max() / 60:.1f}), {r.elapsed_sec.sum() / 3600:.1f} core-hours in all.",
        "",
        "Files: [rivers](../results/CAMELS_CH_rivers.csv), [cells](../results/CAMELS_CH_cells.csv), "
        "[correlations](../results/CAMELS_CH_correlations.csv), figure "
        "[CAMELS_CH_regional.png](../figures/CAMELS_CH_regional.png).",
        "",
    ]
    with open(os.path.join(VALIDATION, "reports", "CAMELS_CH.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    plot_style()
    import matplotlib.pyplot as plt
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11, 3.5), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    order = per_conf.sort_values().index
    x = np.arange(len(order))
    ax1.axhspan(lo20 * 100, hi20 * 100, color=MUTED, alpha=0.15, lw=0, label="V20: a new river, 95% range")
    ax1.axhline(90, color=INK2, lw=0.8, ls="--")
    ax1.scatter(x, per_raw[order] * 100, s=10, color=MUTED, label="without margins", zorder=2)
    ax1.scatter(x, per_conf[order] * 100, s=12, color=BLUE, label="with margins", zorder=3)
    ax1.set_xlabel("river (sorted by coverage with margins)")
    ax1.set_ylabel("held-out days inside 90% interval (%)")
    ax1.set_xticks([])
    ax1.set_ylim(60, 100)
    ax1.legend(loc="lower right", fontsize=7, frameon=False)
    ax1.set_title("(a) 90% intervals, by river", loc="left")
    for ax, col, label, title in ((ax2, "val_RMSE", "held-out RMSE (°C)", "(b) RMSE"),
                                  (ax3, "val_NSE", "held-out NSE", "(c) NSE")):
        ax.scatter(r.elev_mean, r[col], s=12, color=BLUE if col == "val_RMSE" else ORANGE)
        ax.set_xlabel("mean catchment elevation (m)")
        ax.set_ylabel(label)
        ax.set_title(f"{title} against elevation (rho {sp(col, 'elev_mean'):+.2f})", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "CAMELS_CH_regional.png"), dpi=200)
    plt.close(fig)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
