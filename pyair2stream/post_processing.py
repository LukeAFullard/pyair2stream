"""
Post-processing, reporting, and visualization for pyair2stream.

This module generates diagnostic plots (time series comparisons, dotty plots
of parameter convergence) and exports calibration performance metrics and
simulated series to CSV format.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from .config import CommonData, ACTIVE_PARAMS, PHASE_PARAM, unwrap_phase


def select_dotty_data(df_0: pd.DataFrame) -> tuple:
    """
    Extract parameter columns and the efficiency-index column from a `0_*.csv`
    optimizer history file, by name rather than position: the file has 12
    columns (`par_1`..`par_8`, `eff_index`, `NSE`, `R2`, `MAE` --
    `optimization.py`'s `PSO_mode`/`DE_mode`/`LH_mode` history rows), so a
    positional `[:-1]`/`[-1]` split silently treated `NSE`/`R2` as parameter
    columns and `MAE` as the plotted "efficiency".

    Returns
    -------
    parset : ndarray, shape (n_rows, n_par)
    eff : ndarray, shape (n_rows,) -- the `eff_index` column
    n_par : int
    """
    par_cols = [c for c in df_0.columns if c.startswith('par_')]
    return df_0[par_cols].values, df_0['eff_index'].values, len(par_cols)


def gap_aware_acf(residuals: pd.Series, max_lag: int) -> tuple:
    """
    Pairwise-complete sample autocorrelation of `residuals` -- a regularly-spaced
    daily series that may contain NaN at data gaps -- for lags 1..max_lag.

    `pd.plotting.autocorrelation_plot` on a NaN-dropped series concatenates
    non-adjacent days, so its lag-k is not lag-k in time. This instead pairs day
    `t` with day `t+k` only where both are non-NaN, generalising
    `uncertainty.estimate_ar1_rho`'s lag-1 adjacency handling to arbitrary lags.

    Returns
    -------
    lags : ndarray of int, 1..max_lag (clipped to len(residuals)-1)
    acf : ndarray of float, NaN where fewer than 2 valid pairs exist at that lag
    n_pairs : ndarray of int, the number of valid pairs used at each lag
    """
    values = residuals.to_numpy(dtype=np.float64)
    n = len(values)
    valid = ~np.isnan(values)

    max_lag = min(max_lag, max(n - 1, 0))
    lags = np.arange(1, max_lag + 1)
    acf = np.full(max_lag, np.nan)
    n_pairs = np.zeros(max_lag, dtype=np.int64)

    for i, k in enumerate(lags):
        pair_mask = valid[:n - k] & valid[k:]
        n_pairs[i] = pair_mask.sum()
        if n_pairs[i] > 1:
            a = values[:n - k][pair_mask]
            b = values[k:][pair_mask]
            if np.std(a) > 0 and np.std(b) > 0:
                acf[i] = np.corrcoef(a, b)[0, 1]

    return lags, acf, n_pairs


MONTH_NAMES = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')
SEASONS = (('Dec-Feb', (12, 1, 2)), ('Mar-May', (3, 4, 5)), ('Jun-Aug', (6, 7, 8)), ('Sep-Nov', (9, 10, 11)))
MIN_DAYS_MONTH = 10         # a month of one year counts if it has at least this many days with both values
MIN_DAYS_SEASON = 30
MIN_DAYS_YEAR = 120


def bias_by_month(dates, obs, sim) -> tuple:
    """
    Mean error (simulated - observed, °C) by calendar month, by season and over
    the whole year, with a 95% confidence interval.

    Daily errors are autocorrelated and the model can be off for a whole season,
    so days are not independent. Each period is therefore first averaged within
    each year. A period counts in a year if the dates cover all of its days (a
    record that starts or ends part-way through it covers only some), and at
    least MIN_DAYS_MONTH days of a month have both values (a season,
    MIN_DAYS_SEASON; a year, MIN_DAYS_YEAR). February counts as whole with 28
    days, so a noleap record's Februaries count. The
    bias is the mean of these yearly values and the interval is
    mean ± t(0.975, n_years - 1) · sd / sqrt(n_years); it needs at least two
    years. Seasons follow the calendar year (December counts with January and
    February of the same year).

    Returns
    -------
    table : DataFrame, one row per month, season and 'All year' (period, n_years,
        n_days, bias, ci95_lower, ci95_upper, rmse).
    yearly : DataFrame of the yearly values (period, year, n_days, bias).
    """
    from scipy.stats import t as student_t
    dates = pd.DatetimeIndex(dates)
    err = np.asarray(sim, dtype=np.float64) - np.asarray(obs, dtype=np.float64)
    ok = np.isfinite(err)
    df = pd.DataFrame({'year': dates.year[ok], 'month': dates.month[ok], 'err': err[ok]})
    # The (year, month) pairs whose every day is among the dates.
    present = pd.Series(1, index=pd.MultiIndex.from_arrays([dates.year, dates.month])).groupby(level=[0, 1]).size()
    whole = {(int(y), int(m)) for (y, m), n in present.items()
             if n >= (28 if m == 2 else pd.Period(year=int(y), month=int(m), freq='M').days_in_month)}
    groups = [(MONTH_NAMES[m - 1], (m,), MIN_DAYS_MONTH) for m in range(1, 13)]
    groups += [(name, months, MIN_DAYS_SEASON) for name, months in SEASONS]
    groups += [('All year', tuple(range(1, 13)), MIN_DAYS_YEAR)]
    rows, yearly = [], []
    for name, months, min_days in groups:
        sub = df[df.month.isin(months)]
        per_year = sub.groupby('year').err.agg(['size', 'mean'])
        covered = [y for y in per_year.index if all((int(y), m) in whole for m in months)]
        per_year = per_year[(per_year['size'] >= min_days) & per_year.index.isin(covered)]
        for year, r in per_year.iterrows():
            yearly.append({'period': name, 'year': int(year), 'n_days': int(r['size']), 'bias': float(r['mean'])})
        n = len(per_year)
        bias = float(per_year['mean'].mean()) if n else np.nan
        half = (float(student_t.ppf(0.975, n - 1) * per_year['mean'].std(ddof=1) / np.sqrt(n))
                if n >= 2 else np.nan)
        used = sub[sub.year.isin(per_year.index)]
        rows.append({'period': name, 'n_years': n, 'n_days': int(len(used)), 'bias': bias,
                     'ci95_lower': bias - half, 'ci95_upper': bias + half,
                     'rmse': float(np.sqrt(np.mean(used.err ** 2))) if len(used) else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(yearly, columns=['period', 'year', 'n_days', 'bias'])


def write_bias_by_month(dates, obs, sim, folder: str, name: str, title: str) -> pd.DataFrame:
    """Write `<name>.csv` (the table of `bias_by_month`) and `<name>.png`/`.pdf`: the mean error of each
    calendar month with its 95% interval, and each year's value. Returns the table."""
    table, yearly = bias_by_month(dates, obs, sim)
    table.round(4).to_csv(os.path.join(folder, f"{name}.csv"), index=False)
    months = table[table.period.isin(MONTH_NAMES)].reset_index(drop=True)
    if not months.n_years.any():
        return table
    x = np.arange(1, 13)
    fig, ax = plt.subplots(figsize=(18 / 2.54, 9 / 2.54))
    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    first = True
    for i, m in enumerate(MONTH_NAMES):
        ys = yearly.loc[yearly.period == m, 'bias'].to_numpy()
        if len(ys):
            ax.scatter(np.full(len(ys), x[i]) + np.linspace(-0.15, 0.15, len(ys)), ys, s=9, color='#56B4E9',
                       alpha=0.8, zorder=2, label='one year' if first else None)
            first = False
    has_ci = months.ci95_lower.notna()
    yerr = np.vstack([months.bias - months.ci95_lower, months.ci95_upper - months.bias])
    ax.errorbar(x[has_ci], months.bias[has_ci], yerr=yerr[:, has_ci], fmt='o', color='#0072B2', ecolor='#0072B2',
                elinewidth=1.4, capsize=3, markersize=5, zorder=3, label='mean over years, with 95% interval')
    ax.plot(x[~has_ci], months.bias[~has_ci], 'o', color='#0072B2', markersize=5, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(MONTH_NAMES)
    ax.set_ylabel('Simulated − measured (°C)')
    n_years = int(months.n_years.max())
    ax.set_title(f'{title}: mean error by month ({n_years} year{"s" if n_years != 1 else ""})')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(folder, f"{name}.png"), dpi=300)
    plt.savefig(os.path.join(folder, f"{name}.pdf"), dpi=300)
    plt.close()
    return table


def _on_one_side_of_new_year(chain_df: pd.DataFrame) -> pd.DataFrame:
    """The chain with a7, a time of year, as `config.unwrap_phase` gives it."""
    name = f"par_{PHASE_PARAM + 1}"
    return chain_df.assign(**{name: unwrap_phase(chain_df[name])}) if name in chain_df else chain_df


def parameter_summary(chain_df: pd.DataFrame, level: float = 90.0, parmin=None, parmax=None) -> pd.DataFrame:
    """
    Posterior mean, SD and central `level`% credible interval of each parameter in a
    DE-MCMC chain (`uncertainty_options.parameter_interval`). 'Significantly_Diff_From_Zero'
    is True when zero lies outside the central 95% credible interval of the chain, whatever
    `level` is: the Bayesian counterpart of a 5%-level test, not a p-value.

    It is None (blank in the file) where the comparison cannot come out both ways or means
    nothing: a7 (a time of year), and, given the calibration's bounds `parmin` and `parmax`
    (a1..a8), a parameter that was fixed or whose range does not extend to both sides of zero.
    With the usual range of a5 and a6, which starts at 0, every sample is positive and zero
    would always lie outside the interval, whatever the data say.
    """
    chain_df = _on_one_side_of_new_year(chain_df)

    def can_be_tested(col):
        if not col.startswith("par_"):
            return True
        j = int(col[4:]) - 1
        return j != PHASE_PARAM and (parmin is None or parmax is None or parmin[j] < 0 < parmax[j])

    rows = []
    for col in chain_df.columns:
        ci_lower, ci_upper = chain_df[col].quantile([0.5 - level / 200, 0.5 + level / 200])
        lo95, hi95 = chain_df[col].quantile([0.025, 0.975])
        rows.append({
            'Parameter': col,
            'Mean': chain_df[col].mean(),
            'StdDev': chain_df[col].std(),
            f'{level:g}%_CI_Lower': ci_lower,
            f'{level:g}%_CI_Upper': ci_upper,
            'Significantly_Diff_From_Zero': (not (lo95 <= 0 <= hi95)) if can_be_tested(col) else None,
        })
    return pd.DataFrame(rows)


def _envelope_on_dates(data: CommonData, dates) -> pd.DataFrame:
    """
    This run's prediction-interval envelope (MCMC for a calibration run, forward
    envelope for a FORWARD run), matched to `dates` by calendar date. Returns None
    if the envelope does not exist or covers none of `dates` -- e.g. a validation
    period, for which no envelope is computed.
    """
    kind = "Forward_Prediction_Envelopes" if data.runmode == 'FORWARD' else "MCMC_envelopes"
    env_file = os.path.join(data.folder, f"{kind}_{data.station}_{data.series}_{data.time_res}.csv")
    if not os.path.exists(env_file):
        return None
    env_df = pd.read_csv(env_file).replace(-999.0, np.nan)
    env_df.index = pd.to_datetime(env_df[['Year', 'Month', 'Day']])
    band = env_df.reindex(pd.DatetimeIndex(dates))
    if band['Twat_mod_lower'].notna().any():
        return band
    return None


# The fonts of the run's own figures, set for those figures only: a script that runs
# pyair2stream.run keeps its own matplotlib settings.
RUN_FIGURE_STYLE = {'font.family': 'serif',
                    'font.serif': ['Times New Roman'] + list(matplotlib.rcParamsDefault['font.serif']),
                    'font.size': 10, 'axes.labelsize': 10}


def post_process(data: CommonData, toll: float = None):
    """
    Analyzes and plots the results of the pyair2stream simulation.
    Replicates post_processing.m
    """
    with plt.rc_context(RUN_FIGURE_STYLE):
        return _post_process(data, toll)


def _post_process(data: CommonData, toll: float = None):
    if toll is None:
        # Acceptability threshold for the dotty-plot "good parameter set" region.
        # RMS is an unbounded error metric (lower = better), so `eff <= toll` with
        # toll=2.0 is a sensible absolute cutoff. NSE/KGE are bounded above by 1.0
        # (higher = better), so a shared toll=2.0 would require eff >= 2.0, which
        # is impossible and silently produced an empty "acceptable" region for
        # every NSE/KGE calibration. 0.5 follows the common Moriasi et al.
        # "satisfactory" NSE/KGE threshold used in hydrology.
        if data.fun_obj == 'RMS':
            toll = 2.0
        elif data.fun_obj == 'NSE':
            toll = 0.5
        elif data.fun_obj == 'KGE':
            toll = 0.5
        else:
            toll = 0.5

    # Colorblind barrier-free color palette
    orange = '#E69F00'
    blue = '#0072B2'
    light_blue = '#56B4E9'
    black = '#000000'

    # Output paths
    file_0 = os.path.join(data.folder, f"0_{data.runmode}_{data.fun_obj}_{data.station}_{data.series}_{data.time_res}.csv")
    file_cal = os.path.join(data.folder, f"2_{data.runmode}_{data.fun_obj}_{data.station}_{data.series}c_{data.time_res}.csv")
    file_val = os.path.join(data.folder, f"3_{data.runmode}_{data.fun_obj}_{data.station}_{data.series}v_{data.time_res}.csv")

    # 1a. Convergence Plots
    if os.path.exists(file_0):
        df_opt = pd.read_csv(file_0)

        if 'NSE' in df_opt.columns and 'R2' in df_opt.columns and 'MAE' in df_opt.columns:
            fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

            # Cumulative best for NSE and R2 (maximize)
            df_opt['cummax_nse'] = df_opt['NSE'].cummax()
            df_opt['cummax_r2'] = df_opt['R2'].cummax()

            # Cumulative best for MAE (minimize)
            df_opt['cummin_mae'] = df_opt['MAE'].cummin()

            x_vals = range(1, len(df_opt) + 1)

            axes[0].plot(x_vals, df_opt['NSE'], '.', color='lightgray', alpha=0.5, label='Evaluation NSE')
            axes[0].plot(x_vals, df_opt['cummax_nse'], '-', color='blue', linewidth=2, label='Cumulative Best NSE')
            axes[0].set_ylabel('NSE')
            axes[0].set_title('Optimization Convergence')
            axes[0].legend()

            axes[1].plot(x_vals, df_opt['R2'], '.', color='lightgray', alpha=0.5, label='Evaluation R2')
            axes[1].plot(x_vals, df_opt['cummax_r2'], '-', color='green', linewidth=2, label='Cumulative Best R2')
            axes[1].set_ylabel('R2')
            axes[1].legend()

            axes[2].plot(x_vals, df_opt['MAE'], '.', color='lightgray', alpha=0.5, label='Evaluation MAE')
            axes[2].plot(x_vals, df_opt['cummin_mae'], '-', color='red', linewidth=2, label='Cumulative Best MAE')
            axes[2].set_ylabel('MAE [°C]')
            axes[2].set_xlabel('Evaluation Number')
            axes[2].legend()

            plt.tight_layout()
            conv_pdf = os.path.join(data.folder, f"convergence_{data.runmode}_{data.fun_obj}_{data.station}.pdf")
            conv_png = os.path.join(data.folder, f"convergence_{data.runmode}_{data.fun_obj}_{data.station}.png")
            plt.savefig(conv_pdf, dpi=300)
            plt.savefig(conv_png, dpi=300)
            plt.close()

    # 1b. Dotty plots
    if os.path.exists(file_0):
        # Read the parameter tracking CSV
        df_0 = pd.read_csv(file_0)

        parset, eff, n_par = select_dotty_data(df_0)

        plot_data = False
        if len(eff) > 0:
            if data.fun_obj == 'RMS':
                eff = -eff
                valid_indices = np.where(eff <= toll)[0]
                if len(valid_indices) > 0:
                    parset = parset[valid_indices]
                    eff = eff[valid_indices]
                    plot_data = True

                if plot_data or len(eff) > 0:
                    best_eff = np.min(eff)
                    i_best = np.argmin(eff)
                    if plot_data:
                        plot_limits = [best_eff * 0.9, toll]
                    else:
                        plot_limits = [best_eff * 0.9, np.max(eff)]
                    plot_data = True # enable plotting even if fallback to all points
            else:
                valid_indices = np.where(eff >= toll)[0]
                if len(valid_indices) > 0:
                    parset = parset[valid_indices]
                    eff = eff[valid_indices]
                    plot_data = True

                if plot_data or len(eff) > 0:
                    best_eff = np.max(eff)
                    i_best = np.argmax(eff)
                    if plot_data:
                        plot_limits = [toll, best_eff * 1.1]
                    else:
                        plot_limits = [np.min(eff), best_eff * 1.1]
                    plot_data = True

        if plot_data:
            fig, axes = plt.subplots(2, 4, figsize=(18/2.54, 10/2.54))
            axes = axes.flatten()

            for i in range(8):
                # Hide panels beyond the number of parameter columns present.
                if i >= n_par:
                    axes[i].axis('off')
                    continue

                axes[i].plot(parset[:, i], eff, '.k', markersize=2)
                if len(parset) > 0:
                    axes[i].plot(parset[i_best, i], best_eff, '.', color=orange, markersize=10)

                axes[i].set_ylim(plot_limits)
                axes[i].set_xlabel(f'par{i+1}')

                if data.fun_obj == 'RMS':
                    axes[i].set_ylabel(f"{data.fun_obj} [\u00B0C]")
                else:
                    axes[i].set_ylabel(data.fun_obj)

            plt.tight_layout()
            dotty_pdf = os.path.join(data.folder, f"dottyplots_{data.runmode}_{data.fun_obj}_{data.station}.pdf")
            dotty_png = os.path.join(data.folder, f"dottyplots_{data.runmode}_{data.fun_obj}_{data.station}.png")
            plt.savefig(dotty_pdf, dpi=300)
            plt.savefig(dotty_png, dpi=300)
            plt.close()

    # 1c. MCMC Parameter Significance & Correlation
    chain_filename = os.path.join(data.folder, f"MCMC_chain_{data.station}_{data.series}_{data.time_res}.csv")
    if data.runmode == 'DE-MCMC' and os.path.exists(chain_filename):
        chain_df = pd.read_csv(chain_filename)

        level = float((data.uncertainty_options or {}).get('parameter_interval', 90.0))
        stats_df = parameter_summary(chain_df, level, data.parmin, data.parmax)
        sig_file = os.path.join(data.folder, f"parameter_significance_{data.runmode}_{data.station}.csv")
        stats_df.to_csv(sig_file, index=False)
        print(f"Saved parameter significance report to {sig_file}")

        # Parameter Correlation Matrix
        corr_matrix = _on_one_side_of_new_year(chain_df).corr()

        fig, ax = plt.subplots(figsize=(8, 6))
        cax = ax.matshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        fig.colorbar(cax)

        # Formatting
        ax.set_xticks(range(len(corr_matrix.columns)))
        ax.set_yticks(range(len(corr_matrix.columns)))
        ax.set_xticklabels(corr_matrix.columns, rotation=45)
        ax.set_yticklabels(corr_matrix.columns)

        # Add text annotations
        for i in range(len(corr_matrix.columns)):
            for j in range(len(corr_matrix.columns)):
                ax.text(j, i, f"{corr_matrix.iloc[i, j]:.2f}", ha='center', va='center', color='black' if abs(corr_matrix.iloc[i, j]) < 0.5 else 'white')

        ax.set_title("Parameter Correlation Matrix (MCMC Chain)", pad=20)
        plt.tight_layout()
        corr_pdf = os.path.join(data.folder, f"parameter_correlation_{data.runmode}_{data.station}.pdf")
        corr_png = os.path.join(data.folder, f"parameter_correlation_{data.runmode}_{data.station}.png")
        plt.savefig(corr_pdf, dpi=300)
        plt.savefig(corr_png, dpi=300)
        plt.close()

    # 2. Time-Series Plots
    def plot_series(file_path, title_prefix, output_name, filter_to_obs=True):
        """
        Helper to plot modeled vs. observed water temperatures from a CSV.

        Produces an overlaid time-series graph with a secondary axis for air
        temperature (if present), saving it as a PNG and PDF.

        Parameters
        ----------
        file_path : str
            Path to the output CSV containing the simulation data.
        title_prefix : str
            Prefix for the plot title (e.g., 'Calibration' or 'Validation').
        output_name : str
            Base name for the saved plot files (e.g., 'calibration_plot').
        filter_to_obs : bool, optional
            If True, only plot ranges where actual observations exist (defaults to True).
        """
        if not os.path.exists(file_path):
            return

        df = pd.read_csv(file_path)

        # The warm-up block is dropped when this file is written, so no positional slice is needed here any more.

        # Replace sentinel values with NaN
        df.replace(-999.0, np.nan, inplace=True)

        # Create datetime index
        dates = pd.to_datetime(df[['Year', 'Month', 'Day']])

        # The mean error by month uses the whole file: whether a month is covered depends on
        # the record, not on where its first and last scored days are.
        df_all, dates_all = df, dates
        if filter_to_obs:
            # Filter down the plotting range to the span of available observation data
            obs_valid_indices = np.where(df['Twat_obs_agg'].notna())[0]
            if len(obs_valid_indices) > 0:
                start_idx = obs_valid_indices[0]
                end_idx = obs_valid_indices[-1]
                df = df.iloc[start_idx:end_idx+1].copy()
                dates = dates.iloc[start_idx:end_idx+1].copy()

        # Calculate goodness of fit metrics
        # df has columns: 'Year', 'Month', 'Day', 'Tair', 'Twat_obs', 'Twat_mod', 'Twat_obs_agg', 'Twat_mod_agg', 'Q'
        valid_mask = df['Twat_obs_agg'].notna() & df['Twat_mod_agg'].notna()

        # Number of fitted parameters (k): the free ones for a calibration; for a
        # FORWARD run (parameters fitted elsewhere) all parameters the version uses.
        k = 0
        if data.runmode == 'FORWARD' and data.version in ACTIVE_PARAMS:
            k = len(ACTIVE_PARAMS[data.version])
        elif data.flag_par is not None and data.parmin is not None and data.parmax is not None:
            for j in range(len(data.flag_par)):
                if data.flag_par[j] and data.parmin[j] != data.parmax[j]:
                    k += 1

        aic = np.nan
        bic = np.nan

        if valid_mask.sum() > 0:
            obs = df.loc[valid_mask, 'Twat_obs_agg']
            mod = df.loc[valid_mask, 'Twat_mod_agg']
            n = len(obs)

            rmse = np.sqrt(np.mean((obs - mod)**2))
            mae = np.mean(np.abs(obs - mod))

            # NSE = 1 - SS_res/SS_tot. R2 = squared Pearson correlation between
            # simulated and observed (the same definition as the NSE/R2 columns
            # in 0_*.csv). NSE <= R2 always; they differ when the simulation is
            # biased or has the wrong amplitude.
            ss_res = np.sum((obs - mod)**2)
            ss_tot = np.sum((obs - np.mean(obs))**2)
            nse = 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan
            r2 = np.corrcoef(obs, mod)[0, 1] ** 2 if (n > 1 and np.std(obs) > 0 and np.std(mod) > 0) else np.nan

            # AIC and BIC calculation
            # Standard least-squares formulation (assuming normally distributed errors).
            # The +1 accounts for the estimated error variance as a parameter.
            if n > 0 and ss_res > 0:
                k_aic = k + 1
                aic = n * np.log(ss_res / n) + 2 * k_aic
                bic = n * np.log(ss_res / n) + k_aic * np.log(n)

            # Export Metrics Summary
            metrics_df = pd.DataFrame({
                'Metric': ['N', 'NSE', 'R2', 'RMSE', 'MAE', 'AIC', 'BIC'],
                'Value': [n, nse, r2, rmse, mae, aic, bic]
            })
            metrics_csv = os.path.join(data.folder, f"goodness_of_fit_{output_name}_{data.runmode}_{data.fun_obj}_{data.station}.csv")
            metrics_df.to_csv(metrics_csv, index=False)

            metrics_str = (f"\nNSE={nse:.3f}, R²={r2:.3f}, RMSE={rmse:.2f}°C, MAE={mae:.2f}°C (n={n})"
                           f"\nAIC={aic:.1f}, BIC={bic:.1f}") if (not np.isnan(nse) and not np.isnan(rmse)) else ""

            # Mean error by month and season, from the daily values (is the model off in one season?).
            # The unscored warm-up days (`warm_up` = 1: the first days of each gap-tolerant segment,
            # or of a file shorter than a year) are left out, as from the scores: the model is still
            # settling, and on a segment's first day it starts at the measurement.
            bias_obs = df_all['Twat_obs'].where(df_all['warm_up'] != 1) if 'warm_up' in df_all else df_all['Twat_obs']
            if output_name != "full_simulation" and (bias_obs.notna() & df_all['Twat_mod'].notna()).any():
                write_bias_by_month(dates_all, bias_obs, df_all['Twat_mod'], data.folder,
                                    f"bias_by_month_{output_name}_{data.runmode}_{data.fun_obj}_{data.station}",
                                    title_prefix)
        else:
            rmse = np.nan
            mae = np.nan
            r2 = np.nan
            metrics_str = ""

        fig, (ax, ax_res) = plt.subplots(2, 1, figsize=(18/2.54, 14/2.54), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)

        pi_val = (data.uncertainty_options or {}).get('prediction_interval', 90.0)
        band = _envelope_on_dates(data, dates)
        title_text = title_prefix if filter_to_obs else "Full simulation (all days with forcing data)"
        if band is not None:
            title_text += f" with {pi_val:g}% prediction interval"
        ax.set_title(f"{title_text}{metrics_str}")

        # Plot temperatures on primary y-axis
        l1 = ax.plot(dates, df['Tair'], '.', color=light_blue, label='Air temperature', markersize=2)
        l2 = ax.plot(dates, df['Twat_obs_agg'], '.', color=black, label='Observed water temperature', markersize=2)

        # If Twat_mod_agg is mostly NaN (like in forward projections where obs is missing), fallback to Twat_mod
        mod_series = df['Twat_mod_agg'] if df['Twat_mod_agg'].notna().sum() > 0 else df['Twat_mod']

        # We can also backfill/overlay Twat_mod for dates where aggregation failed but raw model ran
        mod_series = mod_series.combine_first(df['Twat_mod'])



        l3 = ax.plot(dates, mod_series, '.', color=orange, label='Simulated water temperature', markersize=2)

        ax.set_ylabel('Temperature [\u00B0C]')

        # Plot discharge on secondary y-axis
        ax2 = ax.twinx()
        l4 = ax2.plot(dates, df['Q'], '-', color='grey', alpha=0.3, label='Discharge (Q)', linewidth=1)
        ax2.set_ylabel('Discharge')
        ax2.set_ylim(bottom=0) # Discharge shouldn't be negative

        lines = l1 + l2 + l3 + l4
        if band is not None:
            ax.fill_between(dates, band['Twat_mod_lower'].values, band['Twat_mod_upper'].values,
                            color='green', alpha=0.3)
            import matplotlib.patches as mpatches
            lines.append(mpatches.Patch(color='green', alpha=0.3, label=f'{pi_val:g}% Prediction Interval'))

        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc='lower left', fontsize='small')

        # Residuals plot
        residuals = mod_series - df['Twat_obs_agg']
        ax_res.plot(dates, residuals, '.', color='purple', markersize=2, label='Residuals')
        ax_res.axhline(0, color='black', linewidth=1, linestyle='--')
        ax_res.set_ylabel('Residuals [\u00B0C]')
        ax_res.grid(True, alpha=0.3)

        ax_res.set_xlabel('Time')
        ax_res.xaxis.set_major_formatter(mdates.DateFormatter('%b-%y'))
        fig.autofmt_xdate()

        plt.tight_layout()
        pdf_path = os.path.join(data.folder, f"{output_name}_{data.runmode}_{data.fun_obj}_{data.station}.pdf")
        png_path = os.path.join(data.folder, f"{output_name}_{data.runmode}_{data.fun_obj}_{data.station}.png")
        plt.savefig(pdf_path, dpi=300)
        plt.savefig(png_path, dpi=300)
        if output_name == "forward_projection":
            plt.savefig(os.path.join(data.folder, "forward_projection.png"), dpi=300)
        plt.close()

        # Generate Residual Diagnostics Plot
        # Drop NaNs from residuals
        res_clean = residuals.dropna()
        if len(res_clean) > 0:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            # Histogram
            axes[0].hist(res_clean, bins=30, edgecolor='black', alpha=0.7)
            axes[0].set_title(f'Residuals Histogram ({output_name})')
            axes[0].set_xlabel('Residual [°C]')
            axes[0].set_ylabel('Frequency')

            # Q-Q plot
            import scipy.stats as stats
            stats.probplot(res_clean, dist="norm", plot=axes[1])
            axes[1].set_title(f'Normal Q-Q Plot ({output_name})')

            # Autocorrelation (ACF), computed gap-aware on the full (NaN-retaining)
            # residual series so lag-k pairs days k calendar days apart, not the
            # k-th and (k+1)-th surviving non-missing days.
            lags, acf_vals, n_pairs = gap_aware_acf(residuals, max_lag=50)
            if len(lags) > 0:
                axes[2].bar(lags, acf_vals, width=0.8, color='steelblue')
                axes[2].axhline(0, color='black', linewidth=0.8)
                valid_n = n_pairs[n_pairs > 1]
                if len(valid_n) > 0:
                    band = 1.96 / np.sqrt(float(valid_n.min()))
                    axes[2].axhline(band, color='red', linestyle='--', linewidth=0.8)
                    axes[2].axhline(-band, color='red', linestyle='--', linewidth=0.8)
                axes[2].set_xlim([0, len(lags)])
                axes[2].set_xlabel(
                    f'Lag (days) -- {int(n_pairs[0])} valid pairs at lag 1, '
                    f'{int(n_pairs.min())}-{int(n_pairs.max())} across all lags shown'
                )
            axes[2].set_title(f'Autocorrelation ({output_name})')

            plt.tight_layout()
            diag_pdf = os.path.join(data.folder, f"residual_diagnostics_{output_name}_{data.runmode}_{data.fun_obj}_{data.station}.pdf")
            diag_png = os.path.join(data.folder, f"residual_diagnostics_{output_name}_{data.runmode}_{data.fun_obj}_{data.station}.png")
            plt.savefig(diag_pdf, dpi=300)
            plt.savefig(diag_png, dpi=300)
            plt.close()

        # Generate Predicted vs Measured (Q-Q type plot)
        obs = df['Twat_obs_agg']
        mod = mod_series
        mask = obs.notna() & mod.notna()
        if mask.sum() > 0:
            obs_clean = obs[mask]
            mod_clean = mod[mask]

            fig, ax = plt.subplots(figsize=(6, 6))
            ax.scatter(obs_clean, mod_clean, c='blue', s=5, alpha=0.5, label='Predicted vs Measured')

            # 1:1 line
            min_val = min(obs_clean.min(), mod_clean.min())
            max_val = max(obs_clean.max(), mod_clean.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'k--', label='1:1 line')

            ax.set_xlabel('Measured Temperature [\u00B0C]')
            ax.set_ylabel('Predicted Temperature [\u00B0C]')
            ax.set_title(f'Predicted vs Measured ({output_name})')
            ax.legend()
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            qq_pdf = os.path.join(data.folder, f"predicted_vs_measured_{output_name}_{data.runmode}_{data.fun_obj}_{data.station}.pdf")
            qq_png = os.path.join(data.folder, f"predicted_vs_measured_{output_name}_{data.runmode}_{data.fun_obj}_{data.station}.png")
            plt.savefig(qq_pdf, dpi=300)
            plt.savefig(qq_png, dpi=300)
            plt.close()

    if data.runmode == 'FORWARD' and not os.path.exists(file_cal):
        # We plot directly from the arrays since FORWARD mode might not save a CSV by default
        fig, ax = plt.subplots(figsize=(18/2.54, 10/2.54))

        # When pure FORWARD, dates might be full of zeros from initialized array
        # Let's clip to actual data.n_tot if needed, though they should be filled by IO
        df_dates = pd.DataFrame({'year': data.date[:, 0], 'month': data.date[:, 1], 'day': data.date[:, 2]})
        # The warm-up block is marked with Year=-999 by read_Tseries, so this mask
        # already excludes it -- no separate positional [365:] slice is needed or
        # correct here. (data.date/Tair/Twat_mod/Q are the live in-memory arrays,
        # still full-length, unlike the on-disk CSVs.)
        valid_dates_mask = df_dates['year'] > 0
        df_dates = df_dates[valid_dates_mask]
        dates = pd.to_datetime(df_dates)

        Tair = data.Tair[valid_dates_mask]
        Twat_mod = data.Twat_mod[valid_dates_mask]
        Q = data.Q[valid_dates_mask]

        # Replace sentinel values with NaN so they break the plot line rather than dropping to -999.0
        Tair = np.where(Tair == -999.0, np.nan, Tair)
        Twat_mod = np.where(Twat_mod == -999.0, np.nan, Twat_mod)
        Q = np.where((Q == -999.0) | (Q <= 0.0), np.nan, Q)

        l1 = ax.plot(dates, Tair, '.', color=light_blue, label='Air temperature', markersize=2)

        pi_val = (data.uncertainty_options or {}).get('prediction_interval', 90.0)
        band = _envelope_on_dates(data, dates)
        l_env = []
        if band is not None:
            ax.set_title(f"Forward projection with {pi_val:g}% prediction interval")
            l_env = [ax.fill_between(dates, band['Twat_mod_lower'].values, band['Twat_mod_upper'].values,
                                     color='green', alpha=0.3, label=f'{pi_val:g}% Prediction Interval')]
            if 'Twat_mod_lower_conformal' in band:
                l_env += ax.plot(dates, band['Twat_mod_lower_conformal'].values, '--', color='green', linewidth=0.8,
                                 label=f'{pi_val:g}% interval with conformal margin')
                ax.plot(dates, band['Twat_mod_upper_conformal'].values, '--', color='green', linewidth=0.8)
        else:
            ax.set_title("Forward projection")

        l3 = ax.plot(dates, Twat_mod, '-', color=orange, label='Simulated water temperature', linewidth=1.5)

        ax.set_xlabel('Time')
        ax.set_ylabel('Temperature [°C]')

        ax2 = ax.twinx()
        l4 = ax2.plot(dates, Q, '-', color='grey', alpha=0.3, label='Discharge (Q)', linewidth=1)
        ax2.set_ylabel('Discharge')
        ax2.set_ylim(bottom=0)

        lines = l1 + l3 + l4
        if l_env:
            import matplotlib.patches as mpatches
            pi_val = (data.uncertainty_options or {}).get('prediction_interval', 90.0)
            proxy = mpatches.Patch(color='green', alpha=0.3, label=f'{pi_val:g}% Prediction Interval')
            lines.append(proxy)
            lines += l_env[1:]          # the conformal interval's line, if any

        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc='lower left', fontsize='small')

        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b-%y'))
        fig.autofmt_xdate()
        plt.tight_layout()
        plt.savefig(os.path.join(data.folder, "forward_projection.png"), dpi=300)
        plt.close()
    else:
        cal_label = "Forward Projection" if data.runmode == 'FORWARD' else "Calibration"
        cal_name = "forward_projection" if data.runmode == 'FORWARD' else "calibration"
        plot_series(file_cal, cal_label, cal_name)
        plot_series(file_cal, "Full Simulation", "full_simulation", filter_to_obs=False)
        plot_series(file_val, "Validation", "validation")
