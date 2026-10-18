"""
Sensitivity analysis for pyair2stream.

This module implements One-At-A-Time (OAT) local sensitivity analysis to evaluate
how perturbations in individual parameters affect the simulated water temperatures.
"""

import os
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt

from .config import CommonData
from .model import call_model, warn_on_stability, check_numerical_divergence, _divergence_bad_mask
from .io import read_Tseries

def sensitivity_analysis(data: CommonData):
    """
    One-at-a-time (OAT) local sensitivity analysis around the best-fit parameters.

    Each active parameter a_j is moved to a_j + delta and a_j - delta (clipped to
    its bounds), with delta = p% of the parameter's own value ('value' mode) or of
    its bound range ('range' mode), for each p in `sensitivity_perturbations`. The
    index is

        index = mean|Tw(a_j + delta) - Tw(a_j - delta)| * scale / (actual step)

    (mean over observed, scored days; scale = |a_j| or the bound range; actual
    step = 2*delta unless clipped). It is the change in simulated water
    temperature (degC) per 100% change of the parameter ('value') or per one
    full bound range ('range'). For a p% change, multiply the index by p/100.
    """
    perturbations = data.sensitivity_perturbations if data.sensitivity_perturbations else [1.0]
    # 'value' (default) matches every prior release: delta scales with the parameter's
    # own calibrated value. 'range' scales with (parmax - parmin) instead -- comparable
    # across parameters and immune to the near-zero-value problem, but not backward
    # compatible, so it is opt-in.
    perturbation_mode = getattr(data, 'sensitivity_perturbation_mode', 'value')
    mode_desc = "each parameter's own calibrated value" if perturbation_mode == 'value' else "each parameter's bound range (parmax - parmin)"
    print(f"Starting Local Sensitivity Analysis (perturbations = {perturbations}% of {mode_desc})...")

    n_par = 8
    sensitivities = []

    # Restore the calibration data. read_Tseries also rebuilds data.segments/eval_mask
    # for it -- a previous `data.segments is None` cache here masked a
    # confirmed bug where a FORWARD-mode validation run's stale segments survived into
    # the sensitivity analysis.
    read_Tseries(data, 'c')

    # Ensure baseline is run
    data.par[:] = data.par_best[:]
    warn_on_stability(data, error_fraction=data.stability_error_fraction)
    call_model(data)
    check_numerical_divergence(data, max_plausible_twat=data.max_plausible_twat)

    # Determine valid indices based on where we actually have reliable water temperature
    # observations AND where the model was validly evaluated.
    obs_mask = (data.Twat_obs != -999.0)
    if data.eval_mask is not None:
        valid_mask = data.eval_mask & obs_mask
    else:
        valid_mask = obs_mask

    if data.gap_tolerant and data.segments is not None:
        for start, end in data.segments:
            # Drop warmup_drop_days from the beginning of each segment
            drop_end = min(start + data.warmup_drop_days, end + 1)
            valid_mask[start:drop_end] = False
    else:
        # Standard runs always prepend exactly 365 days of warmup data
        valid_mask[:365] = False

    for delta_pct in perturbations:
        for j in range(n_par):
            if not data.flag_par[j]:
                # Parameter is inactive
                sensitivities.append({
                    "Parameter": f"par_{j+1}",
                    "Perturbation_%": delta_pct,
                    "Sensitivity_Index": np.nan,
                    "Status": "Inactive"
                })
                continue

            param_range = data.parmax[j] - data.parmin[j]
            if param_range <= 0:
                sensitivities.append({
                    "Parameter": f"par_{j+1}",
                    "Perturbation_%": delta_pct,
                    "Sensitivity_Index": 0.0,
                    "Status": "Fixed"
                })
                continue

            if perturbation_mode == 'range':
                base_scale = param_range
            else:
                # Use the actual parameter value to determine scale, with a fallback for exactly zero
                base_scale = abs(data.par_best[j])
                if base_scale < 1e-4:
                    base_scale = 1e-4

            delta = (delta_pct / 100.0) * base_scale

            # Central difference bounded by parameter ranges
            p_plus = data.par_best[j] + delta
            p_minus = data.par_best[j] - delta

            # Track whether clipping made the difference one-sided (only one side hit a
            # bound): the estimate is then first-order rather than second-order, which
            # is worth flagging rather than silently reporting as a normal "Active" row.
            plus_clipped = p_plus > data.parmax[j]
            minus_clipped = p_minus < data.parmin[j]
            one_sided_clip = plus_clipped != minus_clipped

            if plus_clipped:
                p_plus = data.parmax[j]
            if minus_clipped:
                p_minus = data.parmin[j]

            actual_delta = p_plus - p_minus
            if actual_delta <= 0:
                sensitivities.append({
                    "Parameter": f"par_{j+1}",
                    "Perturbation_%": delta_pct,
                    "Sensitivity_Index": 0.0,
                    "Status": "Fixed"
                })
                continue

            # Run plus
            data.par[:] = data.par_best[:]
            data.par[j] = p_plus
            data.Twat_mod[:] = -999.0
            call_model(data)
            twat_plus = data.Twat_mod.copy()

            # Run minus
            data.par[:] = data.par_best[:]
            data.par[j] = p_minus
            data.Twat_mod[:] = -999.0
            call_model(data)
            twat_minus = data.Twat_mod.copy()

            # Compute mean absolute difference in the time series per unit change in normalized parameter
            # We filter out physically impossible temperatures that occur when RK4 numerical instability explodes
            # due to perturbed parameter scaling terms (like p4) crossing an instability threshold.
            plus_bad = _divergence_bad_mask(twat_plus, data.max_plausible_twat)
            minus_bad = _divergence_bad_mask(twat_minus, data.max_plausible_twat)
            stable_mask = valid_mask & (~plus_bad) & (~minus_bad)

            excluded_runs = valid_mask.sum() - stable_mask.sum()
            if excluded_runs > 0:
                print(f"Warning: Perturbing par_{j+1} by {delta_pct}% caused numerical divergence. Excluded {excluded_runs} simulation steps.")

            if stable_mask.sum() > 0:
                diff = np.abs(twat_plus[stable_mask] - twat_minus[stable_mask])
                mean_diff = np.mean(diff)
                # Normalize sensitivity index based on the parameter's actual scale
                sens_index = mean_diff / (actual_delta / base_scale)
            else:
                sens_index = np.nan

            sensitivities.append({
                "Parameter": f"par_{j+1}",
                "Perturbation_%": delta_pct,
                "Sensitivity_Index": sens_index,
                "Status": "Bounded" if one_sided_clip else "Active"
            })

    # Restore best parameters
    data.par[:] = data.par_best[:]
    call_model(data)

    # Save to CSV
    df_sens = pd.DataFrame(sensitivities)
    out_csv = os.path.join(data.folder, f"sensitivity_{data.runmode}_{data.fun_obj}_{data.station}.csv")
    df_sens.to_csv(out_csv, index=False)

    # Plotting
    _plot_sensitivity(data, df_sens)

    print(f"Sensitivity analysis completed. Results saved to {out_csv}")

    return df_sens

def _plot_sensitivity(data: CommonData, df_sens: pd.DataFrame):
    from .post_processing import RUN_FIGURE_STYLE
    with plt.rc_context(RUN_FIGURE_STYLE):     # for this figure only
        return _draw_sensitivity(data, df_sens)


def _draw_sensitivity(data: CommonData, df_sens: pd.DataFrame):
    """
    Generate a bar chart of the parameter sensitivities.

    Creates a plot (`sensitivity_analysis.png`) displaying the mean absolute
    change in water temperature caused by perturbing each active parameter.

    Parameters
    ----------
    data : CommonData
        The global configuration and path data.
    df_sens : pd.DataFrame
        Dataframe containing sensitivity metrics generated by the core
        `sensitivity_analysis` function.
    """
    # Include both plain "Active" rows and "Bounded" rows (one-sided-clipped but
    # still a valid, if first-order, estimate) -- only "Fixed"/"Inactive" rows
    # (no perturbation actually applied) are excluded from the chart.
    df_active = df_sens[df_sens['Status'].isin(['Active', 'Bounded'])].copy()
    if df_active.empty:
        return

    fig, ax = plt.subplots(figsize=(12/2.54, 8/2.54))

    parameters = df_active['Parameter'].unique()
    perturbations = df_active['Perturbation_%'].unique()

    x = np.arange(len(parameters))
    width = 0.8 / len(perturbations)

    colors = ['#56B4E9', '#E69F00', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7']

    for i, pert in enumerate(perturbations):
        subset = df_active[df_active['Perturbation_%'] == pert]
        # Ensure alignment with parameters
        subset = subset.set_index('Parameter').reindex(parameters).reset_index()

        offset = (i - len(perturbations) / 2 + 0.5) * width
        ax.bar(x + offset, subset['Sensitivity_Index'], width, label=f'{pert}%', color=colors[i % len(colors)])

    # State the normalisation explicitly: the index is a mean absolute change in
    # simulated water temperature per unit of *normalized* perturbation, and that
    # normalization differs by mode -- it is not simply an absolute degC scale.
    mode = getattr(data, 'sensitivity_perturbation_mode', 'value')
    norm_desc = "100% change in parameter" if mode == 'value' else "one bound range"
    ax.set_ylabel(f'Sensitivity index [\u00B0C per {norm_desc}]')
    ax.set_title('Local Parameter Sensitivity')
    ax.set_xticks(x)
    ax.set_xticklabels(parameters, rotation=45)
    if len(perturbations) > 1:
        ax.legend(title="Perturbation")

    plt.tight_layout()

    out_pdf = os.path.join(data.folder, f"sensitivity_{data.runmode}_{data.fun_obj}_{data.station}.pdf")
    out_png = os.path.join(data.folder, f"sensitivity_{data.runmode}_{data.fun_obj}_{data.station}.png")

    plt.savefig(out_pdf, dpi=300)
    plt.savefig(out_png, dpi=300)
    plt.close()


def compute_monthly_sensitivity(dates, air_temp, water_temp, flow, ta_window=3, detrend_month=True, min_samples=15):
    """
    Compute monthly standardized regression sensitivity of water temperature to air temperature and flow.

    Parameters
    ----------
    dates : array-like
        Dates corresponding to the daily series.
    air_temp : array-like
        Daily air temperature series (°C).
    water_temp : array-like
        Daily water temperature series (°C).
    flow : array-like
        Daily river discharge series (m³/s).
    ta_window : int, default 3
        Trailing rolling window (days) for air temperature to capture short-term thermal memory.
    detrend_month : bool, default True
        Whether to remove intra-month linear day-of-year trends before standardizing.
    min_samples : int, default 15
        Minimum valid daily observations required in a month to fit the OLS regression.

    Returns
    -------
    pandas.DataFrame
        DataFrame indexed by month (1 to 12) with columns:
        ['month_name', 'n_samples', 'beta_ta', 'beta_ta_ci', 'beta_q', 'beta_q_ci', 'r2', 'flow_dominance_pct']
    """
    df = pd.DataFrame({
        'date': pd.to_datetime(dates),
        'T_air': np.asarray(air_temp, dtype=float),
        'T_water': np.asarray(water_temp, dtype=float),
        'Q': np.asarray(flow, dtype=float)
    })

    # Filter sentinel missing values (-999.0)
    df.loc[df['T_air'] == -999.0, 'T_air'] = np.nan
    df.loc[df['T_water'] == -999.0, 'T_water'] = np.nan
    df.loc[df['Q'] == -999.0, 'Q'] = np.nan

    df = df.dropna(subset=['date']).sort_values('date').reset_index(drop=True)

    # Short-term thermal memory (rolling mean of T_air on continuous series)
    if ta_window > 1:
        df['T_air_proc'] = df['T_air'].rolling(window=ta_window, min_periods=ta_window).mean()
    else:
        df['T_air_proc'] = df['T_air']

    # Filter out missing values and non-positive discharge
    valid_mask = (
        df['T_air_proc'].notna() &
        df['T_water'].notna() &
        df['Q'].notna() &
        (df['Q'] > 0)
    )
    df_valid = df[valid_mask].copy()

    # Log-transform flow
    df_valid['q'] = np.log(df_valid['Q'])
    df_valid['month'] = df_valid['date'].dt.month
    df_valid['doy'] = df_valid['date'].dt.dayofyear

    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    results = []

    for m in range(1, 13):
        m_name = month_names[m - 1]
        m_sub = df_valid[df_valid['month'] == m].copy()
        n_obs = len(m_sub)

        if n_obs < min_samples:
            results.append({
                'month': m,
                'month_name': m_name,
                'n_samples': n_obs,
                'beta_ta': np.nan,
                'beta_ta_ci': np.nan,
                'beta_q': np.nan,
                'beta_q_ci': np.nan,
                'r2': np.nan,
                'flow_dominance_pct': np.nan
            })
            continue

        tw = m_sub['T_water'].to_numpy(dtype=float).copy()
        ta = m_sub['T_air_proc'].to_numpy(dtype=float).copy()
        q = m_sub['q'].to_numpy(dtype=float).copy()
        doy = m_sub['doy'].to_numpy(dtype=float).copy()

        # Within-month linear detrending against Day-of-Year
        if detrend_month:
            for arr in (tw, ta, q):
                if np.std(doy) > 0:
                    slope, intercept = np.polyfit(doy, arr, 1)
                    arr -= (slope * doy + intercept)

        # Z-score standardization
        std_tw = np.std(tw, ddof=1)
        std_ta = np.std(ta, ddof=1)
        std_q = np.std(q, ddof=1)

        if std_tw == 0 or std_ta == 0 or std_q == 0 or np.isnan(std_tw) or np.isnan(std_ta) or np.isnan(std_q):
            results.append({
                'month': m,
                'month_name': m_name,
                'n_samples': n_obs,
                'beta_ta': np.nan,
                'beta_ta_ci': np.nan,
                'beta_q': np.nan,
                'beta_q_ci': np.nan,
                'r2': np.nan,
                'flow_dominance_pct': np.nan
            })
            continue

        y = (tw - np.mean(tw)) / std_tw
        x_ta = (ta - np.mean(ta)) / std_ta
        x_q = (q - np.mean(q)) / std_q

        X = np.column_stack([x_ta, x_q])

        try:
            beta, residuals_sum, rank, s = np.linalg.lstsq(X, y, rcond=None)
            e = y - X @ beta
            sse = np.sum(e ** 2)
            sst = np.sum(y ** 2)
            r2 = float(np.clip(1.0 - (sse / sst if sst > 0 else 0.0), 0.0, 1.0))

            # Residual lag-1 autocorrelation for effective sample size (N_eff)
            m_sub_sorted = m_sub.sort_values('date').copy()
            m_sub_sorted['res'] = e
            # Find consecutive calendar day pairs
            date_diff = m_sub_sorted['date'].diff().dt.days
            consec_mask = (date_diff == 1)

            res_curr = m_sub_sorted['res'][consec_mask].to_numpy()
            res_prev = m_sub_sorted['res'].shift(1)[consec_mask].to_numpy()

            if len(res_curr) >= 2 and np.std(res_curr) > 0 and np.std(res_prev) > 0:
                r1 = float(np.corrcoef(res_prev, res_curr)[0, 1])
                if np.isnan(r1) or r1 < 0.0:
                    r1 = 0.0
                elif r1 >= 0.99:
                    r1 = 0.99
            else:
                r1 = 0.0

            n_eff = float(n_obs * (1.0 - r1) / (1.0 + r1))
            df_obs = max(1.0, n_obs - 2.0)
            df_eff = max(2.0, n_eff - 2.0)

            xtx_inv = np.linalg.inv(X.T @ X)
            # Correct SE scaling for effective sample size N_eff:
            # Residual variance s^2 = sse / df_obs.
            # OLS covariance matrix is s^2 * (X^T X)^(-1).
            # Autocorrelation adjusts variance by factor (N_obs / N_eff).
            se_scale = np.sqrt((sse / df_obs) * np.diagonal(xtx_inv) * (n_obs / n_eff))

            t_crit = float(stats.t.ppf(0.975, df=df_eff))
            ci = t_crit * se_scale

            b_ta, b_q = float(beta[0]), float(beta[1])
            ci_ta, ci_q = float(ci[0]), float(ci[1])

            denom = abs(b_ta) + abs(b_q)
            dom_pct = float((abs(b_q) / denom * 100.0) if denom > 0 else 0.0)

            results.append({
                'month': m,
                'month_name': m_name,
                'n_samples': n_obs,
                'beta_ta': b_ta,
                'beta_ta_ci': ci_ta,
                'beta_q': b_q,
                'beta_q_ci': ci_q,
                'r2': r2,
                'flow_dominance_pct': dom_pct
            })
        except np.linalg.LinAlgError:
            results.append({
                'month': m,
                'month_name': m_name,
                'n_samples': n_obs,
                'beta_ta': np.nan,
                'beta_ta_ci': np.nan,
                'beta_q': np.nan,
                'beta_q_ci': np.nan,
                'r2': np.nan,
                'flow_dominance_pct': np.nan
            })

    res_df = pd.DataFrame(results).set_index('month')
    return res_df


def plot_monthly_sensitivity(sensitivity_df, ax=None, save_path=None):
    """
    Plot publication-grade monthly standardized sensitivity coefficients and R² overlay.

    Parameters
    ----------
    sensitivity_df : pandas.DataFrame
        DataFrame generated by `compute_monthly_sensitivity`.
    ax : matplotlib.axes.Axes, optional
        Target Matplotlib Axes. If None, a new figure and axes are created.
    save_path : str, optional
        File path to save the generated figure.

    Returns
    -------
    tuple
        (fig, ax) Matplotlib Figure and primary Axes objects.
    """
    df = sensitivity_df.copy()
    months = df['month_name'].tolist()
    x = np.arange(len(months))
    width = 0.35

    color_ta = '#d95f02'  # warm red/orange
    color_q = '#1f78b4'   # cool blue
    color_r2 = '#52514e'  # dark grey

    if ax is None:
        fig, ax1 = plt.subplots(figsize=(8.5, 4.2))
    else:
        fig = ax.figure
        ax1 = ax

    # Horizontal zero line
    ax1.axhline(0, color='#898781', linestyle='--', linewidth=0.8, zorder=1)

    # Bars for Beta_Ta and Beta_Q
    bars1 = ax1.bar(
        x - width / 2, df['beta_ta'], width,
        yerr=df['beta_ta_ci'], capsize=3, label=r'$\beta_{T_a}$ (Air Temp)',
        color=color_ta, edgecolor='none', alpha=0.9, zorder=2,
        error_kw={'ecolor': '#0b0b0b', 'lw': 1, 'capthick': 1}
    )
    bars2 = ax1.bar(
        x + width / 2, df['beta_q'], width,
        yerr=df['beta_q_ci'], capsize=3, label=r'$\beta_Q$ (Log-Flow)',
        color=color_q, edgecolor='none', alpha=0.9, zorder=2,
        error_kw={'ecolor': '#0b0b0b', 'lw': 1, 'capthick': 1}
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(months)
    ax1.set_ylabel('Standardized Sensitivity Coefficient ' + r'($\beta$)', color='#0b0b0b')
    ax1.set_xlabel('Month', color='#0b0b0b')

    # Secondary Y-axis for R²
    ax2 = ax1.twinx()
    line_r2 = ax2.plot(
        x, df['r2'], color=color_r2, linestyle='--', marker='o',
        linewidth=1.5, markersize=5, label=r'Monthly $R^2$', zorder=4
    )
    ax2.set_ylabel(r'Explained Variance ($R^2$)', color=color_r2)
    ax2.set_ylim(-0.05, 1.05)

    # Styling
    ax1.spines['top'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax1.spines['left'].set_color('#c3c2b7')
    ax1.spines['bottom'].set_color('#c3c2b7')
    ax2.spines['right'].set_color('#c3c2b7')

    ax1.tick_params(colors='#c3c2b7', labelcolor='#52514e')
    ax2.tick_params(colors='#c3c2b7', labelcolor='#52514e')
    ax1.grid(True, axis='y', color='#e1e0d9', linewidth=0.6, alpha=0.7)

    # Combine legends from both axes
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        handles1 + handles2, labels1 + labels2,
        loc='upper center', bbox_to_anchor=(0.5, -0.15),
        ncol=3, frameon=False, fontsize=9
    )

    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig, ax1
