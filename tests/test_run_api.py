"""
pyair2stream.run(), the run summary (summary.md) and the gap-filled water temperature files.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

import pyair2stream
from pyair2stream.io import read_calibration, read_Tseries
from pyair2stream.results import capture_output, messages_from

BOUNDS = {'min': [-5, -5, -5, -1, 0, 0, 0, -1], 'max': [15, 1.5, 5, 1, 20, 10, 1, 5]}


def _csv(path, start='2015-01-01', n_days=1096, seed=0, drop=None):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days, freq='D')
    doy = dates.day_of_year.values
    df = pd.DataFrame({
        'Date': dates.strftime('%Y-%m-%d'),
        'T_air': 10 + 8 * np.sin(2 * np.pi * (doy - 110) / 365) + rng.normal(0, 2, n_days),
        'T_water': 10 + 6 * np.sin(2 * np.pi * (doy - 125) / 365) + rng.normal(0, 0.5, n_days),
        'Discharge': np.exp(1.5 + 0.5 * np.sin(2 * np.pi * (doy - 60) / 365) + rng.normal(0, 0.3, n_days)),
    })
    if drop is not None:
        df.loc[drop, 'T_water'] = np.nan
    df.to_csv(path, index=False)
    return df


def _config(tmp_path, **kw):
    cfg = {'project_name': 'p', 'station_name': 'S', 'series': 'c', 'time_resolution': '1d',
           'version': 5, 'objective_function': 'NSE', 'integrator': 'CRN', 'run_mode': 'DE',
           'random_seed': 1, 'optimization': {'n_run': 3, 'n_particles': 3}, 'parameter_bounds': BOUNDS,
           'paths': {'input_data': str(tmp_path / 'cal.csv'), 'output_dir': str(tmp_path / 'out')}}
    cfg.update(kw)
    return cfg


def test_read_calibration_accepts_a_dict(tmp_path):
    _csv(tmp_path / 'cal.csv')
    cfg = _config(tmp_path)
    data = read_calibration(cfg)
    assert data.version == 5 and data.runmode == 'DE'
    assert cfg['paths']['output_dir'] == str(tmp_path / 'out')      # the caller's dict is not changed


def test_run_returns_the_results_and_writes_summary_and_filled_series(tmp_path, capsys):
    missing = list(range(200, 230))                                    # a month without water temperature
    _csv(tmp_path / 'cal.csv', drop=missing)
    _csv(tmp_path / 'val.csv', start='2018-01-01', seed=1)
    cfg = _config(tmp_path, paths={'input_data': str(tmp_path / 'cal.csv'),
                                   'validation_data': str(tmp_path / 'val.csv'),
                                   'output_dir': str(tmp_path / 'out')})
    result = pyair2stream.run(cfg, verbose=False)
    assert capsys.readouterr().out == ''                               # verbose=False prints nothing

    assert result.output_dir == str(tmp_path / 'out')
    assert result.run_mode == 'DE' and result.version == 5
    assert set(result.parameters) == {'a1', 'a2', 'a3', 'a6', 'a7'}  # version 5's parameters only
    assert np.allclose(list(result.parameters.values()),
                       [result.data.par_best[j] for j in (0, 1, 2, 5, 6)])
    assert {'calibration', 'validation'} <= set(result.scores)
    gof = pd.read_csv(os.path.join(result.output_dir, 'goodness_of_fit_validation_DE_NSE_S.csv'))
    assert result.scores['validation']['RMSE'] == pytest.approx(float(gof.set_index('Metric').Value['RMSE']))

    summary = open(result.summary, encoding='utf-8').read()
    assert result.summary == os.path.join(result.output_dir, 'summary.md') and 'summary.md' in result.files
    for heading in ('## Settings', '## Data', '## How well the model fits', '## Parameters',
                    '## Warnings and notes', '## Output files'):
        assert heading in summary
    assert f"{result.scores['validation']['RMSE']:.2f}" in summary

    # The same page as HTML, with every figure embedded, and summary.md showing and linking them.
    page = open(os.path.join(result.output_dir, 'summary.html'), encoding='utf-8').read()
    assert 'summary.html' in result.files and page.startswith('<!doctype html>')
    assert '<h2>How well the model fits</h2>' in page and f"{result.scores['validation']['RMSE']:.2f}" in page
    figures = [f for f in result.files if f.endswith('.png')]
    assert figures and page.count('<img src="data:image/png;base64,') == len(figures)
    assert all(f"]({f})" in summary for f in figures)

    filled = pd.read_csv(os.path.join(result.output_dir, 'filled_water_temperature_calibration.csv'),
                         parse_dates=['Date'])
    assert len(filled) == 1096
    gap = filled.iloc[missing]
    assert (gap.source == 'model').all() and gap.T_water_measured.isna().all()
    assert np.allclose(gap.T_water_filled, gap.T_water_model)
    kept = filled.drop(index=missing)
    assert (kept.source == 'measured').all()
    assert np.allclose(kept.T_water_filled, kept.T_water_measured)
    assert os.path.exists(os.path.join(result.output_dir, 'filled_water_temperature_validation.csv'))


def test_run_records_warnings_and_notes(tmp_path):
    _csv(tmp_path / 'cal.csv')
    _csv(tmp_path / 'val.csv', start='2016-01-01', seed=1)     # overlaps the calibration years
    cfg = _config(tmp_path, paths={'input_data': str(tmp_path / 'cal.csv'),
                                   'validation_data': str(tmp_path / 'val.csv'),
                                   'output_dir': str(tmp_path / 'out')})
    result = pyair2stream.run(cfg, verbose=False)
    overlap = [m for m in result.messages if 'calibration file' in m and m.startswith('Warning')]
    assert overlap, result.messages
    assert overlap[0] in open(result.summary, encoding='utf-8').read()


def test_run_raises_instead_of_exiting(tmp_path):
    with pytest.raises(FileNotFoundError):
        pyair2stream.run(str(tmp_path / 'missing.yaml'), verbose=False)


def test_dropped_segment_warnings_are_counted():
    lines = ["Warning: Dropped segment (400, 410) of length 11 days (min_segment_days=30)",
             "Note: something", "Warning: Dropped segment (500, 505) of length 6 days (min_segment_days=30)",
             "Note: something", "an ordinary line"]
    messages = messages_from(lines)
    assert messages[0].startswith("Warning: 2 stretch(es)")
    assert messages[1:] == ["Note: something"]


def test_a_run_into_a_shared_folder_describes_only_its_own_files(tmp_path):
    # A calibration, then a FORWARD run into the same folder, which also holds the
    # uncertainty record of an earlier DE-MCMC run (coverage 55.5%).
    _csv(tmp_path / 'cal.csv')
    _csv(tmp_path / 'future.csv', start='2018-01-01', seed=1)
    calibration = pyair2stream.run(_config(tmp_path), verbose=False)
    assert not [m for m in calibration.messages if 'already holds' in m]     # a new folder
    with open(os.path.join(calibration.output_dir, 'MCMC_chain_S_c_1d_meta.json'), 'w') as f:
        f.write('{"converged": true, "sigma": 0.9, "interval_coverage": 0.555, "interval_coverage_n_days": 999}')
    earlier = set(os.listdir(calibration.output_dir))
    forward = pyair2stream.run(_config(
        tmp_path, run_mode='FORWARD', parameters_forward=list(calibration.data.par_best),
        paths={'input_data': str(tmp_path / 'future.csv'), 'output_dir': str(tmp_path / 'out'),
               'calibration_metadata': os.path.join(calibration.output_dir, 'calibration_metadata.json')}),
        verbose=False)

    warning = [m for m in forward.messages if 'already holds' in m]
    assert warning and f"{len(earlier):,} file(s) from earlier runs" in warning[0]
    summary = open(forward.summary, encoding='utf-8').read()
    assert '55.5%' not in summary and '## Uncertainty' not in summary      # not this run's record
    assert 'calibration_DE_NSE_S.png' not in summary                        # the calibration's figure
    assert all(not f.startswith(('0_DE', '1_DE', 'calibration_DE')) for f in forward.files)
    replaced = {'summary.md', 'summary.html', 'parameters.txt'}
    assert f"also holds {len(earlier) - len(replaced):,} file(s) from earlier runs" in summary
    assert "This run replaced these files of an earlier run: `parameters.txt`, `summary.html`, `summary.md`." in summary
    assert set(forward.files) >= replaced


def test_stale_score_files_are_not_reported(tmp_path):
    _csv(tmp_path / 'cal.csv')
    out_dir = tmp_path / 'out'
    out_dir.mkdir()
    pd.DataFrame({'Metric': ['N', 'NSE', 'RMSE', 'MAE'], 'Value': [100, 0.1, 9.9, 8.8]}).to_csv(
        out_dir / 'goodness_of_fit_validation_DE_NSE_S.csv', index=False
    )
    pd.DataFrame({'fold': ['pooled'], 'n_obs_held_out': [100], 'NSE': [0.2], 'KGE': [0.3], 'RMSE': [7.7]}).to_csv(
        out_dir / 'cv_results.csv', index=False
    )
    result = pyair2stream.run(_config(tmp_path), verbose=False)
    assert 'calibration' in result.scores
    assert 'validation' not in result.scores
    assert 'cross-validation' not in result.scores


def test_a_prediction_long_after_the_calibration_is_warned_about(tmp_path):
    cal = _csv(tmp_path / 'cal.csv')
    last = pd.to_datetime(cal.Date).max()
    # The last month has no water temperature: the last measured day counts, not the last row.
    cal.loc[cal.index[-30:], 'T_water'] = np.nan
    cal.to_csv(tmp_path / 'cal.csv', index=False)
    out = pyair2stream.run(_config(tmp_path), verbose=False).output_dir
    meta = os.path.join(out, 'calibration_metadata.json')
    with open(meta) as f:
        recorded = json.load(f)
    assert recorded['last_measured_day'] == str((last - pd.Timedelta(days=30)).date())

    def warnings(end, metadata=meta):
        _csv(tmp_path / 'later.csv', start=str(pd.Timestamp(end) - pd.Timedelta(days=399))[:10], n_days=400)
        with capture_output(verbose=False) as printed:
            read_Tseries(read_calibration(_config(tmp_path, run_mode='FORWARD', paths={
                'input_data': str(tmp_path / 'later.csv'), 'calibration_metadata': metadata,
                'output_dir': str(tmp_path / 'forward')})), 'c')
        return [m for m in messages_from(printed.lines) if 'after the last water temperature' in m]

    year = int(recorded['last_measured_day'][:4])
    assert warnings(f'{year + 5}-12-31') == []
    (message,) = warnings(f'{year + 6}-01-01')
    assert f'this run goes to {year + 6}, 6 years after' in message and f'({year})' in message
    # A calibration made before the day was recorded: nothing to compare with.
    del recorded['last_measured_day']
    older = tmp_path / 'older.json'
    older.write_text(json.dumps(recorded))
    assert warnings(f'{year + 20}-12-31', str(older)) == []
