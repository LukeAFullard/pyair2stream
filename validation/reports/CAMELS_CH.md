# CAMELS-CH: an exploratory regional check (81 Swiss rivers)

Not part of the validation suite, and not judged: no criteria were fixed before the models were run (compare V20). Produced by `python validation/camels_ch_regional.py` from a run of [notebooks/colab_camels_ch_assessment.ipynb](../../notebooks/colab_camels_ch_assessment.ipynb) at commit 48861c1 (Neuenkirch re-run at 76508dc; the two differ only in the notebook) with its default settings: model version 8, Crank-Nicolson, NSE objective, DE then DE-MCMC (at most 20,000 steps, `strict_convergence: false`), AR(1) errors, year-by-year cross-validation with conformal margins, and the last quarter of each river's complete years (at least 180 measured days) held out, from 1 January of the first held-out year. Data: CAMELS-CH (Höge et al., 2023; doi:10.5281/zenodo.15025258) and CAMELS-CH-Chem (doi:10.5281/zenodo.16158375), both CC BY 4.0; 81 of 86 matched gauges have at least 3 complete years.

## Skill

- Rivers: 81; held-out years per river 1-10 (median 5).
- Calibration NSE 0.96 (0.59 to 0.98); held-out NSE 0.96 (0.53 to 0.98).
- Held-out RMSE (°C) 0.87 (0.29 to 1.80); cross-validation RMSE 0.85 (0.18 to 1.90); held-out minus calibration RMSE, median +0.06 °C; Spearman rho between held-out and cross-validation RMSE 0.90.
- With mean catchment elevation (Spearman rho): calibration NSE -0.81, held-out NSE -0.77, held-out RMSE +0.04, standard deviation of the measured water temperature -0.55. NSE falls with elevation because the water temperature varies less, not because the errors grow.
- Held-out RMSE with catchment area: rho +0.44. Largest held-out RMSE: Genève-Halle de l'ìle (Rhône, 8,002 km², 1.80 °C); Chancy-Aux Ripes (Rhône, 10,313 km², 1.60 °C); Neuhausen-Flurlingerbrücke (Rhein, 11,882 km², 1.46 °C); Weesen-Biäsche (Linth, 1,062 km², 1.42 °C); Baden-Limmatpromenade (Limmat, 2,394 km², 1.39 °C); Ringgenberg-Goldswil (Aare, 1,138 km², 1.31 °C).

## Convergence and parameters

- DE-MCMC converged (split-Rhat < 1.01, at least 50 autocorrelation times after burn-in) within 20,000 steps at 77 of 81 rivers. Not converged: Weesen-Biäsche (split-Rhat 1.025, tau 235); Genève-Halle de l'ìle (split-Rhat 1.010, tau 127); Neuhausen-Flurlingerbrücke (split-Rhat 1.373, tau 827); Laufenburg (split-Rhat 1.039, tau 218).
- Best fits at a bound of the notebook's ranges: a4 at 8 rivers, a6 at 2 rivers. Median width of the 90% posterior interval as a share of the allowed range: a1 5%, a2 2%, a3 2%, a4 30%, a5 24%, a6 25%, a7 1%, a8 12%.
- Spearman correlations of parameters and skill with 12 catchment attributes: 156 tests, 72 with p < 0.05, 55 with Benjamini-Hochberg q < 0.05, 26 after Bonferroni. Parameters alone: 96 tests, 45 with p < 0.05, 33 with q < 0.05; the largest |rho| is 0.57.

## 90% intervals on the held-out years

Share of scored days inside the 90% interval without -> with the conformal margins (95% confidence intervals: rivers and calendar months resampled together, pigeonhole bootstrap).

| rivers | days | without margins | with margins |
|---|---|---|---|
| all 81 | 189,306 | 87.3% (85.4-89.0%) | 87.5% (85.7-89.2%) |
| 77 converged | 182,060 | 87.2% (85.4-89.0%) | 87.4% (85.6-89.2%) |
| all, June-August | 47,968 | 82.1% (78.2-85.7%) | 82.4% (78.6-86.0%) |

- In cross-validation (held-out years inside the calibration period) the margins bring the median river to 89.9% (from 89.6%); on the later years the median river holds 88.7% without and 88.7% with them.
- Rivers with the margins: below 85% 9, below 88% 33, above 98% 1, of 81. V20 (30 rivers in the north-eastern United States) put a new river's later-year days at 88%-98%. Lowest: Ruggell 63%; Brienzwiler 72%; Gsteig 78%; Sonceboz 81%.
- Differences between rivers, with the margins: months as blocks Q = 563 (80 df), I2 = 86%, SD of rivers' true shares 3.9 points, a new river 81-97%; years as blocks Q = 378 (80 df), I2 = 79%, SD of rivers' true shares 3.1 points, a new river 83-95%. Without the margins, years as blocks: Q = 351 (80 df), I2 = 77%, SD of rivers' true shares 3.0 points, a new river 82-95%.

Run time: median 5.3 min per river (1.6 to 18.2), 11.8 core-hours in all.

Files: [rivers](../results/CAMELS_CH_rivers.csv), [cells](../results/CAMELS_CH_cells.csv), [correlations](../results/CAMELS_CH_correlations.csv), figure [CAMELS_CH_regional.png](../figures/CAMELS_CH_regional.png).
