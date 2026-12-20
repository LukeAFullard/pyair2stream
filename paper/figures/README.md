# Figures of the paper

Copies, made by `python paper/collect_figures.py`, of figures drawn elsewhere in
the repository. `main.tex` includes them from here (`\graphicspath{{figures/}}`),
so this folder is what goes to the journal. Do not edit them here: redraw the
source and run the script again. `python paper/collect_figures.py --check`
reports any copy that is missing or out of date.

| Figure | File | Section | Made by |
|---|---|---|---|
| 1 | `amplification.png` | Stability limits from B-series | `examples/09_integrator_stability` |
| 2 | `b_series_published.png` | The B series of the published parameters | `examples/09_integrator_stability` |
| 3 | `every_integrator_every_version.png` | Every scheme with every published parameter set | `examples/09_integrator_stability` |
| 4 | `failure_modes.png` | Unstable runs that look plausible | `examples/09_integrator_stability` |
| 5 | `what_predicts_a_wrong_run.png` | Unstable runs that look plausible | `examples/09_integrator_stability` |
| 6 | `rk4_calibration_near_its_limit.png` | Stable is not accurate | `examples/09_integrator_stability` |
| 7 | `V1_max_difference.png` | Agreement with the Fortran | validation suite (V1) |
| 8 | `V19_levels.png` | Calibration of the uncertainty | validation suite (V19) |
| 9 | `CAMELS_CH_regional.png` | An exploratory regional check | `validation/camels_ch_regional.py` |

Candidates, commented out in `main.tex` or named in its text:

| File | Where | Made by |
|---|---|---|
| `U01_pipeline.png` | Design and architecture (workflow) | `docs/figures` |
| `V15_british_columbia.png` | Correcting the original (seasonal phase) | validation suite (V15) |
| `peak_7day_mean.png` | Example application | `examples/03_compliance` |
| `butcher_trees.png` | Appendix, Butcher tableaux | `examples/09_integrator_stability` |

Figure numbers follow the current order in `main.tex` and change if figures are
added or moved. The PNGs are drawn at 150 dpi (200 dpi for
`CAMELS_CH_regional.png`); check the journal's requirements for print before
submission.
