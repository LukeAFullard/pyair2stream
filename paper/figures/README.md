# Figures of the paper

Copies, made by `python paper/collect_figures.py`, of figures drawn elsewhere in
the repository. `main.tex` and `supplement.tex` include them from here
(`\graphicspath{{figures/}}` in `preamble.tex`), so this folder is what goes to
the journal. Do not edit them here: redraw the source and run the script
again. `python paper/collect_figures.py --check` reports any copy that is
missing or out of date.

**Article** (`main.tex`)

| Figure | File | Section | Made by |
|---|---|---|---|
| 1 | `b_series_published.png` | Choice of integrator | `examples/09_integrator_stability` |
| 2 | `failure_modes.png` | Choice of integrator | `examples/09_integrator_stability` |
| 3 | `V19_levels.png` | Calibration of the uncertainty | validation suite (V19) |
| 4 | `CAMELS_CH_regional.png` | An exploratory regional check | `validation/camels_ch_regional.py` |
| (candidate) | `U01_pipeline.png` | Design and architecture, commented out | `docs/figures` |

**Supplement** (`supplement.tex`)

| Figure | File | Section | Made by |
|---|---|---|---|
| S1 | `b_against_discharge.png` | S1.1 $A$ and $B$ of each version | `examples/09_integrator_stability` |
| S2 | `amplification.png` | S1.2 The amplification factor | `examples/09_integrator_stability` |
| S3 | `butcher_trees.png` | S1.3 B-series | `examples/09_integrator_stability` |
| S4 | `stability_regions.png` | S1.3 B-series | `examples/09_integrator_stability` |
| S5 | `what_predicts_a_wrong_run.png` | S1.4 Growth over a stretch of days | `examples/09_integrator_stability` |
| S6 | `every_integrator_every_version.png` | S1.6 Every scheme with every parameter set | `examples/09_integrator_stability` |
| S7 | `rk4_calibration_near_its_limit.png` | S1.7 A calibration learns its scheme | `examples/09_integrator_stability` |
| S8 | `scenario_flows.png` | S1.8 Stable on the record, unstable in a scenario | `examples/09_integrator_stability` |
| S9 | `V1_max_difference.png` | S4 The validation suite | validation suite (V1) |
| S10 | `V15_british_columbia.png` | S4 The validation suite | validation suite (V15) |
| S11 | `peak_7day_mean.png` | S6 Software and an example | `examples/03_compliance` |

Figure numbers follow the current order of the `.tex` files and change if
figures are added or moved. The PNGs are drawn at 150 dpi (200 dpi for
`CAMELS_CH_regional.png`); check the journal's requirements for print before
submission.
