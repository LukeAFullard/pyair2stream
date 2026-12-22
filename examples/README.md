# Examples

Worked examples on real data. Each one answers a practical question, shows the code, and
explains what the result does and does not mean. They use the Mentue, a small Swiss
river ([data](../data/switzerland/README.md)); example 09 adds the Rhône and the
Dischmabach.

**New to the package?** Do 01, 02 and 03 in order: they build on each other. The others
stand alone.

| Example | Question | Time |
|---|---|---|
| [01 Quickstart](01_quickstart/README.md) | Does the model reproduce this river, also in years it was not fitted to? | under 1 min |
| [02 Uncertainty](02_uncertainty/README.md) | How far could a prediction be from the truth, and is that range reliable? | about 4 min |
| [03 Compliance](03_compliance/README.md) | How likely is it that a temperature limit was exceeded? | about 4 min |
| [04 Scenario](04_scenario/README.md) | What difference would taking 30% of the flow make? | 2–3 min |
| [05 Gaps](05_gaps/README.md) | What should I do about missing data? | about 2 min |
| [06 Cross-validation](06_cross_validation/README.md) | Is every year predicted well? Which version should I use? Which parameters matter? | about 3 min |
| [07 Preparing data](07_preparing_data/README.md) | How do I turn raw logger files into daily input files? | under 1 min |
| [08 Climate](08_climate/README.md) | How much warmer would the river be in a warmer climate? | about 5 min |
| [09 Integrator stability](09_integrator_stability/README.md) | Why keep the default solution method? (Technical.) | under 1 min |

## Find an example by task

| I want to | Example |
|---|---|
| prepare and check my data | 07, then 05 for gaps |
| fit the model and check that it predicts well | 01, 06 |
| fill gaps in a water temperature record | 05 (and 02 for a range) |
| give a prediction with a range, and test the range | 02 |
| estimate the chance that a limit was exceeded | 03 |
| find the effect of a change in flow | 04 |
| project a warmer climate | 08 |
| choose a model version | 06 |
| draw figures | 02, 03, 04, 08 (predictions); 06 (cross-validation) |

## Running them

Run them from the repository's top folder. Each example's `run.py` runs every step and
redraws its figures:

```bash
python examples/02_uncertainty/run.py
```

- Examples 02, 03, 04 and 08 keep their settings in one `settings.yaml` and use
  `pyair2stream.Model` ([User Guide
  §7.3](../USER_GUIDE.md#73-several-steps-pyair2streammodel)). The others use
  `pyair2stream.run` ([§7.2](../USER_GUIDE.md#72-from-python)).
- Results go to the example's `output/` folder, which is not kept in the repository.
- Every run has a fixed random seed, so you should get the numbers shown. On another
  computer or library version the last digit can differ.
- The times are for a computer with 4 cores.
- Example 09 and the long study in example 05 also need `openpyxl`: install with `pip
  install ".[examples]"`.
