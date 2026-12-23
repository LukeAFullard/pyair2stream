# 01 Quickstart: calibrate and test a model

**Question:** can air2stream reproduce the water temperature of the Mentue, a small
Swiss river, from air temperature and flow, and can it predict years it was not fitted
to?

**Answer:** yes. In three years it had not seen, its typical daily error was 0.78 °C.

**Data:** daily values for 2002–2012
([data/switzerland/](../../data/switzerland/README.md)). The model is calibrated
(fitted) on 2002–2009 and validated (tested) on 2010–2012.

## Run it

From the repository's top folder, in a terminal:

```bash
pyair2stream --config examples/01_quickstart/config.yaml
```

or in Python, which does exactly the same:

```python
import pyair2stream

result = pyair2stream.run("examples/01_quickstart/config.yaml")
result.scores["validation"]       # NSE 0.982, RMSE 0.78 °C, ...
result.parameters                 # the fitted parameters a1 ... a8
result.output_dir                 # where the files were written
```

It takes under a minute. The settings file, [`config.yaml`](config.yaml), selects the
full model (version 8), the recommended calibration method (`DE`), and a random seed, so
that you get the same numbers. [`run.py`](run.py) also redraws the figure below.

## Read the results

Open `summary.md` in `examples/01_quickstart/output/` (or `summary.html` in a browser).
It shows the settings, data, scores, parameters, warnings, figures and files of the run.

| | Calibration (2002–2009) | Validation (2010–2012) |
|---|---|---|
| NSE (1 = perfect) | 0.988 | 0.982 |
| RMSE (typical daily error) | 0.63 °C | 0.78 °C |
| Mean absolute error | 0.49 °C | 0.55 °C |

**The validation column is the one that matters,** because the model has not seen those
years. It is a little worse than the calibration, as expected.

![Observed and simulated water temperature, 2010-2012](figures/validation.png)

*`validation_DE_NSE_Mentue.png`. Top: measured (black) and simulated (orange) water
temperature, with air temperature (blue) and flow (grey). Bottom: the errors (simulated
minus measured). Look for long stretches on one side of zero, which are periods the
model gets wrong. Here that is early 2012, after the river froze.*

Look at `bias_by_month_validation_DE_NSE_Mentue.png` too. It shows the average error in
each month with a 95% interval. If an interval does not include zero, the model is
consistently too warm or too cool in that month.

The [User Guide §8](../../USER_GUIDE.md#8-understanding-the-output-files) explains every
file.

## What it means

- Given measured air temperature and flow, this calibration predicts the Mentue's daily
  mean water temperature in new years to within about 0.8 °C, typically.
- It does not say how wrong a *single* prediction could be. [Example
  02](../02_uncertainty/README.md) adds that.
- It does not show that every year is predicted equally well ([example
  06](../06_cross_validation/README.md) tests each one), or that the model holds in
  conditions unlike 2002–2012.

## Use your own data

1. Copy `config.yaml`.
2. Point `paths` at your files
   ([format](../../USER_GUIDE.md#5-preparing-your-own-data)), and keep some years back
   for validation.
3. Change the names, and run it.
