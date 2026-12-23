# 04 Scenario: what difference would a change make?

**Question:** if 30% of the Mentue's flow had been taken out in 2010–2012, how much
would its water temperature have changed, and how sure can we be?

**Answer:** very little on average. Summers would have been 0.05 °C warmer (90% range
0.02 to 0.08 °C) and winters 0.06 °C colder. On single days the change reaches 0.3 °C
warmer or 0.5 °C colder.

The same steps work for any change in the inputs: naturalised flows, a dam release, or
air temperatures from a climate projection ([example 08](../08_climate/README.md)).

**Contents:** [Run it](#run-it) · [Results](#results) · [Paired and not paired](#paired-and-not-paired) · [Does the model version matter?](#does-the-model-version-matter) · [Other flow changes](#other-flow-changes) · [What it means](#what-it-means)

## Run it

```bash
python examples/04_scenario/run.py
```

This takes two to three minutes, from the repository's top folder. The scenario's input
is the measured data with the flow multiplied by 0.7. The water temperature is blanked,
because it was not measured under the scenario.

```python
import pandas as pd
import pyair2stream

measured = pd.read_csv("data/switzerland/MAH_2369_validation.csv")
abstraction = measured.assign(Discharge=measured.Discharge * 0.7, T_water=float("nan"))

m = pyair2stream.Model("examples/04_scenario/settings.yaml")
m.calibrate()                                                        # with uncertainty, as in example 02
m.predict("data/switzerland/MAH_2369_validation.csv", name="baseline")      # 1,000 simulations, measured flow
m.predict(abstraction, name="abstraction", paired_with="baseline")  # the same, with 70% of the flow

diff = m.difference("abstraction", "baseline")    # one row per simulation, one column per day
```

Two things matter here, and `Model` takes care of both:

- **The runs are paired** (`paired_with`): both use the same parameter sets and errors,
  so what they share cancels out ([below](#paired-and-not-paired)).
- **The mean discharge stays that of the calibration** (`Qmedia`). The model sees flow
  only relative to this mean. If it were recalculated from the reduced flows, the
  reduction would cancel out and the scenario would show no effect.

## Results

| | Median | 90% range |
|---|---|---|
| Average summer change (June–August) | +0.05 °C | +0.02 to +0.08 °C |
| Average winter change (December–February) | −0.06 °C | −0.11 to −0.02 °C |
| Largest warming on a single day | +0.33 °C | +0.27 to +0.40 °C |
| Extra days per year above 18 °C | 0.7 | 0.0 to 2.0 |
| *Summer change if the runs were not paired* | *+0.05 °C* | *−0.30 to +0.39 °C* |

![Daily effect of the abstraction and the summer average](figures/abstraction_effect.png)

*Left: the change on each day, with its 90% range (`plots.change(diff, dates,
by="day")`). Right: each simulation's average summer change, paired (orange) and not
paired (grey).*

**Why warmer in summer and colder in winter?** In this model the water is pulled towards
two temperatures: one set by the air, and one linked to the flow, such as groundwater or
snowmelt would give. The flow-linked one is cooler than the air in summer and warmer in
winter. With less flow it counts for less, so the river follows the air more closely.

The largest daily changes come in winter and spring, at above-median flows, not on the
days of lowest flow.

## Paired and not paired

Each run makes 1,000 simulations, because many parameter sets fit the data almost
equally well. The simulations disagree about how warm the river is: their average summer
temperature ranges from 16.3 to 16.8 °C. The abstraction changes it by ten times less.
To see such a small effect, that shared uncertainty has to be removed.

**Paired** means that simulation 1 uses the same parameters and errors in both runs, and
so does simulation 2, and so on:

| | Baseline, average summer | Abstraction | Difference |
|---|---|---|---|
| Simulation 1 | 16.57 °C | 16.63 °C | +0.07 °C |
| Simulation 2 | 16.43 °C | 16.50 °C | +0.07 °C |
| Simulation 3 | 16.36 °C | 16.39 °C | +0.03 °C |

Simulations 1 and 3 disagree by 0.2 °C about the river, but agree that the abstraction
warms it a little.

**Not paired** would mean, for example, comparing simulation 3 of one run with
simulation 2 of the other. That mostly shows the difference between two parameter sets.
It is what you would get by running two scenarios separately and comparing their ranges,
and it widens the result so much (last row of the table above) that you could not tell
warming from cooling.

It is like testing a diet: weigh the same people before and after, rather than two
different groups.

The [uncertainty guide §10](../../docs/UNCERTAINTY.md#10-comparing-two-scenarios)
explains more. The correction for yearly statistics in example 03 is not needed here,
because a bias that affects both runs alike cancels too.

## Does the model version matter?

**Yes. The version is part of the answer.** Versions 4, 7 and 8 use flow in different
ways (3 and 5 do not use it at all). `python examples/04_scenario/compare_versions.py`
(about 10 minutes) repeats the example with each:

| Version | RMSE, 2010–2012 | Days inside the 90% range | Summer change | Winter change | Largest daily warming |
|:-:|---|---|---|---|---|
| 4 | 0.94 °C | 86.9% | 0.00 (0.00 to 0.00) °C | +0.01 (0.00 to +0.02) °C | +0.18 (+0.05 to +0.34) °C |
| 7 | 0.78 °C | 89.2% | +0.05 (+0.02 to +0.08) °C | −0.07 (−0.11 to −0.02) °C | +0.31 (+0.25 to +0.37) °C |
| 8 | 0.78 °C | 89.1% | +0.05 (+0.02 to +0.08) °C | −0.06 (−0.11 to −0.02) °C | +0.33 (+0.27 to +0.40) °C |

*Median and 90% range over the paired simulations. The extra days per year above 18 °C
are 0.0 (−0.3 to +1.0), +0.7 (0.0 to +2.0) and +0.7 (0.0 to +2.0).*

- Version 4's summer range does not overlap those of versions 7 and 8. **Each range
  covers the uncertainty of one version's parameters, not the choice of version.**
- Here the evidence favours versions 7 and 8, which predict 2010–2012 better.
- **For a decision, report the result of each version that fits,** and say why you rely
  on one.

<details> <summary>Why the versions differ (technical)</summary>

The water is pulled towards an equilibrium temperature. In version 8 this is a weighted
average:

    equilibrium = (1 − w) · (a1 + a2·Ta) / a3   +   w · (a5 + a6·cos(2π(t − a7))) / a8
    with w = a8·θ / (a3 + a8·θ)   and   θ = flow relative to its mean

The first temperature is set by the air. The second is linked to the flow, and its share
w grows with flow. The factor 1/θ^a4 cancels here, so `a4` changes only how fast the
water gets there.

- **Version 4 has only `a4`.** Flow changes how fast the water follows the air, not
  where it goes. Averages cannot change, though single days can.
- **Version 7 has only the flow-linked term.**
- **Version 8 has both, but here `a4` is about zero** (0.066, 90% range −0.20 to +0.22).
  At 70% of the flow the speed changes by only 2%, so version 8 gives version 7's
  answer.

Monthly means over 2010–2012 from version 8's fitted parameters:

| | Air-driven | Flow-linked | Share w, measured flow | Share w, 70% of the flow | Change in equilibrium |
|---|---|---|---|---|---|
| June–August | 15.9–17.1 °C | 13.5–15.8 °C | 0.08–0.12 | 0.06–0.09 | +0.02 to +0.06 °C |
| December–February | 1.1–2.6 °C | 3.4–5.7 °C | 0.22–0.36 | 0.17–0.29 | −0.08 to −0.20 °C |

The warming is largest in spring (+0.10 °C in April) and the cooling in autumn and early
winter (−0.11 °C in November, −0.20 °C in December), which the summer and winter
averages do not show.

The flow-linked term is fitted, not measured. "Groundwater" or "snowmelt" is an
interpretation. The model knows only that, in 2002–2009, the river was closer to this
temperature when the flow was high.

</details>

## Other flow changes

What if flow is added instead, or changed only on the days of lowest or highest flow?
`python examples/04_scenario/flow_regimes.py` (about 10 minutes, after
`compare_versions.py`) runs six scenarios against the same baseline. "Lowest" and
"highest" flows are the 10% of days with the least flow (below 0.236 m³/s) and the most
(above 2.25 m³/s).

| Scenario (version 8) | Hottest 10% of days | Highest 7-day mean of the year | Days above 18 °C per year | Largest daily warming | Largest daily cooling |
|---|---|---|---|---|---|
| 30% taken, every day | +0.07 (+0.03 to +0.11) °C | +0.08 (+0.04 to +0.11) °C | +0.7 (0.0 to +2.0) | +0.33 °C | −0.54 °C |
| 30% added, every day | −0.07 (−0.10 to −0.03) °C | −0.07 (−0.11 to −0.04) °C | −0.7 (−2.0 to 0.0) | +0.47 °C | −0.27 °C |
| 30% taken, lowest flows | +0.01 (0.00 to +0.02) °C | +0.03 (+0.02 to +0.05) °C | 0.0 (0.0 to +0.3) | +0.10 °C | −0.10 °C |
| 30% added, lowest flows | −0.01 (−0.02 to 0.00) °C | −0.03 (−0.05 to −0.02) °C | 0.0 (−0.3 to 0.0) | +0.09 °C | −0.09 °C |
| 30% taken, highest flows | 0.00 °C | 0.00 °C | 0.0 | +0.29 °C | −0.51 °C |
| 30% added, highest flows | 0.00 °C | 0.00 °C | 0.0 | +0.38 °C | −0.21 °C |

*Median and 90% range. The hottest 10% of days are those with the warmest baseline.
Version 7 is within 0.03 °C of these values, and version 4 changes the hottest days and
yearly peaks by at most 0.03 °C.*

- **Adding flow mirrors taking it.** 30% more flow cools the hottest days by about as
  much as 30% less warms them.
- **The hottest days respond to the flow of the whole warm season,** not to the
  lowest-flow days alone.
- **Changing only the lowest flows barely matters, according to the model.** On the
  Mentue they come mostly in September and October, after the hottest weeks: only 21% of
  the hottest days are among them. And at low flow the model gives the flow little
  weight (w = 0.08 in August, against 0.36 in December).
- **Changing only the highest flows changes nothing in summer,** because they are mostly
  winter floods.

> **Be careful with questions about low flows.** That low flows barely matter follows
> from the model's structure. It is not a measured fact. In versions 7 and 8 the weight
> of the flow shrinks as the flow falls. The mechanism that could make low flows matter
> more, shallow and slow water heating faster, is `a4`, which this record could not
> detect. The model also knows nothing of water depth or direct sunlight. For a drought
> abstraction limit, look for measurements at such flows, or use a model that represents
> depth and radiation.

## What it means

- **"+0.05 °C in summer" is this model's answer** for this abstraction, in the weather
  of 2010–2012. It is not a measured effect.
- **The range covers parameter uncertainty only.** It does not cover the chance that the
  model responds to flow in the wrong way. The model learned that response from the
  natural changes in flow during the calibration years.
- **Stay within the calibrated flows.** If a scenario goes outside them, the run says
  so, and the result is extrapolation. Here every scenario stays inside.
- **Pairing assumes** that the model's error on a given day would be the same in both
  scenarios. On winter days when only one run is held at 0 °C, the errors do not cancel
  exactly.
- The software's paired differences are exact where the true answer is known
  ([V8](../../validation/REPORT.md#v8)).

## Next

[Example 05](../05_gaps/README.md) deals with gaps in the data.
