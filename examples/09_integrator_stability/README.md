# 09 Integrator stability: why keep the default solution method?

**You probably do not need this page.** Keep the default, `integrator: "CRN"`, and the
problems described here cannot occur. Read on if you want to use `RK4`, `RK2` or `EUL`,
for example to repeat a published study, or if a run stopped with a stability error.

**Question:** the model steps the water temperature forward one day at a time. The
method that takes each step is the integrator. Does the choice matter?

**Answer:** yes. With parameters published for `CRN`, `RK4` failed for 10 of 15 cases
(three Swiss rivers, five model versions). `CRN` and `EXP` never failed.

## In short

- **One number decides: B,** how fast the water temperature is pulled back towards its
  balance, per day. With a one-day step, `EUL` and `RK2` are stable only while B stays
  below 2, and `RK4` below 2.785. `CRN` and `EXP` are stable for any B ≥ 0.
- **In versions 4, 7 and 8, B follows flow.** A method that is stable on the recorded
  flows can be unstable in a scenario. In versions 3 and 5, B is constant.
- **`CRN` and `EXP` always followed the equation.** With all 30 published parameter sets
  they stayed within 0.10 °C (`CRN`) and 0.21 °C (`EXP`) of an accurate solution.
- **An unstable run does not always look wrong.** The 0 °C floor can turn it into
  plausible numbers. So the package checks B before it runs, and stops the run if errors
  could grow more than 100 times.
- **Parameters belong to the method they were calibrated with.** One published
  calibration relied on how `RK4` behaves just below its limit.

**What to do**

- Keep `CRN`. `EXP` is just as safe, and useful as a second opinion.
- Use `RK4`, `RK2` or `EUL` only to reproduce the Fortran program, with parameters
  calibrated with that method, on similar flows.
- Be wary of a calibrated B just below an explicit method's limit (such as `a3` near
  2.785 with `RK4`). Calibrate again with `CRN` and compare.
- A negative B is physically impossible, and every method then fails. The package warns.
  Narrow the parameter bounds (`a3` at least 0 for versions 3 and 5).

**Contents:** [1 One equation, one number](#1-one-equation-one-number-b) · [2 The B series](#2-the-b-series) · [3 What one step does](#3-what-one-step-does-the-amplification-factor) · [4 Where the limits come from](#4-where-the-limits-come-from-b-series) · [5 Every method, version and river](#5-every-method-every-version-every-river) · [6 A calibration can learn its method's quirks](#6-a-calibration-can-learn-its-methods-quirks) · [7 Stable is not the same as accurate](#7-stable-is-not-the-same-as-accurate) · [8 Other flows](#8-other-flows-stable-on-the-record-unstable-in-a-scenario) · [9 How the package protects you](#9-how-the-package-protects-you) · [Files](#files) · [References](#references)

## Run it

```bash
python examples/09_integrator_stability/run.py
```

This takes under a minute. It runs the package's integrators several hundred times,
writes the tables to `output/` and the figures to `figures/`, and computes every number
on this page.

No calibration is needed. It uses the parameters published for the three Swiss rivers
([data](../../data/switzerland/README.md)), for every version:

- the **2016 parameters** (Piccolroaz et al., 2016), calibrated with `CRN`;
- the **2015 parameters** (Toffolon and Piccolroaz, 2015), calibrated with `RK4`.

## 1. One equation, one number: B

Every model version can be written in the same form ([docs/METHODS.md
§5](../../docs/METHODS.md#5-the-equation-and-model-versions); θ is discharge divided by
its mean, `Qmedia`):

    dTw/dt = A(t) − B(t)·Tw

| Version | A(t): the terms without Tw | B(t): what multiplies −Tw |
|:-:|---|---|
| 3 | a1 + a2·Ta | a3 |
| 4 | (a1 + a2·Ta) / θ^a4 | a3 / θ^a4 |
| 5 | a1 + a2·Ta + a6·cos(2π(t − a7)) | a3 |
| 7 | a1 + a2·Ta + θ·(a5 + a6·cos(2π(t − a7))) | a3 + a8·θ |
| 8 | [a1 + a2·Ta + θ·(a5 + a6·cos(2π(t − a7)))] / θ^a4 | (a3 + a8·θ) / θ^a4 |

What B means:

- **B is a rate, per day.** The water temperature is pulled towards the equilibrium A/B.
  Left alone, a difference from it shrinks by a factor exp(−B) each day: to 37% after
  one day if B = 1, to 5% if B = 3.
- **1/B is the response time**, in days.
- **B must be positive.** A negative B pushes the water away from equilibrium, which is
  impossible, and every method then grows, as the equation does. The package warns if a
  calibration gives one ([USER_GUIDE
  §9.1](../../USER_GUIDE.md#91-numerical-stability-and-the-choice-of-integrator)).

The step is one day (Δt = 1 day). So what matters for stability is the product B·Δt,
which has no unit and the same value as B.

The equation is linear in Tw. So if two simulations differ on one day (in the start
value, by rounding, or by an error in the inputs), the difference on the next day is
multiplied by a factor that depends only on B and the method. A method is **stable** if
such differences do not grow. This analysis is exact, apart from the 0 °C floor
(`Tice_cover`), which the package applies after every step.

## 2. The B series

`compute_B_series` returns B for every day of a loaded record, with the parameters
loaded. It is the series the package's stability check uses:

```python
from pyair2stream.io import read_calibration, read_Tseries
from pyair2stream.model import compute_B_series, stability_report

data = read_calibration("my_scenario.yaml")     # e.g. a FORWARD settings file
read_Tseries(data, "c")
B = compute_B_series(data)    # per day; the first 365 values repeat the first year (the warm-up)
print(B[365:].max())          # the largest B
print(stability_report(data)) # the share of days above the integrator's limit, the worst days,
                              # and the largest growth of a difference (section 9)
```

Here is B through 2004, with the 2016 parameters:

![B through 2004 on the three rivers: constant for version 5, following discharge for versions 7 and 8](figures/b_series_through_a_year.png)

And B against discharge, from the formulas of the table above:

![B against discharge for each model version and river](figures/b_against_discharge.png)

- **Versions 3 and 5: B is constant** (B = a3). Stability is settled once, by one
  number, whatever the flow.
- **Version 4: B = a3 / θ^a4 moves one way with flow.** With a4 > 0 (the Mentue, 0.200),
  B rises as flow falls. With a4 < 0 (the Rhône and the Dischmabach), it rises with
  flow.
- **Version 7: B = a3 + a8·θ rises in proportion to flow** (a8 > 0 on all three rivers).
- **Version 8 combines both: B = a3·θ^(−a4) + a8·θ^(1−a4).** With a4 < 0, as in all
  three 2016 sets, B rises faster than flow (as θ^1.53 on the Dischmabach). With 0 < a4
  < 1, as in all three 2015 sets, both low and high flows raise B.
- **Floods give the fastest response.** With version 8 and the 2016 parameters, B
  reaches 39 per day on the Dischmabach (a response time under an hour), 33 on the Rhône
  and 20 on the Mentue.
- **On the Rhône and the Dischmabach, the 2016 parameters put B above 2 on at least half
  of the days, in every version.** There, `EUL` and `RK2` are unstable on those days.

B on the calibration record, 2016 parameters (`output/B_series_statistics.csv` has the
2015 sets too):

| River | Version | a3 | a4 | a8 | median B | 99th percentile | largest | days B > 2 | days B > 2.785 |
|---|:-:|---|---|---|---|---|---|---|---|
| Mentue | 3 | 0.639 | | | 0.64 | 0.64 | 0.64 | 0% | 0% |
| Mentue | 4 | 0.593 | 0.200 | | 0.65 | 0.95 | 1.08 | 0% | 0% |
| Mentue | 5 | 1.010 | | | 1.01 | 1.01 | 1.01 | 0% | 0% |
| Mentue | 7 | 0.905 | | 0.361 | 1.13 | 3.23 | 9.69 | 4.8% | 1.7% |
| Mentue | 8 | 1.060 | −0.158 | 0.450 | 1.25 | 5.32 | 19.9 | 12.8% | 5.3% |
| Rhône | 3 | 2.565 | | | 2.56 | 2.56 | 2.56 | 100% | 0% |
| Rhône | 4 | 2.913 | −0.337 | | 2.48 | 4.31 | 5.65 | 93.2% | 39.0% |
| Rhône | 5 | 2.966 | | | 2.97 | 2.97 | 2.97 | 100% | 100% |
| Rhône | 7 | 0.365 | | 2.742 | 2.07 | 9.17 | 20.0 | 52.1% | 38.7% |
| Rhône | 8 | 0.374 | −0.191 | 3.139 | 2.12 | 13.1 | 33.3 | 53.1% | 41.3% |
| Dischmabach | 3 | 2.477 | | | 2.48 | 2.48 | 2.48 | 100% | 0% |
| Dischmabach | 4 | 3.785 | −0.725 | | 2.49 | 10.8 | 17.0 | 59.8% | 47.3% |
| Dischmabach | 5 | 4.617 | | | 4.62 | 4.62 | 4.62 | 100% | 100% |
| Dischmabach | 7 | 2.552 | | 1.295 | 3.28 | 8.03 | 12.8 | 100% | 98.8% |
| Dischmabach | 8 | 2.658 | −0.530 | 1.305 | 2.50 | 17.6 | 38.9 | 59.9% | 47.6% |

## 3. What one step does: the amplification factor

Take two simulations that differ by some amount on one day. After one step, they differ
by R times that amount. R is the method's **amplification factor**. For the equation
itself, R = exp(−B·Δt). For each method, when B is the same on both days of the step:

| `integrator` | Method | R | Stable for |
|---|---|---|---|
| `CRN` | Crank–Nicolson (implicit trapezoidal rule) | (1 − B/2) / (1 + B/2) | every B ≥ 0 |
| `EXP` | exponential (integrating factor) | exp(−B) | every B ≥ 0 |
| `RK4` | classical Runge–Kutta, 4th order | 1 − B + B²/2 − B³/6 + B⁴/24 | B ≤ 2.785 |
| `RK2` | Heun (Runge–Kutta, 2nd order) | 1 − B + B²/2 | B ≤ 2 |
| `EUL` | explicit Euler | 1 − B | B ≤ 2 |

A method is stable while |R| ≤ 1, so that differences do not grow.

![The amplification factor of each method against B, with the equation's exp(−B) and values measured through the package](figures/amplification.png)

| B (per day) | equation, exp(−B) | `CRN` | `EXP` | `RK4` | `RK2` | `EUL` |
|---|---|---|---|---|---|---|
| 0.5 | 0.607 | 0.600 | 0.607 | 0.607 | 0.625 | 0.500 |
| 1 | 0.368 | 0.333 | 0.368 | 0.375 | 0.500 | 0.000 |
| 1.6 | 0.202 | 0.111 | 0.202 | 0.270 | 0.680 | −0.600 |
| 2 | 0.135 | 0.000 | 0.135 | 0.333 | 1.000 | −1.000 |
| 2.5 | 0.082 | −0.111 | 0.082 | 0.648 | 1.625 | −1.500 |
| 2.785 | 0.062 | −0.164 | 0.062 | 1.000 | 2.093 | −1.785 |
| 3 | 0.050 | −0.200 | 0.050 | 1.375 | 2.500 | −2.000 |
| 5 | 0.007 | −0.429 | 0.007 | 13.708 | 8.500 | −4.000 |

- **There are four kinds of behaviour.** With 0 < R < 1, a difference decays, as in the
  equation. With −1 < R < 0, it decays but changes sign every day (a zigzag). With R <
  −1, it grows and zigzags. With R > 1, it grows steadily.
- **`EXP` is exact** for this decay, for any B.
- **`CRN`** is close to the equation up to B ≈ 1. At B = 2 it removes a difference
  completely (R = 0). Above 2 it makes the difference zigzag, and the zigzag decays more
  slowly as B grows (R tends to −1). It never grows.
- **`RK4` and `RK2` never damp as much as the equation.** `RK4`'s R is never below 0.27
  (at B = 1.6), and `RK2`'s never below 0.5 (at B = 1). Past their limits they grow
  without changing sign: an unstable run drifts away smoothly instead of zigzagging.
- **`EUL`** zigzags above B = 1 and grows above B = 2.
- **These are the package's own numbers.** The circles are R measured by one step of the
  package's integrators (version 3 with no forcing). They match the formulas to 4 ×
  10⁻¹⁵.

When B changes from day to day, each method takes B from particular days. With B_j and
B_j+1 the values on the two days of a step:

| `integrator` | R for the step from day j to day j+1 |
|---|---|
| `CRN` | (1 − B_j/2) / (1 + B_j+1/2) |
| `EXP` | exp(−(B_j + B_j+1)/2) |
| `RK4` | its four stages use B_j, then twice B at the mean discharge of the two days, then B_j+1 |
| `RK2` | 1 − B_j/2 − B_j+1·(1 − B_j)/2 |
| `EUL` | 1 − B_j+1 (like the Fortran, it uses the next day's inputs) |

The package computes these daily factors itself (`step_amplification`). On the real
discharge of the three rivers (version 8, all five methods), they match the integrators'
steps to 1.2 × 10⁻¹⁵, over 10,997 steps.

**With `CRN`, a difference can grow for a step when B falls sharply**, for example the
day after a flood peak. But the growth cannot build up over many days. Over a stretch of
days the factors telescope: their product is (1 − B_first/2) / (1 + B_last/2) times a
factor (1 − B/2) / (1 + B/2) for each day in between, and each of those lies between −1
and 1. So however long the run, a difference never grows by more than a factor of about
half the largest B. With the published parameters it grew at most 2.6 times (the Mentue,
version 8), and at most 1.5 times in the scenario flows of section 8. `EXP` never lets a
difference grow: its factor is exp(−B) on every step.

## 4. Where the limits come from: B-series

**A note on names.** The B series of section 2 is a series of daily values of B. A
B-series in numerical analysis is something else. It writes what one step of a method
does as a sum over rooted trees. It is named after John Butcher, whose theory of these
trees it rests on (Hairer and Wanner, 1974). It is the standard tool for finding a
method's order and its stability function, and so the limits 2 and 2.785.

**This section is for numerical specialists.** Nothing later depends on it.

**Runge–Kutta methods are tables of numbers.** One step of a Runge–Kutta method for
dy/dt = f(y) computes s stage values and combines them:

    Y_i   = y + Δt · Σ_j a_ij · f(Y_j)        (i = 1 … s)
    y_new = y + Δt · Σ_i b_i · f(Y_i)

The numbers a_ij and b_i (the Butcher tableau) define the method. c_i = Σ_j a_ij is the
point in the step at which stage i takes the inputs. Four of the package's methods are
Runge–Kutta methods (only the non-zero a_ij are listed):

| `integrator` | Method | Stages | a_ij | b_i | c_i |
|---|---|:-:|---|---|---|
| `EUL` | explicit Euler | 1 | none | 1 | 0 |
| `RK2` | Heun (explicit trapezoidal rule) | 2 | a21 = 1 | 1/2, 1/2 | 0, 1 |
| `CRN` | implicit trapezoidal rule (2-stage Lobatto IIIA) | 2 | a21 = a22 = 1/2 | 1/2, 1/2 | 0, 1 |
| `RK4` | classical Runge–Kutta | 4 | a21 = a32 = 1/2, a43 = 1 | 1/6, 1/3, 1/3, 1/6 | 0, 1/2, 1/2, 1 |

`CRN` is implicit: a22 is not zero, so its second stage depends on itself. Because the
equation is linear in Tw, the package solves that stage exactly. The package's `EUL`,
like the Fortran's, takes the inputs at the end of the step (c = 1) instead of the
start; that changes nothing below, which concerns the trees and the stability function.
`EXP` is not a Runge–Kutta method; it uses the exponential function itself.

**The B-series of one step.** Expand one step in powers of Δt. Each term belongs to a
rooted tree t:

    y_new = y + Σ over trees t of   Δt^|t| / σ(t) · Φ(t) · F(t)(y)

- |t| is the number of vertices of the tree (its order), and σ(t) a symmetry factor.
- F(t) is an elementary differential, built from f and its derivatives in the shape of
  the tree: f for a single vertex, f′f for two in a line, f″(f, f) for a root with two
  leaves, and so on.
- Φ(t) is the method's elementary weight for the tree, a polynomial in the a_ij and b_i:
  Σ b_i for a single vertex, Σ b_i c_i for two, Σ b_i c_i² for a root with two leaves, Σ
  b_i a_ij c_j for three in a line, and so on.

The exact solution has the same expansion, with Φ(t) = 1/γ(t). Here γ(t) is the product,
over the vertices, of the number of vertices in the subtree that each one heads. A
method has order p if Φ(t) = 1/γ(t) for every tree with up to p vertices. There are 8
trees up to order 4:

![The 8 rooted trees up to order 4; the tall trees are shaded](figures/butcher_trees.png)

The elementary weights of the four Runge–Kutta methods (exact fractions from `run.py`;
in bold, the first trees each method gets wrong):

| Tree | Order | exact, 1/γ | `EUL` | `RK2` | `CRN` | `RK4` |
|---|:-:|---|---|---|---|---|
| τ | 1 | 1 | 1 | 1 | 1 | 1 |
| [τ] | 2 | 1/2 | **0** | 1/2 | 1/2 | 1/2 |
| [τ,τ] | 3 | 1/3 | 0 | **1/2** | **1/2** | 1/3 |
| [[τ]] | 3 | 1/6 | 0 | **0** | **1/4** | 1/6 |
| [τ,τ,τ] | 4 | 1/4 | 0 | 1/2 | 1/2 | 1/4 |
| [τ,[τ]] | 4 | 1/8 | 0 | 0 | 1/4 | 1/8 |
| [[τ,τ]] | 4 | 1/12 | 0 | 0 | 1/4 | 1/12 |
| [[[τ]]] | 4 | 1/24 | 0 | 0 | 1/8 | 1/24 |

So `EUL` has order 1, `RK2` and `CRN` order 2, and `RK4` order 4.

**For stability, only the tall trees matter.** Take the test equation dy/dt = −B·y. Its
f is linear, so f″ and all higher derivatives are zero, and every tree with a vertex
that has two or more children drops out. Only the tall trees remain (shaded above):
chains of k vertices, with F = (−B)^k·y and σ = 1. The B-series then collapses to a
power series in z = −B·Δt, the method's **stability function**:

    R(z) = 1 + Σ_k Φ(chain of k vertices) · z^k,     with Φ(chain of k vertices) = Σ_i b_i (A^(k−1) 1)_i

For the exact solution the coefficients are 1/γ = 1/k!, and the sum is exp(z).

| k | exact, 1/k! | `EUL` | `RK2` | `CRN` | `RK4` |
|:-:|---|---|---|---|---|
| 1 | 1 | 1 | 1 | 1 | 1 |
| 2 | 1/2 | 0 | 1/2 | 1/2 | 1/2 |
| 3 | 1/6 | 0 | 0 | 1/4 | 1/6 |
| 4 | 1/24 | 0 | 0 | 1/8 | 1/24 |
| 5 | 1/120 | 0 | 0 | 1/16 | 0 |
| 6 | 1/720 | 0 | 0 | 1/32 | 0 |

- `EUL`, `RK2` and `RK4` give exactly the first 2, 3 and 5 terms of exp(z), and then
  stop. Their R is a polynomial: the R of section 3.
- `CRN` gives 1, 1, 1/2, 1/4, 1/8, …, a geometric series. Its sum is (1 + z/2) / (1 −
  z/2).
- `EXP` gives every term, 1/k!: its R is exp(z) itself.

What follows:

1. **Every explicit Runge–Kutta method has a limit.** An explicit method only uses
   earlier stages (a_ij = 0 for j ≥ i). Then A^s = 0, and R is a polynomial of degree at
   most s. A polynomial grows without bound as B grows. So no explicit Runge–Kutta
   method, of any order, is stable for every B. Only implicit methods (`CRN`) and
   exponential ones (`EXP`) can be.
2. **The limits are where |R(−B)| reaches 1.** 1 − B = −1 gives 2 for `EUL`. 1 − B +
   B²/2 = 1 gives 2 for `RK2`. 1 − B + B²/2 − B³/6 + B⁴/24 = 1 gives 2.7853 for `RK4`
   (the package uses 2.785).
3. **Matching more terms does not mean being closer for large B.** `RK4` matches exp(z)
   up to the fourth power, so it is the most accurate for small B. But its polynomial
   turns upwards past B = 1.6. `CRN` matches only up to the second power, but its R
   stays between −1 and 1 for every B ≥ 0 (and |R(z)| ≤ 1 in the whole left half of the
   complex plane: it is A-stable). It tends to −1 for large B, so it is not L-stable:
   very fast components zigzag instead of vanishing. `EXP` is exact for every B
   (L-stable).

The same functions in the complex plane give each method's stability region, the set of
z where |R(z)| ≤ 1. B is real, so the model's z = −B·Δt lies on the negative real axis.
The limits are where that axis leaves the region:

![The stability region of each method in the complex plane, with the negative real axis](figures/stability_regions.png)

In the full model, A and B change during the day, and the other trees matter too. They
decide how closely each method follows the changing forcing: its accuracy (section 7).
Stability depends on the tall trees alone.

## 5. Every method, every version, every river

Each of the 30 published parameter sets was run with each method on its river's
calibration record, and compared with a fine-step solution of the same equation (96
steps per day). The numbers are RMS differences in °C.

![Every method with every published parameter set: the RMS difference from the fine-step solution, and the package's response](figures/every_integrator_every_version.png)

- **`CRN` and `EXP` followed the equation in every case:** `CRN` within 0.02–0.10 °C,
  and `EXP` within 0.02–0.21 °C.
- **With the 2016 parameters (calibrated with `CRN`), the explicit methods mostly
  fail.** `RK4` works only where B stays below 2.785 on every day: Mentue versions 3–5,
  and version 3 of the other two rivers. In the other 10 cases it diverged (9) or was
  4.7 °C off. `RK2` and `EUL` failed wherever B goes above 2. The package stopped all of
  these runs.
- **With the 2015 parameters (calibrated with `RK4`), `RK4` followed the equation in 14
  of 15 cases.** In 7 of them the package warned, because B was above 2.785 on 0.15–2.3%
  of days, but a difference could grow at most 26 times (section 9). The exception,
  Dischmabach version 5 (0.75 °C), is the subject of section 6.
- **Where `EUL` does not fail, it is still 0.45–0.98 °C off** (section 7).

(Here a run has diverged when a temperature is not a number or above 60 °C, the
package's `max_plausible_twat`. [V2](../../validation/REPORT.md#v2) uses 100 °C, and so
counts 8 divergences: there the Mentue's version 7, which peaks at 67 °C, counts as 1.7
°C off.)

![The B series of every published parameter set: the 2015 sets, calibrated with RK4, stay under RK4's limit](figures/b_series_published.png)

**Calibration with `RK4` kept B under `RK4`'s limit.** For every 2015 set, B is above
2.785 on at most 2.0% of days, and its 99th percentile is never above 2.83. A
calibration cannot settle on parameters that make its own method unstable, because they
fit badly. So an `RK4` calibration stops at the limit, even where a `CRN` calibration of
the same model chooses a faster response. On the Dischmabach, version 5 has a3 = 2.768
with `RK4` (0.6% under the limit) and 4.617 with `CRN`; version 7 has a median B of 1.29
against 3.28.

## 6. A calibration can learn its method's quirks

Take the Dischmabach, version 5, with the 2015 parameters: B = 2.768 on every day, just
under `RK4`'s limit. There `RK4`'s factor R is 0.974, where the equation's is 0.063. One
`RK4` step leaves 97% of a difference in place, and the equation removes 94% of it.

With `RK4`, the parameters reproduce the published fit. With the same parameters, the
equation solved exactly fits much worse:

| Simulation | RMSE against the measurements | Mean error |
|---|---|---|
| 2015 parameters, `RK4` (as calibrated) | 0.70 °C | −0.02 °C |
| 2015 parameters, the equation solved exactly | 0.97 °C | −0.46 °C |
| 2016 parameters, `CRN` (as calibrated) | 0.74 °C | −0.04 °C |

![Dischmabach, winter 2005-2006: RK4 keeps the water above 0 °C, the equation solved exactly does not](figures/rk4_calibration_near_its_limit.png)

| Month | RMSE, `RK4` | RMSE, solved exactly | Days with the equilibrium below 0 °C |
|---|---|---|---|
| January | 0.56 °C | 0.99 °C | 77% |
| February | 0.59 °C | 1.21 °C | 83% |
| March | 0.74 °C | 1.64 °C | 38% |
| April | 0.76 °C | 1.49 °C | 1% |
| May to November | 0.54–0.94 °C | 0.53–0.93 °C | 0–4% |
| December | 0.70 °C | 0.74 °C | 41% |

- **The equation puts the winter water at 0 °C.** In January and February its
  equilibrium is below 0 °C on about 80% of days, so the exact solution sits on the
  floor. The measurements do not: they average 0.95 °C in January and 1.14 °C in
  February.
- **`RK4` keeps the water above 0 °C,** because with R = 0.974 a difference from
  equilibrium lasts for weeks (half of it is left after 26 days).
- **So the calibration fitted the winter with a numerical effect.** These parameters
  describe the equation as `RK4` solves it with a one-day step, not the equation itself.
  They cannot be used with another method, or in conditions where the effect differs.

## 7. Stable is not the same as accurate

Over the stable runs of section 5:

| `integrator` | RMS difference from the fine-step solution |
|---|---|
| `CRN` | 0.02–0.10 °C (30 runs) |
| `EXP` | 0.02–0.21 °C (30 runs) |
| `RK4` | 0.01–0.27 °C (12 runs), and 0.75 °C for the case of section 6 |
| `RK2` | 0.11–0.23 °C (8 runs) |
| `EUL` | 0.57–0.93 °C (8 runs) |

A simple test shows why. Let the equilibrium warm steadily, by 0.02 °C a day, with B
constant. The equation then lags behind the equilibrium by 1/B days. This is how much
more each method lags, in hours (negative: ahead):

| B (per day) | The equation lags by | `CRN` | `EXP` | `RK4` | `RK2` | `EUL` |
|---|---|---|---|---|---|---|
| 0.25 | 96 h | 0 | 0.5 | 0 | 0 | −24 |
| 0.5 | 48 h | 0 | 1.0 | 0 | 0 | −24 |
| 1 | 24 h | 0 | 2.0 | 0 | 0 | −24 |
| 1.5 | 16 h | 0 | 2.9 | 0 | 0 | −24 |
| 2.5 | 9.6 h | 0 | 4.5 | 0 | unstable | unstable |
| 5 | 4.8 h | 0 | 7.4 | unstable | unstable | unstable |
| 20 | 1.2 h | 0 | 10.8 | unstable | unstable | unstable |

- **`CRN`, `RK4` and `RK2` follow a steady change exactly** wherever they are stable.
  Their errors come from inputs that change speed, and from B changing with flow.
- **`EXP` lags by up to half a day when B is large,** because it uses the mean of the
  two days' inputs. A calibration absorbs this: calibrated with `EXP` instead of `CRN`,
  the validation RMSE changed by at most 0.023 °C ([V6](../../validation/REPORT.md#v6)).
- **`EUL` runs a day early.** Like the Fortran's, it combines today's water temperature
  with tomorrow's inputs.

## 8. Other flows: stable on the record, unstable in a scenario

In versions 4, 7 and 8, B depends on flow, so stability does too. Here the version 8
parameters calibrated with `RK4` (2015) are run with the recorded flow multiplied by 0.1
to 3, with `Qmedia` kept at its calibration value ([User Guide
§6](../../USER_GUIDE.md#qmedia-keep-it-fixed-when-discharge-changes)).

![Scenario flows: the RMS difference of each method from the fine-step solution, against the flow factor](figures/scenario_flows.png)

| Flow × | Mentue: largest B | Mentue `RK4` | Mentue `RK2` | Rhône: largest B | Rhône `RK4` | Rhône `RK2` |
|---|---|---|---|---|---|---|
| 0.1 | 1.52 | 0.03 | 0.30 | 3.58 | diverged, stopped | diverged, stopped |
| 0.2 | 1.58 | 0.02 | 0.26 | 2.43 | 0.07 | 0.84, warned |
| 0.5 | 2.68 | 0.02 | 0.24, warned | 1.91 | 0.02 | 0.21 |
| 1 (recorded) | 4.39 | 0.04, warned | 0.28, warned | 2.27 | 0.02 | 0.13, warned |
| 1.5 | 6.01 | 0.16, warned | 0.57, warned | 2.53 | 0.01 | 0.10, warned |
| 2 | 7.57 | 0.50, stopped | 0.98, stopped | 2.74 | 0.01 | 0.80, stopped |
| 3 | 10.55 | diverged, stopped | diverged, stopped | 3.06 | 0.01, warned | 3.32, stopped |

*RMS difference from the fine-step solution, °C, and what the package did. `CRN` stayed
within 0.14 °C and `EXP` within 0.22 °C in every case.*

- **On the recorded flows, `RK4` is fine** on both rivers.
- **On the Mentue (a4 = 0.129), floods raise B.** With the flows doubled, B is above the
  limit on only 1.1% of days, but these are consecutive days of a flood. A difference
  can grow 110 times, and the package stops the run.
- **On the Rhône (a4 = 0.718), low flows raise B.** At a tenth of the flow, `RK4`
  diverges. `RK2`, with its lower limit, goes wrong sooner.
- **One case passes with only a warning:** `RK2` on the Rhône at a fifth of the flow is
  0.84 °C off, although a difference can grow only 11 times (see section 9).

## 9. How the package protects you

The package makes these checks around the simulations it reports ([METHODS
§15](../../docs/METHODS.md#15-automatic-checks)):

1. **Before the run: the B check.** It works out the share of days on which B is above
   the method's limit, and how much a difference can grow over a stretch of days. It
   warns if B is above the limit on any day. It stops the run if that happens on more
   than `stability_error_fraction` of days (default 10%), or if a difference can grow
   more than `stability_max_growth` times (default 100).
2. **After the run: the divergence check.** It stops if a temperature is not a number,
   or is above `max_plausible_twat` (default 60 °C).
3. **A note** if you choose `RK4`, `RK2` or `EUL`.
4. **For prediction ranges,** each parameter set is checked in the same way. A set that
   fails is left out and counted (`uncertainty_options.on_divergent_draw: "drop"`, the
   default). If more than `max_divergent_fraction` (default 10%) are left out, the run
   stops.

**Why check before the run?** Because an unstable run can look plausible. The 0 °C floor
cuts off every excursion below 0 °C:

![Three unstable runs on real forcing: EUL zigzags, RK4 sits at 0 °C for months, RK2 falls to 0 °C in a flood](figures/failure_modes.png)

- **`EUL`, Rhône:** flips between 0 °C and about 25 °C instead of blowing up. Its
  highest value is 28.8 °C, so only the B check stops it.
- **`RK4`, Dischmabach:** sits at 0 °C for five months while snowmelt keeps B above the
  limit, and recovers in October. Its highest value is 8.1 °C, so again only the B check
  stops it (B is above the limit on 47% of days).
- **`RK2`, Rhône, version 7 (2015):** falls to 0 °C in the October 2000 flood and needs
  a week to recover. B is above 2 on only 4.2% of days, but in summer 1995 for long
  enough that a difference could grow 800,000 times, so the package stops it.

**Why check the growth, and not only the share of days?** Because what matters is how
many days in a row B stays above the limit, and how far above it. The growth over a
stretch of days is the product of the daily factors of section 3 (`step_amplification`),
so it is known before anything is simulated:

```python
report = stability_report(data)     # data: loaded as in section 2, with the integrator to check
print(report["max_growth"])         # how many times a difference can grow (1.0: never)
print(report["growth_stretch"])     # the first and last day of that stretch (indices)
```

![What predicts a wrong run: the share of days above the limit, and the largest growth over a stretch of days](figures/what_predicts_a_wrong_run.png)

*The 90 runs of the three explicit methods with the 30 published parameter sets.*

- **Left, the share of days is a poor guide.** Runs with B above the limit on 0.1–10% of
  days range from 0.03 °C off to diverged.
- **Right, the growth is a good one.** Where a difference can grow more than 1,000
  times, 46 of 47 runs were more than 1 °C off or diverged, and the other was 0.99 °C
  off. Where it cannot grow more than 10 times, every `RK2` run, and every `RK4` run but
  that of section 6, stayed within 0.34 °C. (`EUL`'s 0.45–0.98 °C there is its own
  inaccuracy, section 7.) The dashed line is the default limit of 100.
- **What it does not catch** is inaccuracy without instability: `EUL` in general, the
  `RK4` calibration of section 6, and `RK2` close to its limit, where it barely damps.
  These are reasons to use `CRN`, rather than to tighten the check.

## Files

| File | What it holds |
|---|---|
| [`run.py`](run.py) | the analysis; draws every figure |
| `output/amplification_factors.csv` | R of each method, B the same every day (section 3) |
| `output/butcher_trees.csv`, `output/stability_function_coefficients.csv` | elementary weights of the trees, and the coefficients of R(z) (section 4) |
| `output/B_series_statistics.csv` | the B series of the 30 published parameter sets (sections 2 and 5) |
| `output/published_parameter_runs.csv` | every method with every parameter set: difference from the fine-step solution, RMSE, share of days above the limit, largest growth, days at 0 °C, the package's response (sections 5 and 9) |
| `output/dischmabach_v5_by_month.csv` | section 6 |
| `output/steady_warming_lag.csv` | section 7 |
| `output/scenario_flows.csv` | section 8 |
| `output/configs/` | the FORWARD settings file of every run |

## References

- Butcher, J. C. (2016). *Numerical Methods for Ordinary Differential Equations*, 3rd
  edition. Wiley.
- Hairer, E. and Wanner, G. (1974). On the Butcher group and general multi-value
  methods. *Computing*, 13, 1–15. (The paper that introduced B-series.)
- Hairer, E., Nørsett, S. P. and Wanner, G. (1993). *Solving Ordinary Differential
  Equations I: Nonstiff Problems*, 2nd edition. Springer. (Chapter II: Runge–Kutta
  methods and their order conditions.)
- Hairer, E. and Wanner, G. (1996). *Solving Ordinary Differential Equations II: Stiff
  and Differential-Algebraic Problems*, 2nd edition. Springer. (Chapter IV: stability
  functions, A- and L-stability.)
- Hairer, E., Lubich, C. and Wanner, G. (2006). *Geometric Numerical Integration*, 2nd
  edition. Springer. (Chapter III: B-series.)
- Hochbruck, M. and Ostermann, A. (2010). Exponential integrators. *Acta Numerica*, 19,
  209–286.
- The published parameters: Piccolroaz et al. (2016) and Toffolon and Piccolroaz (2015),
  cited in [data/switzerland/README.md](../../data/switzerland/README.md).
