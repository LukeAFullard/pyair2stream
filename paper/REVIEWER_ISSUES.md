# Likely reviewer questions for the methods paper

This is a working note for the author, not package documentation. For each
question it gives the evidence already in the repository, the answer the paper
should give, and where in `main.tex` (the article) or `supplement.tex` (its
supplement, Sects. S1–S6) to give it. Numbers come from the full
validation run at commit 156559e (`validation/REPORT.md`), made after the
changes to the MCMC convergence rule and the jackknife formula; it reproduces
every result of the earlier run at 0f7b994 (see `CHANGELOG.md`, Unreleased).

## Contribution and framing

**1. "This is a port. What is new science?"**
Evidence: the comparison table (Sect. "What pyair2stream adds"); the stability
analysis (V2, V6, V13); uncertainty quantification and its validation (V4, V5,
V18 to V20).
Answer: give three contributions: (i) the finding that explicit schemes fail
on published parameter sets without any warning, with a check that catches
this; (ii) uncertainty methods for autocorrelated errors, tested against
stated criteria, with the failures reported (only V20's criteria were fixed
before the data were seen; see question 11); (iii) validation on 56 rivers, including 30 chosen
by a rule before any model was run on them (V20). Keep the port itself short.

**2. "Are the claims about errors in the Fortran fair to its authors?"**
Evidence: V1 (same results under the same settings); METHODS §17 lists each
difference and why it was made.
Answer: separate "differences in defaults" (CRN, DE) from "corrections" (the
PSO initial best, the PSO stopping test, weekly aggregation, the seasonal phase
of records not starting on 1 January). Give the Fortran line or behaviour for
each one. Say that the model and its science are the original authors'.

**3. "Is the 2015 paper's use of RK4 wrong?"**
Evidence: the 2015 (RK4) parameters run with CRN differ from the published
errors by up to 0.32 °C (V13). The 2016 (CRN) parameters diverge with RK4 in 8
of 15 sets (V2); in V6 the stability check stops RK4 in 10 of 15 sets.
Answer: a calibration with RK4 learns to stay inside RK4's limit, so the 2015
results are consistent with the scheme they used. The risk is in reusing
parameters with another scheme, or running scenarios at other discharges.
State V2 and V6 as separate checks so that 8 and 10 do not look inconsistent.

## Error model and likelihood

**4. "A single AR(1) is too simple: errors are heteroscedastic, seasonal, and
have fast and slow parts."**
Evidence: V4 cases H and I (fast + slow noise: 90% intervals held 90.2% and
90.0%); V9 (weekly ρ holds the 90% ranges
at 89–96%, ρ from consecutive days at 78–89%); METHODS §12 "Error
persistence".
Answer: the weekly-scale ρ is an effective approximation that keeps 7- and
30-day means calibrated. Cite McInerney et al. (2020) for richer models, and
name these as future work.

**5. "σ and ρ are fixed at the best fit, not sampled."**
Evidence: METHODS §13 ("their own uncertainty is not added").
Answer: say so in the uncertainty section. The argument to make, and if
possible show for one river, is that with several years of daily residuals
their sampling error is small next to the misses the coverage checks find, and
that the conformal margins absorb what remains at a site. Do not claim the
intervals are fully Bayesian.

**6. "Is the DE-MCMC converged? Split-R̂ over coupled ensemble walkers is
optimistic."**
Evidence: the convergence rule (at least 50 autocorrelation times after
burn-in, split-R̂ < 1.01); the known-answer correlated-Gaussian test
(`tests/test_mcmc_sampler.py`); runs that did not converge are reported (V15:
6 of 23 stations within 100,000 steps; V18: 17 of 23 with both ρ; V20: 29 of
30).
Answer: report the counts that did not converge and exclude them from the
coverage results, as now. Mention that split-R̂ across walkers of one ensemble
is a weaker check than independent chains, which is why the 50τ rule is
strict.

## Parameters

**7. "The parameters are not identifiable (equifinality)."**
Evidence: published parameters lie outside both the DE-MCMC and the jackknife
intervals at several British Columbia stations; the published a4 is at or near
its lower bound at 14 of 23 stations; the optimizer seed alone changed
jackknife standard errors by a factor of 0.65 to 1.41 (METHODS §11;
`docs/PUBLISHED_RESULTS.md`).
Answer: state it plainly. The package reports predictions with intervals; the
parameters should not be interpreted one at a time. This is also why two
independent parameter-interval methods are given.

**8. "The prior is uniform within bounds taken from the original authors.
Do results depend on them?"**
Evidence: V4 synthetic cases; a4 at its bound (item 7).
Answer: name it as a limitation (already in the Discussion prompt). If time
allows, add one sensitivity run with wider bounds for one river.

**9. "One-at-a-time sensitivity is not global sensitivity."**
Answer: agreed; it is a local diagnostic. The DE-MCMC correlation matrix and
dotty plots show interactions. A Sobol analysis is out of scope.

## Intervals, coverage and probabilities

**10. "The intervals undercover on held-out data."**
Evidence: 90% intervals held on 84.8–90.0% of validation days (V5), 86.3% of
held-out days in British Columbia (V18), and less on the hottest days for
version 5 (83–84%, V14). V5, V14 and V18 fail their criteria.
Answer: report the failures, as the paper plans to. The cause is error the
model structure cannot represent, not the sampler: V4 passes on synthetic data
where the error model is correct (cases H and I there test a fast + slow error
an AR(1) only approximates). With the conformal margins, 90% intervals held on
89.5% of held-out days and 90.7% of later-year days in British Columbia (V19),
and on 89.6–93.0% of days and 7- and 30-day means on new rivers (V20).

**10a. "Does V20's range for a new river hold elsewhere?"**
Evidence: an exploratory run on 81 Swiss rivers (CAMELS-CH, notebook defaults,
`validation/reports/CAMELS_CH.md`): 90% intervals held on 87.3% (85.4–89.0%)
of held-out days without the margins and 87.5% (85.7–89.2%) with them; 33
rivers below 88%, 9 below 85%; a new river 83–95% (years as blocks), against
88–98% in V20.
Answer: say the V20 range is regional. Pooled coverage is in line with V5 and
V18; the spread between rivers is not, and the margins, learned on earlier
years, do not lift rivers whose later years shift. Report the run as
exploratory (no criteria fixed in advance).

**10b. "Whole years are off by more than an AR(1) allows."**
Evidence: V18 and V20 part C (43 of 160 and 31 of 260 held-out yearly means beyond two
standard deviations); V21: 90% ranges of season and yearly means held in 79% and 74% of
held-out years as simulated, 90% with `scenario.correct_mean`; in later years 87% and 84%,
and 96%. V21 fails its criterion (85–95%) by being slightly too wide.
Answer: say that ranges of means over more than about a month come from the held-out years
and not from the error model. V21's criteria were committed (b9611dd) before its full run;
the approach itself was chosen knowing V18's yearly errors.

**11. "Who chose the pass criteria?"**
Evidence: V20's criteria (V19's) were fixed before any model was run on its 30
rivers (`CHANGELOG.md`, Unreleased).
Answer: state where criteria were fixed in advance (V20) and where they were
set during development (the others). Do not call V1 to V19 pre-registered.

**12. "Conformal margins: what guarantee do they have?"**
Evidence: `cross_validation.conformal_margin` takes the plain quantile of the
held-out scores, each year weighted equally, without the (n + 1)/n correction.
Answer: no exact finite-sample guarantee; the margins are checked out of
sample instead (`inside_after`, V19, V20). Exchangeability of years fails
under a trend in climate or in the catchment, and one margin is used for all
seasons. Both are stated in a sentence in the article (Conformal margins) and
in full in the supplement (S3.2).

**13. "Pooling coverage across rivers."**
Evidence: two-way (pigeonhole) bootstrap intervals; random-effects
meta-analysis of rivers (Cochran's Q, I², prediction range for a new river).
Answer: pooling raw proportions near 0.9 slightly favours high-coverage
rivers compared with a logit transform; the prediction range is truncated at
[0, 1]. Said in the supplement (S4.1, Pooling coverage across rivers).

**14. "Are the exceedance probabilities reliable?"**
Evidence: V9 fails: on real rivers the 90% ranges of yearly statistics held in
80–93% of river-years; Brier skill score −0.03 to 0.42 against past-year
frequencies, 0.11 to 0.51 after the cross-validated correction.
Answer: report as is. The additive correction suits peaks better than counts
of days above a threshold (V18): it moves their mean, not their spread, and
corrected counts below zero are set to zero.

## Use beyond the calibration data

**14b. "Did you select the methods on the rivers you validate them on?"**
Evidence: partly. V21 suggested a new range for counts of warm days on 56 rivers. Tested
with criteria committed in advance on 77 Swiss rivers not used before for this
(`validation/reports/CAMELS_CH_DAY_COUNTS.md`), it failed and was dropped. The same rivers
confirm the corrected yearly peaks (88–91%) in held-out and later years.
Answer: report the failed test. The corrections contain no constants fitted to our rivers;
each user's own held-out years supply them.

**14c. "How long does a calibration stay valid?"**
Evidence: `validation/reports/CAMELS_CH_LATER_YEARS.md` (exploratory). Corrected 90% ranges of
season means held in 88–89% of the first five later years and 71–80% after them, counts of
warm days in 82–83% and 62–63%; 92% of rivers were warmer than predicted.
Answer: state it as a main limitation, next to V10, and do not present long-range climate
runs as forecasts with calibrated ranges. V20 and V21 have only a few later years per river,
so their later-year results do not contradict this.

**15. "Can the model be used for climate-change scenarios?"**
Evidence: V10 fails: calibrated on the coolest or highest-flow third of the
years, the model predicted the warmest and lowest-flow years better than both
simple alternatives in 10 of 12 cases, but 90% intervals held on 83.6–91.6%.
Answer: extrapolation works for the mean prediction within the range tested;
intervals are less reliable. Parameters may change with climate (Discussion).

**16. "How does it compare with regression, machine learning and
energy-balance models?"**
Evidence: V17: version 8 beat every regression on 3 of 3 Swiss and 20 of 23
British Columbia rivers.
Answer: keep the comparison to simple benchmarks, which the package and
validation cover. Position against LSTM and energy-balance models in the
Discussion (already prompted), without claiming to be better.

**17. "Are the validation rivers representative?"**
Evidence: Switzerland (the original authors' 3 rivers), British Columbia (23,
from an independent group's study), north-eastern United States (30, selected
by a stated rule, `data/usa_northeast/download.py`). V20 uses Daymet air
temperature at the gauge, not a station measurement. 08HA002 is regulated.
Answer: say what kinds of river the three regions do not cover (for example
large regulated rivers, or arid and intermittent rivers).

## Software

**18. "How was the software tested?"**
Evidence: 533 tests; golden tests against the compiled Fortran (they need the
`fortran/upstream` submodule and gfortran, README "Is it correct?"); CI on
several Python versions, the locked dependencies and the oldest accepted ones.
Answer: as in the Software testing prompt.

**19. "Licence."**
Evidence: CC BY-SA 3.0, inherited from the original code.
Answer: reviewers may note that Creative Commons licences are not designed for
software. A change would need the original authors' agreement; say that the
licence follows the original.

**20. "What does it cost to run?"**
Evidence: one 9-year daily simulation under a millisecond; a DE calibration
(about 30,000 simulations) about 20 s on one core; DE-MCMC and cross-validation
minutes per river; the full validation 4 to 5 h on 4 cores.
Answer: as in the Discussion prompt.

## Still to do before submission

- The 82 values marked `\fact{}` in `main.tex` were checked on 2026-12-20
  against the validation run at 156559e, the example READMEs and the test
  count; one was corrected (the abstract's 87–90% coverage on held-out data,
  which had no source, is now 85–91%: V5, V18, V19 and V20 without margins).
  Many of them now sit in `supplement.tex`, moved unchanged when the paper was
  split. The supplement adds values transcribed from
  `examples/09_integrator_stability/README.md` (the B statistics table, the
  RK4 limit 2.7853, the 10,997 steps matched to 1.2 × 10⁻¹⁵) and
  `docs/METHODS.md` §12 (intervals 1.6–4.4 times too wide); check those
  against the example's `run.py` output. Check every value again if the code
  changes before submission, then remove the markers.
- The `\fact{}` values of the regional check (Sect. sec:regional) come from
  `validation/reports/CAMELS_CH.md` (notebook run of 2026-12-20 at 48861c1),
  not from the validation suite; rerun the notebook and
  `validation/camels_ch_regional.py` with the release submitted.
- `validation/run_all.py` was rerun in full at 4aa22b7 (2026-12-23), after `noise_model:
  "iid"`, `likelihood: "exact"` and the significance column were removed. Every verdict is as at
  844943b. V4 has no cases B, C and D any more, and case A now uses the default error model (its
  90% parameter ranges held 92% of the time). V5 compares with independent errors
  (`ar1_rho: 0`). For the removed options, cite the V4 and V5 reports at 5c6f058
  (`docs/ERROR_MODEL.md` §7). Rerun it (about 6 hours) only if `pyair2stream/` changes before
  the release.
- Add V21 (season and yearly means) to the table of checks and to the results; both files
  still describe 20 checks.
- Turn the `\prompt{}` blocks of both files into text.
- Figures: `main.tex` (4 figures) and `supplement.tex` (11) include the
  copies in `paper/figures/`. After any rerun,
  `python paper/collect_figures.py` refreshes them (`--check` lists stale
  copies). They are 150 dpi PNGs; redraw at the resolution the journal asks for.
- Mint the Zenodo DOI and replace `zenodo.XXXXXXX` in `preamble.tex` and the
  TODO in `CITATION.cff`; add the author affiliation (`main.tex`,
  `supplement.tex`).
- Move both documents into the Copernicus template; GMD publishes the
  supplement as a separate PDF. Both build with TeX Live today
  (`paper/README.md`).
