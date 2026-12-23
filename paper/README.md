# The journal article

A draft model-description paper for *Geoscientific Model Development* (GMD), split into
the article and its supplement. Both are outlines: each `\prompt{...}` box says what a
paragraph should do and where its evidence is in the repository, and each `\fact{...}`
(in teal) is a number taken from the repository, to be checked again against the release
that is submitted.

| File | What it is |
|---|---|
| `main.tex` | The article: the argument and the main evidence, 4 figures |
| `supplement.tex` | The supplement (Sects. S1–S6): derivations, the detail of each check, 11 further figures |
| `preamble.tex` | Packages and macros shared by both; `\drafttrue` / `\draftfalse` shows or hides the prompts |
| `references.bib` | References for both |
| `figures/` | The figures both include, copied from where they are drawn ([figures/README.md](figures/README.md)) |
| `collect_figures.py` | Copies the figures into `figures/`; `--check` lists missing or stale copies |
| `REVIEWER_ISSUES.md` | Questions a reviewer is likely to ask, the evidence, and what is still to do before submission |

## What goes where

The article keeps each result and the reason for each design choice; the supplement
holds what supports them.

| Topic | Article | Supplement |
|---|---|---|
| Choice of integrator | the B series, the stability limits (Table 4), the evidence in four points, two figures | S1: $A$ and $B$ of every version; the amplification factor; the B-series derivation (Butcher tableaux, elementary weights, the stability function, the limit 2.7853); the growth bound for CRN; every scheme on every published parameter set; the scenario flows |
| Error model and DE-MCMC | the likelihood, the sampler, the convergence rule | S2: the effective number of observations, block scoring, the weekly estimate of ρ, the exact AR(1) likelihood and why it was rejected; the sampler's settings and the reviewer questions they answer |
| Cross-validation | the method, and the caveats of the conformal margins in a sentence | S3: the correction of yearly statistics; the definition of the margins, and why they have no finite-sample guarantee |
| Validation | the table of 20 checks, the main results, the V19 figure | S4: each check's question, criterion and result; the V1 and V15 figures; how coverage is pooled across rivers |
| CAMELS-CH (81 Swiss rivers) | three findings and a figure | S5: method, skill, intervals, parameters and correlations in full |
| Software | architecture and checks, the example | S6: every check, an annotated settings file, the example's figure |

The derivations of S1 and S2 are transcribed from
[examples/09_integrator_stability/README.md](../examples/09_integrator_stability/README.md)
(whose `run.py` computes and checks every number) and
[docs/ERROR_MODEL.md](../docs/ERROR_MODEL.md); change them there first.

## Build

From `paper/`, with a TeX distribution (TeX Live with `latexmk`). The two documents
refer to each other (the article cites the supplement's labels as `S-<label>`, the
supplement the article's as `M-<label>`, through `xr-hyper`), so build them twice:

```bash
cd paper && latexmk -pdf main.tex supplement.tex && latexmk -g -pdf main.tex supplement.tex
```

Build files and PDFs are not committed. To hide the prompts, change `\drafttrue` to
`\draftfalse` in `preamble.tex`.

## Before submission

The list is at the end of
[REVIEWER_ISSUES.md](REVIEWER_ISSUES.md#still-to-do-before-submission): write the text,
mint the software DOI, rerun the validation suite and the CAMELS-CH notebook on the
release and update every `\fact{}`, refresh the figures (`python
paper/collect_figures.py`), and move both documents into the Copernicus template.
