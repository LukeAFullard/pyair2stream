"""Copy the paper's figures into paper/figures/, or check that the copies are current.

The figures are made elsewhere in the repository (the validation suite, the examples, the docs);
main.tex and supplement.tex include the copies in paper/figures/, so the folder can be submitted
as it is.

    python paper/collect_figures.py           copy every figure below into paper/figures/
    python paper/collect_figures.py --check   exit 1 if a copy is missing or differs from its source

Rerun it after the validation suite, an example or validation/camels_ch_regional.py redraws a
figure. A figure in main.tex or supplement.tex that is not listed here, or listed but in neither,
is an error.
"""
import argparse
import filecmp
import os
import re
import shutil
import sys

PAPER = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(PAPER)
OUT = os.path.join(PAPER, "figures")
TEX = ("main.tex", "supplement.tex")

# (file name in paper/figures, source relative to the repository, how it is made)
FIGURES = [
    ("U01_pipeline.png", "docs/figures/U01_pipeline.png", "docs (drawn once)"),
    ("amplification.png", "examples/09_integrator_stability/figures/amplification.png", "example 09"),
    ("b_series_published.png", "examples/09_integrator_stability/figures/b_series_published.png", "example 09"),
    ("every_integrator_every_version.png",
     "examples/09_integrator_stability/figures/every_integrator_every_version.png", "example 09"),
    ("failure_modes.png", "examples/09_integrator_stability/figures/failure_modes.png", "example 09"),
    ("what_predicts_a_wrong_run.png", "examples/09_integrator_stability/figures/what_predicts_a_wrong_run.png",
     "example 09"),
    ("rk4_calibration_near_its_limit.png",
     "examples/09_integrator_stability/figures/rk4_calibration_near_its_limit.png", "example 09"),
    ("V1_max_difference.png", "validation/figures/V1_max_difference.png", "validation suite, V1"),
    ("V15_british_columbia.png", "validation/figures/V15_british_columbia.png", "validation suite, V15"),
    ("V19_levels.png", "validation/figures/V19_levels.png", "validation suite, V19"),
    ("CAMELS_CH_regional.png", "validation/figures/CAMELS_CH_regional.png",
     "validation/camels_ch_regional.py, from the CAMELS-CH notebook"),
    ("peak_7day_mean.png", "examples/03_compliance/figures/peak_7day_mean.png", "example 03"),
    ("butcher_trees.png", "examples/09_integrator_stability/figures/butcher_trees.png", "example 09"),
    ("b_against_discharge.png", "examples/09_integrator_stability/figures/b_against_discharge.png", "example 09"),
    ("stability_regions.png", "examples/09_integrator_stability/figures/stability_regions.png", "example 09"),
    ("scenario_flows.png", "examples/09_integrator_stability/figures/scenario_flows.png", "example 09"),
]


def figures_in_tex():
    """File names of every \\includegraphics in main.tex and supplement.tex, commented-out ones
    included, and the figures named in the text as \\texttt{<name>.png}."""
    tex = "".join(open(os.path.join(PAPER, f), encoding="utf-8").read() for f in TEX)
    names = set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex))
    names |= {n.replace("\\_", "_") for n in re.findall(r"\\texttt\{([^}]+\.png)\}", tex)}
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="only check; copy nothing")
    args = ap.parse_args()

    listed = {name for name, _, _ in FIGURES}
    in_tex = figures_in_tex()
    problems = [f"in the .tex files but not listed here: {n}" for n in sorted(in_tex - listed)]
    problems += [f"listed here but in neither .tex file: {n}" for n in sorted(listed - in_tex)]
    os.makedirs(OUT, exist_ok=True)
    for name, source, _ in FIGURES:
        src, dst = os.path.join(REPO, source), os.path.join(OUT, name)
        if not os.path.exists(src):
            problems.append(f"source missing: {source}")
        elif args.check:
            if not os.path.exists(dst):
                problems.append(f"not copied: {name}")
            elif not filecmp.cmp(src, dst, shallow=False):
                problems.append(f"out of date: {name} (from {source})")
        else:
            shutil.copy2(src, dst)
    extra = sorted(set(f for f in os.listdir(OUT) if f.endswith((".png", ".pdf"))) - listed)
    problems += [f"in paper/figures but not listed here: {n}" for n in extra]
    for p in problems:
        print(p)
    if not problems:
        print(f"{len(FIGURES)} figures {'current' if args.check else 'copied'} in paper/figures/")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
