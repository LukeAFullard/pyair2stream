"""validation/run_all.py deletes only the files that it writes again."""

import os

VALIDATION = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "validation")


def test_a_run_keeps_the_reports_of_the_scripts_outside_the_suite(monkeypatch):
    monkeypatch.syspath_prepend(VALIDATION)
    import run_all
    outside = ["CAMELS_CH.md", "CAMELS_CH_rivers.csv", "V15_long_chain.md", "V15_long_chain_08KH006.csv"]
    own = ["V1.md", "V1_1.csv", "V15.md", "V15_2.csv", "V15_parameter_intervals.png"]
    every = {code for code, _ in run_all.CHECKS}
    assert run_all.outputs_of(every, outside + own) == own
    assert run_all.outputs_of({"V1"}, outside + own) == ["V1.md", "V1_1.csv"]
    # Every file kept in the repository belongs to a check or to one of those scripts.
    for folder in ("reports", "results", "figures"):
        names = os.listdir(os.path.join(VALIDATION, folder))
        kept = set(names) - set(run_all.outputs_of(every, names))
        assert all(n.startswith(("CAMELS_CH", "V15_long_chain")) for n in kept), kept
