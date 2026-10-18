"""
pyair2stream package.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    # Single source of truth: `pyproject.toml`'s `[tool.poetry].version`, read via
    # installed package metadata rather than duplicated as a literal string here.
    __version__ = version("pyair2stream")
except PackageNotFoundError:
    # Running from a source checkout with no installed/editable metadata
    # (e.g. `python -c "import pyair2stream"` without `pip install -e .` first).
    __version__ = "0.5.1"

from .preprocessing import merge_timeseries, read_and_resample
from .pre_analysis import analyze_timeseries


def __getattr__(name):
    # `run`, `RunResult` and `Model` load the model and the optimizers, so they are imported on first
    # use: `import pyair2stream` stays quick for the data-preparation tools above.
    if name in ("run", "RunResult"):
        from . import main, results
        return main.run if name == "run" else results.RunResult
    if name == "Model":
        from .workflow import Model
        return Model
    if name in ("compute_monthly_sensitivity", "plot_monthly_sensitivity"):
        from .sensitivity import compute_monthly_sensitivity, plot_monthly_sensitivity
        return compute_monthly_sensitivity if name == "compute_monthly_sensitivity" else plot_monthly_sensitivity
    raise AttributeError(f"module 'pyair2stream' has no attribute '{name}'")
