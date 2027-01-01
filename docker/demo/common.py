"""Runs the authors' main.py unmodified on a private copy and records the numbers it only plots."""

import os
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def make_copy():
    """Copy package and data to a temporary directory (the experiments write figures beside their sources)."""
    work = Path(tempfile.mkdtemp(prefix="loci_"))
    for name in ("interactive_incremental_learning", "data"):
        shutil.copytree(REPO / name, work / name)
    sys.path.insert(0, str(work))
    return work


def record_main(work, experiments, seed=0):
    """Run `main.py --experiment <experiments> --plot` and return the recorded predictions and stiffness curves."""
    from interactive_incremental_learning.common.tp_kmp import TPKMP
    from interactive_incremental_learning.experiments import calculate_variable_stiffness as cvs

    log = {"plots": [], "stiffness": [], "model": None, "frames": None}
    plot, stiff = TPKMP.plot_demonstrations, cvs._compute_stiffness

    def plot_wrapper(self, **kw):
        log["plots"].append(
            {
                "name": Path(kw["output_file_path"]).stem,
                "mean": kw["mu_global"].get_array(self.output_data_structure).copy(),
                "var": np.array(kw["variance_global"]),
                "local": [m.get_array(self.output_data_structure).copy() for m in kw["mu_local"]],
                "local_var": np.array(kw["sigma_pred_local"]).reshape(len(kw["mu_local"]), -1, 7),
            }
        )
        return plot(self, **kw)

    def stiff_wrapper(model, x_test, frames, params):
        res = stiff(model, x_test, frames, params)
        log["stiffness"].append(
            {
                "l": float(np.ravel(model.tp_kmp[0].l)[0]),
                "via": model.tp_kmp[0].nb_via,
                "t": x_test,
                "comb": res[1],
                "split": res[2],
            }
        )
        if log["model"] is None:  # first call: l = 0.1, no via-point; kept for the comparison with independent.py
            log["model"], log["frames"] = model, frames
        return res

    TPKMP.plot_demonstrations, cvs._compute_stiffness = plot_wrapper, stiff_wrapper
    argv = sys.argv
    try:
        np.random.seed(seed)
        sys.argv = ["main.py", "--experiment", experiments, "--plot"]
        runpy.run_path(str(work / "interactive_incremental_learning" / "main.py"), run_name="__main__")
    finally:
        sys.argv = argv
        TPKMP.plot_demonstrations, cvs._compute_stiffness = plot, stiff
    return log


def save_figures(work):
    """Copy the figures to OUT_DIR if it is set."""
    out = os.environ.get("OUT_DIR")
    if out:
        for svg in (work / "interactive_incremental_learning" / "experiments").glob("*.svg"):
            shutil.copy(svg, out)
    return out


def drop_time(t, g, level):
    """First time after t = 1 at which the stiffness is below `level`."""
    idx = np.where((t > 1.0) & (g < level))[0]
    return float(t[idx[0]]) if len(idx) else float("nan")
