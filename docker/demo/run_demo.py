"""Demo: the four experiments of the authors' main.py, checked against the paper and an independent implementation."""

import json
import sys
from pathlib import Path

import numpy as np
from common import drop_time, make_copy, record_main, save_figures
from independent import diag_only, fuse, kmp, stiffness

WORK = make_copy()
from interactive_incremental_learning import TPKMPConfigParams  # noqa: E402

RES = {}


def check(key, ok, text):
    """Print and store one criterion."""
    RES[key] = {"pass": bool(ok), "detail": text}
    print(f"[demo] {'PASS' if ok else 'FAIL'} {key}: {text}", flush=True)


def reference(trained):
    """Reference distributions (s, mu, Sigma) of the local KMPs."""
    return [(k.x_in[:, 0], k.mu_block.reshape(-1, 7), np.array(k.sigma)) for k in trained.tp_kmp]


p = TPKMPConfigParams()
settings = (p.k_gmm, p.lambda1, p.lambda2, p.alpha, p.length_scale_of_the_kernel, p.kernel_function, p.number_of_test_points)
log = record_main(WORK, "0123")
runs = {r["name"]: r for r in log["plots"]}
t = np.linspace(0, 1, 500)

model, fobj = log["model"], log["frames"]
check(
    "B settings",
    settings == (12, 0.1, 1, 1, 0.1, "matern2", 500),
    f"{settings}, demonstrations M={len(model.data_handler)} (paper 4)",
)

paper = json.loads((Path(__file__).parent / "paper_fig7_8.json").read_text())
before = {r["l"]: r for r in log["stiffness"] if r["via"] == 0}
after = {r["l"]: r for r in log["stiffness"] if r["via"] > 0}
for key, panel, field in (("C1 Fig.7 left", "fig7_left", "comb"), ("C2 Fig.7 right", "fig7_right", "split")):
    parts, worst = [], 0.0
    for length, r in before.items():
        x, y = (np.array(v) for v in paper[panel][f"{length:.1f}"])
        ref = np.interp(r["t"], x, y)
        err = np.sqrt(np.mean((r[field] - ref) ** 2)) / ref.max()
        worst = max(worst, err)
        parts.append(f"l={length:.1f}: RMSE {100 * err:.1f} %, max {r[field].max():.0f} (paper {ref.max():.0f})")
    check(key, worst <= 0.05, "; ".join(parts))
drop = {f: {k: drop_time(r["t"], r[f], 0.1 * r[f].max()) for k, r in before.items()} for f in ("comb", "split")}
text = f"combined {[round(v, 3) for v in drop['comb'].values()]}, split {[round(v, 3) for v in drop['split'].values()]}"
check("C3 split is faster", all(drop["split"][k] < drop["comb"][k] for k in before), f"time below 10 %: {text}")
spread = {f: np.ptp(list(v.values())) for f, v in drop.items()}
check("C4 less sensitive to l", spread["split"] < spread["comb"], f"spread {spread['comb']:.3f} -> {spread['split']:.3f}")
low = {}
for length, r in after.items():
    gap = (r["t"] > 1.0) & (r["t"] < 1.1)
    low[length] = (r["split"][gap].min() / r["split"].max(), r["split"][-1] / r["split"].max())
text = "; ".join(f"l={k:.1f}: min in (1, 1.1) {100 * v[0]:.0f} %, at 1.25 {100 * v[1]:.1f} %" for k, v in low.items())
check("C5 Fig.8 compliant for all l", all(max(v) < 0.1 for v in low.values()), text)

base, via, cam = runs["generalization"], runs["adding_via_points"], runs["adding_frames"]
target = np.array([-0.13, -0.678, 0.064])
at = [int(np.argmin(abs(t - x))) for x in (0.80, 0.81, 0.82)]
dist = 1e3 * np.linalg.norm(via["mean"][at, :3] - target, axis=1).max()
change = 1e3 * np.linalg.norm(via["mean"][:, :3] - base["mean"][:, :3], axis=1)
was = 1e3 * np.linalg.norm(base["mean"][at, :3] - target, axis=1).max()
check("E1 via-point met", dist <= 5, f"max distance to the commanded point {dist:.1f} mm (before {was:.1f} mm)")
check(
    "E2 via-point local",
    change[abs(t - 0.81) > 0.3].max() < 5,
    f"max change for |dt|>0.3: {change[abs(t - 0.81) > 0.3].max():.2f} mm",
)
ratio = np.sqrt(via["var"][at, :3] / base["var"][at, :3]).max()
check("E3 uncertainty collapses", ratio < 0.1, f"std at the via-point / before = {ratio:.4f}")
target = np.array([0.3989, 0.0085, 0.0849])
mid = int(np.argmin(abs(t - 0.5)))
dist = 1e3 * np.linalg.norm(cam["mean"][mid, :3] - target)
was = 1e3 * np.linalg.norm(via["mean"][mid, :3] - target)
change = 1e3 * np.linalg.norm(cam["mean"][:, :3] - via["mean"][:, :3], axis=1)
check("F1 new frame's via-point met", dist <= 5, f"distance {dist:.2f} mm (before {was:.1f} mm)")
check(
    "F2 new frame local",
    change[abs(t - 0.5) > 0.3].max() < 5,
    f"max change for |dt|>0.3: {change[abs(t - 0.5) > 0.3].max():.2f} mm",
)

# Independent implementation, same reference distributions, extended horizon, epistemic term as in eq. (4)
t_ext = np.linspace(0, 1.25, 500)[::5]
mu_l, tot_l, ep_l, al_l = model.predict(t_ext)
own = [kmp(s, m, c, t_ext, 0.1) for s, m, c in reference(model)]
raw = [k.mean() for k in model.tp_kmp]
e_mean = 1e3 * max(np.abs(o[0][:, :3] - r[:, :3]).max() for o, r in zip(own, raw))
errs = []
for i, lib in ((1, tot_l), (2, ep_l), (3, al_l)):
    a = np.array([np.einsum("tii->ti", o[i]) for o in own])
    b = lib.reshape(a.shape)
    big = np.maximum(a, b) > 1e-7
    errs.append(float((np.abs(a - b)[big] / a[big]).max()))
fr = fobj.get_array(fobj.get_data_structure())
unit = [
    o[0] / np.r_["-1", np.ones((len(t_ext), 3)), np.repeat(np.linalg.norm(o[0][:, 3:], axis=1)[:, None], 4, 1)] for o in own
]
own_f = [fuse(unit, [diag_only(o[i]) for o in own], fr) for i in (1, 2, 3)]
lib_f = model.fuse_predictions(
    pred_frames_obj=fobj, sigma_pred=tot_l, sigma_pred_aleatoric=al_l, sigma_pred_epistemic=ep_l, mu_pred=mu_l
)
lib_mean = lib_f[0].get_array(model.output_data_structure)
e_fused = 1e3 * np.abs(own_f[0][0][:, :3] - lib_mean[:, :3]).max()
g_comb, g_split = (log["stiffness"][0][k][::5] for k in ("comb", "split"))
o_comb, o_split = stiffness(*(f[1] for f in own_f))
e_g = max(np.abs(g_comb - o_comb).max(), np.abs(g_split - o_split).max()) / g_comb.max()
check(
    "G independent implementation",
    e_mean <= 0.1 and max(errs) <= 0.01 and e_fused <= 0.1 and e_g <= 0.01,
    f"local mean {e_mean:.1e} mm; variance total/epistemic/aleatoric {errs[0]:.1e}/{errs[1]:.1e}/{errs[2]:.1e}; "
    f"fused mean {e_fused:.1e} mm; stiffness {100 * e_g:.2f} %",
)
norms = np.concatenate([np.linalg.norm(m[:, 3:], axis=1) for r in runs.values() for m in [r["mean"], *r["local"]]])
check("H unit quaternions", np.abs(norms - 1).max() <= 1e-6, f"max | |q| - 1 | = {np.abs(norms - 1).max():.1e}")

out = save_figures(WORK)
if out:
    (Path(out) / "demo_results.json").write_text(json.dumps(RES, indent=1))
    np.savez(
        Path(out) / "demo_runs.npz",
        **{f"{n}_{k}": np.array(r[k]) for n, r in runs.items() for k in ("mean", "var")},
        **{f"stiff_{r['via']}_{r['l']:.1f}_{f}": r[f] for r in log["stiffness"] for f in ("comb", "split")},
    )
failed = sorted(k.split()[0] for k in RES if not RES[k]["pass"])
KNOWN = ["C2", "C5", "E1", "G"]  # failures found and explained in the replication log; the thresholds were not changed
print(f"[demo] criteria failed: {failed}; documented failures: {KNOWN}")
ok = set(failed) <= set(KNOWN)
print(
    "[demo] RESULT: " + ("PASS as a PARTIAL replication (only the documented criteria fail)" if ok else "FAIL (new deviation)")
)
sys.exit(0 if ok else 1)
