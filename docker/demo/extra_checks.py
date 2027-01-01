"""Checks beyond the demo (ours, not in the paper): causes of the deviations, seeds, leave-one-demonstration-out."""

# ruff: noqa: E402  (the package is imported from the temporary copy)
import copy
import json
import os
from pathlib import Path

import numpy as np
from common import drop_time, make_copy
from independent import diag_only, frame_matrix, fuse, kmp, stiffness

make_copy()
from interactive_incremental_learning import ConfigParams, TPKMPConfigParams, initialize_tpkmp
from interactive_incremental_learning.common.data_object import DataObject, DataObjectType
from interactive_incremental_learning.common.tp_kmp import TPKMP

CFG = ConfigParams()
OUT = {}
T1 = np.linspace(0, 1, 500)
T2 = np.linspace(0, 1.25, 500)
NEW = np.array([[0.3294, 0.5512, 0.1555, 1, 0, 0, 0], [-0.107, -0.6954, 0.0672, 0.707, 0, 0, -0.707]])
VIA = np.array([-0.13, -0.678, 0.064, 0.0103, -0.3385, -0.9408, -0.0136])


def say(key, value):
    """Print and store one result."""
    OUT[key] = value
    print(f"[extra] {key}: {value}", flush=True)


def train(length=0.1, seed=0):
    """Authors' model for one kernel length."""
    np.random.seed(seed)
    model, _, frames = initialize_tpkmp(CFG, TPKMPConfigParams(length_scale_of_the_kernel=length))
    return model, frames


def obj(rows):
    """Frame rows to a DataObject."""
    return DataObject(np.array(rows, float), CFG.frames_data_structure, DataObjectType.ARRAY_2D)


def predict(model, frames, t):
    """Fused mean and variances (total, epistemic, aleatoric), plus the local predictions."""
    mu, tot, ep, al = model.predict(t)
    f = model.fuse_predictions(
        pred_frames_obj=obj(frames), sigma_pred=tot, sigma_pred_aleatoric=al, sigma_pred_epistemic=ep, mu_pred=mu
    )
    return f[0].get_array(model.output_data_structure), f[1:], [m.get_array(model.output_data_structure) for m in mu], tot


def to_local(point, frame):
    """Global pose to the frame's coordinates (own implementation)."""
    a, b = frame_matrix(frame)
    return a.T @ (point - b)


blocks = lambda v: np.einsum("ti,ij->tij", v, np.eye(v.shape[1]))  # noqa: E731
paper = json.loads((Path(__file__).parent / "paper_fig7_8.json").read_text())
m01, frame_objs = train()
FR = [f.get_array(f.get_data_structure()) for f in frame_objs]
say("frames of the demonstrations (x y z)", [np.round(f[:, :3], 3).tolist() for f in FR])

say("frame quaternions (w x y z), demonstrations", [np.round(f[:, 3:], 2).tolist() for f in FR])

# 1. Which c2 / regularisation gives the paper's Fig. 7 right and 8 right?
curves = {}
for length in (0.1, 0.2, 0.3):
    m, _ = train(length)
    for via in (False, True):
        if via:
            m.predict(T2)
            v = obj([[0.5, 0.2, 0.25, 1, 0, 0, 0]])
            for i in (0, 1):
                m.add_via_points_locally_to_kmp(kmp_idx=i, time_stamps_for_insertions=[1.10], via_local=[v], variance=1e-6)
        for k in m.tp_kmp:
            k.epi_reg = 1e-8
            k.update_K()
        curves[length, via] = [blocks(x) for x in predict(m, FR[0], T2)[1]]
        if via and length == 0.1:
            loc = predict(m, FR[0], T2)[2]
            j = int(np.argmin(abs(T2 - 1.1)))
            glob = [frame_matrix(f)[0][:3, :3] @ q[j, :3] + f[:3] for f, q in zip(FR[0], loc)]
            say(
                "exp. 3 via-point: distance between the two frames' global targets [mm]",
                round(1e3 * float(np.linalg.norm(glob[0] - glob[1])), 1),
            )
for c2, inside in ((1.5e-3, True), (1.5e-3, False), (1.5e-4, True), (1.5e-4, False)):
    row, drops, gaps = [], [], []
    for length in (0.1, 0.2, 0.3):
        g = stiffness(*curves[length, False], c2=c2, reg_inside=inside)[1]
        x, y = (np.array(v) for v in paper["fig7_right"][f"{length:.1f}"])
        row.append(round(100 * float(np.sqrt(np.mean((g - np.interp(T2, x, y)) ** 2)) / y.max()), 1))
        drops.append(round(drop_time(T2, g, 0.1 * g[T2 <= 1].max()), 3))
        h = stiffness(*curves[length, True], c2=c2, reg_inside=inside)[1]
        gaps.append(round(100 * float(h[(T2 > 1) & (T2 < 1.1)].min() / h.max()), 1))
    say(
        f"c2={c2:g}, regulariser {'as coded' if inside else 'as written'}",
        f"plateau {g.max():.0f}; Fig.7-right RMSE % {row}; 10 % time {drops}; Fig.8 minimum before the via-point % {gaps}",
    )
row = []
for length in (0.1, 0.2, 0.3):  # hypothesis: the paper's three curves share the epistemic term of l = 0.1
    g = stiffness(curves[length, False][0], curves[0.1, False][1], curves[length, False][2], c2=1.5e-4)[1]
    x, y = (np.array(v) for v in paper["fig7_right"][f"{length:.1f}"])
    row.append(round(100 * float(np.sqrt(np.mean((g - np.interp(T2, x, y)) ** 2)) / y.max()), 1))
say("c2=0.00015 and the epistemic term of l=0.1 for all three: Fig.7-right RMSE %", row)
paper_drop = {}
for panel in ("fig7_left", "fig7_right"):
    paper_drop[panel] = []
    for c in paper[panel].values():
        x, y = np.array(c)
        paper_drop[panel].append(round(drop_time(T2, np.interp(T2, x, y), 0.1 * y.max()), 3))
say("paper's curves, 10 % time", paper_drop)

# 2. Epistemic + aleatoric = total? (library default epi_reg = lambda1 = 0.1, eq. (4) has none)
mu, tot, ep, al = m01.predict(T1)
say("default split: median and max (ep + al) / total", [round(float(f((ep + al) / tot)), 2) for f in (np.median, np.max)])
j = np.s_[:, 250 * 7 : 251 * 7]
say("default epistemic std at t=0.5 [mm]", round(1e3 * float(np.sqrt(ep[j][:, :3]).mean()), 1))

# 3. Via-point of experiment 1: which frame was used for the mapping?
base = predict(m01, NEW, T1)[0]
at = int(np.argmin(abs(T1 - 0.81)))
for name, frame in (
    ("as coded (demo 1, frame 0)", FR[1][0]),
    ("demo 1, frame 1", FR[1][1]),
    ("prediction frame of box 2", NEW[1]),
):
    m = copy.deepcopy(m01)
    m.predict(T1)
    local = to_local(VIA, frame)
    if name.startswith("as coded"):
        lib_local = (
            DataObject(VIA[None].copy(), CFG.frames_data_structure, DataObjectType.ARRAY_2D)
            .map_to_different_data_object(obj([frame]))
            .get_array(CFG.frames_data_structure)[0]
        )
        say("own mapping against the library [mm]", float(1e3 * np.abs(local - lib_local)[:3].max()))
    m.add_via_points_locally_to_kmp(
        kmp_idx=1, time_stamps_for_insertions=[0.8, 0.81, 0.82], via_local=[obj([local])] * 3, variance=1e-8
    )
    g, _, loc, _ = predict(m, NEW, T1)
    ch = 1e3 * np.linalg.norm(g[:, :3] - base[:, :3], axis=1)
    say(
        f"exp. 1 mapping {name}",
        {
            "distance to commanded global point [mm]": round(1e3 * float(np.linalg.norm(g[at, :3] - VIA[:3])), 2),
            "local mean to local target [mm]": round(1e3 * float(np.linalg.norm(loc[1][at, :3] - local[:3])), 3),
            "max change |dt|>.3 / >.2 [mm]": [round(float(ch[abs(T1 - 0.81) > w].max()), 2) for w in (0.3, 0.2)],
            "angle to commanded [deg]": round(
                float(np.degrees(2 * np.arccos(min(1, abs(g[at, 3:] @ VIA[3:] / np.linalg.norm(VIA[3:])))))), 2
            ),
        },
    )

# 4. Placeholder frame: library against Algorithm 2 (inputs s_n, covariance gamma_D I)
cam = np.array([0.3989, 0.0085, 0.0849, 0.026, -0.6901, -0.7224, 0.035])
m = copy.deepcopy(m01)
m.add_placeholder_kmp(x_test=T1)
new = m.tp_kmp[2]
sig = new.sigma[0]
say(
    "placeholder: inputs min/max, smallest and largest singular value of Sigma, asymmetry",
    [
        float(new.x_in.min()),
        float(new.x_in.max()),
        round(float(np.linalg.svd(sig)[1][-1]), 3),
        round(float(np.linalg.svd(sig)[1][0]), 0),
        round(float(np.abs(sig - sig.T).max()), 2),
    ],
)
times = [0.5, 0.495, 0.505]
m.add_via_point_to_placeholder_frame(times=times, viapoint_position=cam.tolist(), new_frame_obj=obj([cam]), frame_index=2)
rows = np.vstack([NEW, cam])
g_lib, _, l_lib, v_lib = predict(m, rows, T1)
s3 = np.r_[T1, times]
target = np.array([0, 0, 0, 1.0, 0, 0, 0])
mu3 = np.vstack([np.zeros((500, 7)), np.tile(target, (3, 1))])
sg3 = np.concatenate([np.tile(1e4 * np.eye(7), (500, 1, 1)), np.tile(1e-8 * np.eye(7), (3, 1, 1))])
o3 = kmp(s3, mu3, sg3, T1, 0.1)
unit = o3[0].copy()
unit[:, 3:] /= np.linalg.norm(unit[:, 3:], axis=1, keepdims=True)
others = v_lib.reshape(3, 500, 7)
g_alg = fuse([l_lib[0], l_lib[1], unit], [blocks(others[0]), blocks(others[1]), diag_only(o3[1])], rows)[0]
say(
    "exp. 2: library against Algorithm 2, max fused difference [mm]",
    round(1e3 * float(np.linalg.norm(g_lib[:, :3] - g_alg[:, :3], axis=1).max()), 3),
)
wd = 1e3 * np.linalg.norm(g_lib[:, :3] - base[:, :3], axis=1)
say("exp. 2: smallest window outside which the change is <5 mm", round(float(abs(T1 - 0.5)[wd >= 5].max()), 3))

# 5. Library keeps only the diagonal of the local covariances: effect against eq. (1) with full blocks
own = [kmp(k.x_in[:, 0], k.mu, k.sigma, T1, 0.1) for k in m01.tp_kmp]
for name, fr in (("demo frames 0", FR[0]), ("exp. 0 frames", NEW)):
    means = []
    for o in own:
        q = o[0].copy()
        q[:, 3:] /= np.linalg.norm(q[:, 3:], axis=1, keepdims=True)
        means.append(q)
    d = fuse(means, [diag_only(o[1]) for o in own], fr)[0] - fuse(means, [o[1] for o in own], fr)[0]
    say(
        f"diagonal against full covariance, {name}: max / mean position difference [mm]",
        [round(1e3 * float(f(np.linalg.norm(d[:, :3], axis=1))), 2) for f in (np.max, np.mean)],
    )

# 6. Quaternions: norm before normalisation, sign agreement of the frames
for name, fr in [(f"demo frames {i}", f) for i, f in enumerate(FR)] + [("exp. 0 frames", NEW)]:
    loc = predict(m01, fr, T1)[2]
    q = [(frame_matrix(f)[0][3:, 3:] @ v[:, 3:].T).T for f, v in zip(fr, loc)]
    dot = np.sum(q[0] * q[1], axis=1)
    say(
        f"quaternions of the two frames, {name}: min and max dot product",
        [round(float(dot.min()), 3), round(float(dot.max()), 3)],
    )
raw = np.array([np.linalg.norm(k.mean()[:, 3:], axis=1) for k in m01.tp_kmp])
say("quaternion norm of the raw KMP means, min and max", [round(float(raw.min()), 4), round(float(raw.max()), 4)])

# 7. Leave one demonstration out (free the earlier models first: each holds about 1.5 GB)
handlers = m01.data_handler
del m01, m, own, means, new, o3
rows, full = [], []
for left in range(len(handlers)):
    np.random.seed(0)
    keep = [h for i, h in enumerate(handlers) if i != left]
    m = TPKMP(TPKMPConfigParams(), keep, CFG.training_input_data_structure, CFG.training_output_data_structure)
    m.train()
    demo = handlers[left].get_data().get_array(CFG.robot_data_structure)
    grid = np.linspace(0, 1, 101)
    truth = np.column_stack([np.interp(grid, demo[:, 0], demo[:, c]) for c in range(1, 8)])
    g = predict(m, FR[left], grid)[0]
    e = 1e3 * np.linalg.norm(g[:, :3] - truth[:, :3], axis=1)
    others = [h.get_data().get_array(CFG.robot_data_structure) for h in keep]
    mean = np.mean([np.column_stack([np.interp(grid, o[:, 0], o[:, c]) for c in (1, 2, 3)]) for o in others], axis=0)
    b = 1e3 * np.linalg.norm(mean - truth[:, :3], axis=1)
    cosine = abs(np.sum(g[:, 3:] * truth[:, 3:], axis=1)) / np.linalg.norm(truth[:, 3:], axis=1)
    ang = np.degrees(2 * np.arccos(np.clip(cosine, 0, 1)))
    own = [kmp(k.x_in[:, 0], k.mu, k.sigma, grid, 0.1)[:2] for k in m.tp_kmp]
    f = 1e3 * np.linalg.norm(fuse([o[0] for o in own], [o[1] for o in own], FR[left])[0][:, :3] - truth[:, :3], axis=1)
    rows.append([e[0], e[-1], e.mean(), b[0], b[-1], b.mean(), ang.mean()])
    full.append([f[0], f[-1], f.mean()])
    say(
        f"leave out demo {left}: TP-KMP start/end/average, mean demo start/end/average [mm], angle [deg]",
        np.round(rows[-1], 1).tolist(),
    )
    say(f"leave out demo {left}: eq. (1) with full covariances, start/end/average [mm]", np.round(full[-1], 1).tolist())
    del m, own
for name, v in (("library and mean demo", np.array(rows)), ("full covariances", np.array(full))):
    say(f"leave-one-out mean, {name}", np.round(v.mean(0), 1).tolist())
    say(f"leave-one-out std, {name}", np.round(v.std(0), 1).tolist())

# 8. Seeds of the GMM initialisation
for seed in range(1, 5):
    m, _ = train(seed=seed)
    g = predict(m, NEW, T1)[0]
    d = 1e3 * np.linalg.norm(g[:, :3] - base[:, :3], axis=1)
    del m
    say(
        f"seed {seed} against seed 0, exp. 0 mean: RMS / max [mm]",
        [round(float(np.sqrt(np.mean(d**2))), 2), round(float(d.max()), 2)],
    )
if os.environ.get("OUT_DIR"):
    (Path(os.environ["OUT_DIR"]) / "extra_results.json").write_text(json.dumps(OUT, indent=1, default=str))
