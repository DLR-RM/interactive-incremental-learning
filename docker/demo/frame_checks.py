"""Three checks of the frames used by the experiments (ours, about 9 minutes): z axis, experiment 1 and experiment 3."""

# ruff: noqa: E402  (the package is imported from the temporary copy)
import copy

import numpy as np
from common import make_copy
from independent import frame_matrix, rot_from_quat_wxyz

make_copy()
from interactive_incremental_learning import ConfigParams, TPKMPConfigParams, initialize_tpkmp
from interactive_incremental_learning.common.data_object import DataObject, DataObjectType
from interactive_incremental_learning.experiments.adding_via_points import ExperimentConfig
from interactive_incremental_learning.experiments.calculate_variable_stiffness import _compute_stiffness

CFG = ConfigParams()
KEYS = CFG.frames_data_structure
T1 = np.linspace(0, 1, 500)
T2 = np.linspace(0, 1.25, 500)
VIA1 = np.array([-0.13, -0.678, 0.064, 0.0103, -0.3385, -0.9408, -0.0136])  # experiment 1
VIA3 = np.array([0.5, 0.2, 0.25, 1, 0, 0, 0])  # experiment 3


def obj(rows):
    """Rows (x y z qw qx qy qz) to a DataObject."""
    return DataObject(np.array(rows, float).reshape(-1, 7), KEYS, DataObjectType.ARRAY_2D)


def train(length=0.1):
    """Authors' model, seed 0."""
    np.random.seed(0)
    model, _, frames = initialize_tpkmp(CFG, TPKMPConfigParams(length_scale_of_the_kernel=length))
    return model, [f.get_array(KEYS) for f in frames]


def to_local(point, frame):
    """Global pose to the coordinates of a frame."""
    a, b = frame_matrix(frame)
    return a.T @ (point - b)


def predict(model, frames):
    """Fused mean, and the smallest |dot product| of the two frames' quaternions."""
    mu, tot, ep, al = model.predict(T1)
    fused = model.fuse_predictions(
        pred_frames_obj=obj(frames), sigma_pred=tot, sigma_pred_aleatoric=al, sigma_pred_epistemic=ep, mu_pred=mu
    )[0].get_array(KEYS)
    q = [(frame_matrix(f)[0][3:, 3:] @ m.get_array(KEYS)[:, 3:].T).T for f, m in zip(frames, mu)]
    return fused, np.abs(np.sum(q[0] * q[1], axis=1)).min()


def z_axis(frames):
    """Global z component of the frames' z axes."""
    return [round(float(rot_from_quat_wxyz(f[3:])[2, 2]), 3) for f in frames]


trained, demo_frames = train()
coded = ExperimentConfig.frames_data
turned = np.array([[*coded[0, :3], 0, 1, 0, 0], [*coded[1, :3], 0, 0.707, -0.707, 0]])  # coded * (0, 1, 0, 0)
print("[frames] z axis of the demonstrations' frames:", [z_axis(f) for f in demo_frames], "; of frames_data:", z_axis(coded))
for name, frames in (("frames_data as coded", coded), ("z axis turned down", turned)):
    base, dot = predict(trained, frames)
    z = base[:, 2]
    print(f"[frames] {name}: z min {z.min():.3f}, max {z.max():.3f} m; quaternions of the two frames, min |dot| {dot:.2f}")
    for how, frame in (("box 1 of demonstration 1 (as coded)", demo_frames[1][0]), ("box 2 used here", frames[1])):
        model = copy.deepcopy(trained)
        model.predict(T1)
        model.add_via_points_locally_to_kmp(
            kmp_idx=1, time_stamps_for_insertions=[0.8, 0.81, 0.82], via_local=[obj(to_local(VIA1, frame))] * 3, variance=1e-8
        )
        path = predict(model, frames)[0]
        del model
        dist = 1e3 * np.linalg.norm(path[:, :3] - VIA1[:3], axis=1)
        at = [int(abs(T1 - t).argmin()) for t in (0.8, 0.81, 0.82)]
        print(
            between = dist[at[0] : at[2] + 1].max()
            print(f"[exp1] mapped with {how}: distance {np.round(dist[at], 1)} mm; between them up to {between:.1f} mm")
        )
del trained

for length in (0.1, 0.2, 0.3):
    for how in ("both frames", "nearest frame (Algorithm 1)"):
        model, demo_frames = train(length)
        model.predict(T2)
        frames = demo_frames[0]
        nearest = int(np.linalg.norm(frames[:, :3] - VIA3[:3], axis=1).argmin())
        for k in (0, 1) if how == "both frames" else (nearest,):
            # the local position does not change the stiffness, only the frame and the variance do
            model.add_via_points_locally_to_kmp(
                kmp_idx=k, time_stamps_for_insertions=[1.1], via_local=[obj(to_local(VIA3, frames[k]))], variance=1e-8
            )
        split = _compute_stiffness(model, T2, obj(frames), CFG)[2]
        del model
        gap = (T2 > 1) & (T2 < 1.1)
        print(
            low = 100 * split[gap].min() / split.max()
            print(f"[exp3] l={length}, via-point in {how}: split stiffness between t=1 and 1.1 falls to {low:.1f} %")
        )
