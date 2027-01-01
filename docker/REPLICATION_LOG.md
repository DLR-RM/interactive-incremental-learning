---
venue: RAL
year: 2025
repo: DLR-RM__interactive-incremental-learning
url: https://github.com/DLR-RM/interactive-incremental-learning
commit: beb1b44
paper: "Interactive Incremental Learning of Generalizable Skills With Local Trajectory Modulation"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/requirements.txt, docker/demo/ (run_demo.py, extra_checks.py, independent.py, common.py, paper_fig7_8.json)
base_image: python:3.12-slim-bookworm
gpu_required: "no"
data: bundled (4 demonstrations, 0.36 MB pickle)
demo: "the authors' main.py --experiment 0123 --plot, unmodified, with its numbers checked against the paper's Fig. 7 curves and an independent implementation of eqs. (1)-(5)"
run_command: "docker build -t osrr/dlr-rm__interactive-incremental-learning:demo . && docker run --rm --init --network none osrr/dlr-rm__interactive-incremental-learning:demo"
result: partial
result_detail: "Fig. 7 left reproduced (RMSE 1.8-3.0 % of plateau); Fig. 7 right not (plateau 666 against 453 N/m, RMSE 41-46 %); after the via-point the split stiffness stays at 59 % and 88 % for l=0.2, 0.3, against the text of Fig. 8; the via-point of experiment 1 lands 1.23 m from its target (wrong frame in the script); new-frame experiment works (0.36 mm); Table II and the 15 robot configurations not run"
fixes: "none needed in the code; versions pinned; experiments run in a temporary copy because they write figures beside the sources"
image_size: 575 MB
build_minutes: 1
work_minutes: 55
date: "2026-12-30"
---

## Summary
The code installs and runs without changes, its 33 tests pass, and its settings are those of Table III. The left plot of
Fig. 7 is reproduced from the paper's vector curves. The right plot, which shows the proposed method, is not: the
direction of the claim holds (stiffness drops sooner, and depends less on the kernel length l) but much more weakly than
in the paper. The published curves match if c2 is 1.5e-4 instead of the stated 1.5e-3 and all three curves share the
epistemic term of l=0.1 (our inference). The paper's comparison tables cannot be recomputed from this repository.

## Repository
- Code first published 2026-04-16, 14 months after the paper; later commits touch only typing, formatting, packaging and
  e-mail addresses, so a change of method against the paper cannot be seen in the history.
- Holds: 4 demonstrations with 2 frames each. Not there: Table II's data and baselines, the 15 box configurations, forces,
  and the interactive part of Algorithm 1 (force/distance/button triggers, nearest-frame rule): via-points are hard-coded.
- Commit f0224bd contains SVGs of the authors' own run, used as a second reference.

## Steps
1. Criterion written before the first build (`criterion.txt`, not included), after seeing the authors' PNGs and the paper's
   curves; later notes in `amendments.txt`. No threshold was changed.
2. Paper's Figs. 7-8 read from the PDF as vector paths. Image built with the versions of `requirements.yaml`; tests 33 passed.
3. main.py run with a recorder around two functions; own implementation compared; causes examined (`extra_checks.py`).
   The first extra run stopped without a message before the leave-one-out part (probably the 6 GB limit); rerun after freeing models.

## Result
| Check | Paper / threshold | Obtained | |
|---|---|---|---|
| Settings (Table III, N, M) | 12, .1, 1, 1, .1, matern2, 500, 4; c1, c2, deltas (read in the source) | equal, except the placeholder covariance and the via-point variance of exp. 3 (below) | pass |
| Fig. 7 left, l=.1/.2/.3 | RMSE <=5 % of plateau | 3.0 / 1.8 / 2.0 %; plateau 666 (667) | pass |
| Fig. 7 right | RMSE <=5 % | 40.8 / 43.2 / 45.5 %; plateau 666 (453) | **fail** |
| Time to <10 %, combined | 1.030, 1.057, 1.087 | 1.030, 1.057, 1.085 | |
| Time to <10 %, split | 1.017 for every l | 1.022, 1.042, 1.062 | |
| Split faster / less sensitive to l | claim | yes / spread .055 -> .040 (paper .057 -> 0) | pass |
| Fig. 8: compliant between t=1 and the via-point for every l | <10 % | 0 / 59 / 88 % of plateau | **fail** |
| Authors' SVGs, stiffness | <=2 % | <=0.92 % | pass |
| Authors' SVGs, trajectories | <=5 mm RMSE | exp. 0 global 4-7 mm, local up to 25; exps. 1-2 up to 166 | **fail** (seed) |
| Exp. 1 via-point met | <=5 mm | 1231 mm (30 mm before adding it) | **fail** |
| Exp. 1 locality, uncertainty | <5 mm; <10 % | 0.00 mm; 9.2 % | pass |
| Exp. 2 new frame met, locality | <=5 mm; <5 mm | 0.36 mm (975 before); 0.07 mm | pass |
| Own implementation: means | <=0.1 mm | 1e-5 mm | pass |
| Own implementation: variances, stiffness | <=1 % | total 0.008 %, epistemic 1.9 %, aleatoric 17 %, stiffness 2.5 % | **fail** |
| Unit quaternions | 1e-6 | 3e-16 | pass |

Causes:
- **Fig. 7 right.** The code uses the paper's c2=1.5e-3 (`calculate_variable_stiffness.py:90`) and gives a plateau of 666.
  c2=1.5e-4 gives 453, the paper's value. With that c2 the RMSE is 3.2 / 6.7 / 10.6 %; if the three curves also share the
  epistemic term of l=0.1 it is 3.2 / 2.3 / 1.9 %. This fits the published figure but the authors have not confirmed it.
  If so, the paper's near-zero sensitivity to l comes from how the figure was made. With c2=1.5e-4 and each l's own term, the drop
  still moves from 1.017 to 1.047, and l=0.3 still stays at 58 % before the via-point.
- **Exp. 1.** `adding_via_points.py:113` maps the via-point with row 0 (box 1) of demonstration 1 and adds it to the KMP of
  box 2 (`kmp_idx=1`). The jump is also in the authors' README figure. Mapped with the box-2 frame used for
  the prediction, the point is met within 1.5 mm and 1.5 degrees.
- **Exp. 3 via-point.** `calculate_variable_stiffness.py:180-186` gives both frames the same *local* coordinates, so their
  global targets are 1.0 m apart, and uses variance 1e-6, not 1e-8. Algorithm 1 adds it to the nearest frame only. The
  paper's Fig. 8 has several via-points, the code one, so those curves were not compared.
- **Aleatoric term.** `kmp.py:265-276` solves with K Sigma^-1 K, which loses precision: at t>1, epistemic + aleatoric misses the
  total by 5.5e-3, in our form by 3e-5. For t<=1 the position variances agree to 0.5 %.
- **Trajectories.** `gmm.py` sets no random state: five seeds change the exp. 0 mean by 18-38 mm RMS (max 173 mm).

Other findings:
- By default the epistemic term is regularised with lambda1=0.1 (`kmp.py:92`), so eq. (4) does not hold (median (ep+al)/total = 112).
  Experiment 3 overrides it with 1e-8; other users of `predict()` get the default.
- `add_placeholder_kmp` (`tp_kmp.py:336-346`) fills the whole covariance with 1e4 plus unseeded noise (nearly singular, not
  symmetric) and sets all inputs to 0; Algorithm 2 says gamma_D I and the inputs s_n. Effect in exp. 2: 0.10 mm.
- `fuse_predictions` (`tp_kmp.py:275`) keeps only the diagonal of each local covariance; eq. (1) has the full matrix. Difference
  in the fused mean: up to 125 mm on demonstration frames. The diagonal form did better in our test below.
- Quaternions are regressed as 4-vectors, sign-aligned within a demonstration, then normalised (raw norm .975-1.000), and fused
  linearly. Fine on the demonstrated frames (dot product of the two frames' predictions >=.93). In exps. 0-2 the frames have
  other orientations than the demonstrated ones (tool pointing down) and the two predictions are nearly orthogonal
  (-.16 to 0): the fused orientation there has no useful meaning.

**Leave one demonstration out (ours, not in the paper; bundled data, n=4, mean and std in mm):**
| | Start | End | Average |
|---|---|---|---|
| TP-KMP of the library | 37.0 (10.4) | 19.1 (11.8) | 53.4 (13.0) |
| Same with full covariances (own code) | 59.5 (24.3) | 84.6 (34.2) | 77.2 (25.1) |
| Mean of the other demonstrations | 223.7 (105.1) | 161.3 (93.0) | 180.1 (60.6) |

The task and data differ from Table II, so these are not to be compared with it number by number. Orientation error 4.3 degrees.

Demo output:
```
[demo] FAIL C2 Fig.7 right: l=0.1: RMSE 40.8 %, max 665 (paper 453); l=0.2: RMSE 43.2 %, max 666 (paper 453); l=0.3: RMSE 45.5 %, max 666 (paper 453)
[demo] PASS C3 split is faster: time below 10 %: combined [1.03, 1.057, 1.085], split [1.022, 1.042, 1.062]
[demo] FAIL E1 via-point met: max distance to the commanded point 1231.1 mm (before 29.9 mm)
[demo] PASS F1 new frame's via-point met: distance 0.36 mm (before 974.7 mm)
[demo] criteria failed: ['C2', 'C5', 'E1', 'G']; documented failures: ['C2', 'C5', 'E1', 'G']
[demo] RESULT: PASS as a PARTIAL replication (only the documented criteria fail)
```

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/DLR-RM__interactive-incremental-learning.git
cd DLR-RM__interactive-incremental-learning
docker build -t osrr/dlr-rm__interactive-incremental-learning:demo .
docker run --rm --init --network none osrr/dlr-rm__interactive-incremental-learning:demo
docker run --rm --init --network none osrr/dlr-rm__interactive-incremental-learning:demo python -m pytest -q tests
docker run --rm --init --network none osrr/dlr-rm__interactive-incremental-learning:demo python docker/demo/extra_checks.py
```

## Limitations / notes
- **Table II not run.** It uses data and code of Yao et al. [14]. A repository of that work is public (github.com/x35yao/TP-ProMP, 60 MB) but has
  no licence, so its data was not downloaded. The paper says only "100 runs with different start and end points"; the
  example script there picks one of several stored train/test splits at random, and we did not check how many there are.
- **Tables VI-VII (93 % against 60 %) and Fig. 5 (forces) not run:** they need the DLR SARA robot. The Code Ocean capsule was not tried.
- Our rule asked check G to hold for "partial" and defined "failed" as both stiffness claims contradicted; neither applied. "Partial" was
  chosen after the results, because the misses in G trace to rounding in the library at t>1. The demo's PASS means only
  "no failure beyond the four documented ones (C2, C5, E1, G)"; the SVG comparison is not part of the demo.
- Demo time 6 min 0 s, over the 5 min we aimed at, with 2 cores on a shared computer; nearly all of it is the authors' four experiments, which were not cut. `extra_checks.py` takes 12 min and up to 6 GB.

## Reviewer note (2026-12-30)
- Recomputed with own code from the saved curves: RMSE of Fig. 7 left 3.0 / 1.8 / 2.0 % and right 40.9 / 43.3 / 45.5 %; the via-point of experiment 1 is missed by 1230 mm (30 mm before it is added); the split stiffness stays at 0 / 59 / 88 % of its maximum between t = 1 and the via-point.
- The plateau follows directly from eq. (5): 666.7/(1+exp(-c1 c2)) is 666.3 for c2 = 1.5e-3 (Table III and the code) and 452.8 for 1.5e-4. All six right-hand curves of the paper's Figs. 7-8 have a plateau of 453. So **the published plots were not made with the c2 of Table III**; that c2 was 1.5e-4 is the simplest explanation, not a confirmed one. The shared epistemic term remains our inference.
- Wrong frame of experiment 1 confirmed in the source and the data: row 0 of a demonstration is box 1 (y near +0.5 m), row 1 is box 2 (y near -0.6 m), and the via-point goes to the model of box 2.
- Label `partial` confirmed. The written rule covered neither case, since check G failed on rounding in the library while means and total variances agree with our implementation.

## Test of this branch (2027-01-01)
On a second computer (CPU only, 2 cores, 16 GB), at beb1b44, which is still the current `main`. In this branch all files are
under `docker/`; the scripts are those of the log with other formatting (`ruff format`, settings of the repository), plus
`docker/demo/frame_checks.py` and `docker/suggested_fixes.patch` (not applied in the image).

- Tests: 33 passed. Demo: every criterion has the same outcome as above (C2, C5, E1 and G fail) and the same numbers, except small
  rounding differences in G (epistemic 1.4 instead of 1.9 %), about 5 min.
  `extra_checks.py`: same numbers, 10 min. `frame_checks.py`: 7 min.
- Tests, demo and `frame_checks.py` were run once more from a fresh clone of this branch, with the same results; `extra_checks.py` was not repeated there.
- The numbers were computed again from the saved arrays with a separate script: Fig. 7 left 3.0 / 1.8 / 2.0 %, right 40.8 / 43.2 /
  45.5 %; plateau 666 against 453; Fig. 8 minimum before the via-point 0 / 59 / 88 %; experiment 1 misses the point by 1231 / 1230 / 1227 mm
  at t = 0.80 / 0.81 / 0.82 (29 to 30 mm before); experiment 2 meets its point within 0.36 mm.
- The authors' figure in `experiments/images` also has the plateau of 666 in both plots, so the released code agrees with the
  repository's own Fig. 7, and only the right plot of the paper differs.

Corrections to the text above:
- "Within 1.5 mm" for the corrected via-point of experiment 1 is the value at t = 0.81. At 0.80 and 0.82 it is 2.7 and 4.2 mm.
  Between the three via-points the corrected path still moves up to 65 mm away (36 mm if the z axes are turned down too, see below).
- The paper's experiment 1 adds its via-points in the frame of box 1. The script's example is near box 2, so it is not the paper's case.
- The position of the via-point of experiment 3 does not change the stiffness (curves identical with the same global point in both
  frames), so the 1.0 m between the two targets has no effect on Fig. 8. What matters is that it is added to both frames: with the
  nearest frame only, as in Algorithm 1, the minimum is 0 / 2 / 60 % instead of 0 / 59 / 89 % (variance 1e-8).

New finding:
- In all eight frames of the demonstrations the z axis points down (z component -0.992 to -1.000), and so it does in the camera frame
  of experiment 2. In `frames_data` of experiments 0 to 2 it points up. The movement between the boxes, which goes up to
  0.35-0.39 m in the demonstrations, therefore goes down to -0.08 m in the prediction (boxes at 0.16 and 0.07 m), also in the
  authors' figure. With both z axes turned down the path goes up to 0.32 m, and the quaternions predicted by the two frames agree
  (|dot product| at least 0.99 instead of 0.00).
- `main.py` with both changes of `suggested_fixes.patch`: experiment 0 highest point 0.316 m, experiment 1 within 1.3 to 2.9 mm
  (65 to 69 mm before adding the via-points), experiment 2 within 0.47 mm.
