# Interactive incremental learning of generalizable skills with local trajectory modulation (LOCI)

[![Paper: IEEE RA-L](https://img.shields.io/badge/IEEE%20RA--L-2025-00629B.svg)](https://doi.org/10.1109/LRA.2025.3542209)
[![arXiv](https://img.shields.io/badge/arXiv-2409.05655-b31b1b.svg)](https://arxiv.org/abs/2409.05655)
[![Code Ocean](https://img.shields.io/badge/Code%20Ocean-runnable%20capsule-1e88e5.svg)](https://codeocean.com/capsule/8507850/tree)
[![CI](https://github.com/DLR-RM/interactive-incremental-learning/actions/workflows/ci.yml/badge.svg)](https://github.com/DLR-RM/interactive-incremental-learning/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Authors: [Markus Knauer](https://markusknauer.github.io/), Alin Albu-Schäffer, Freek Stulp, and João Silvério

Responsible: Markus Knauer (m.knauer@tum.de)
Senior ML Engineer @ [Athenyx Robotics](https://athenyxrobotics.com/) &
Doctoral candidate & Teaching Assistant @ Technical University of Munich (TUM), Germany.
This work was done at the German Aerospace Center (DLR), Institute of Robotics and Mechatronics.

This repository contains the code to reproduce the experiments from our RA-L paper.
An earlier version was a spotlight presentation at the CoRL 2024 CoRoboLearn workshop.

**[Project page](https://markusknauer.github.io/projects/loci/)** | [IEEE paper](https://doi.org/10.1109/LRA.2025.3542209) | [arXiv paper](https://arxiv.org/abs/2409.05655) | [DLR elib](https://elib.dlr.de/212796/) | [Runnable capsule on Code Ocean](https://codeocean.com/capsule/8507850/tree) | [YouTube](https://youtu.be/nqigz0l1syA)

More projects on interactive robot learning: [markusknauer.github.io](https://markusknauer.github.io/)


## Video (Link to YouTube)

<div align="center">
  <a href="https://www.youtube.com/watch?v=nqigz0l1syA" target="_blank"><img src="images/Thumbnail.jpg" hspace="3%" vspace="60px"></a>
</div>


## Overview

### Abstract
The problem of generalization in learning from demonstration (LfD) has received considerable attention over the years, particularly within the context of movement primitives, where a number of approaches have emerged. Recently, two important approaches have gained recognition. While one leverages via-points to adapt skills locally by modulating demonstrated trajectories, another relies on so-called task-parameterized models that encode movements with respect to different coordinate systems, using a product of probabilities for generalization. While the former are well-suited to precise, local modulations, the latter aim at generalizing over large regions of the workspace and often involve multiple objects. Addressing the quality of generalization by leveraging both approaches simultaneously has received little attention. In this work, we propose an interactive imitation learning framework that simultaneously leverages local and global modulations of trajectory distributions. Building on the kernelized movement primitives (KMP) framework, we introduce novel mechanisms for skill modulation from direct human corrective feedback. Our approach particularly exploits the concept of via-points to incrementally and interactively 1) improve the model accuracy locally, 2) add new objects to the task during execution and 3) extend the skill into regions where demonstrations were not provided. We evaluate our method on a bearing ring-loading task using a torque-controlled, 7-DoF, DLR SARA robot.

**Keywords:** *Incremental Learning*, *Imitation Learning*, *Continual Learning*, *Robotics*

### Contributions
<div align="center">
  <a href="https://arxiv.org/abs/2409.05655" target="_blank"><img src="images/approach_overview.jpg" hspace="3%" vspace="60px"></a>
</div>


## Setup

Either install with pip (Python 3.10–3.13):

```bash
git clone https://github.com/DLR-RM/interactive-incremental-learning.git
cd interactive-incremental-learning
pip install -e .
```

or create and activate the conda environment:

```bash
conda env create -f requirements.yaml
conda activate tpkmp
```

If you don't have conda installed, follow the [installation guide](https://docs.conda.io/projects/conda/en/latest/user-guide/install/linux.html).
To run the experiments without installing anything, use the [runnable capsule on Code Ocean](https://codeocean.com/capsule/8507850/tree).


## Running the Experiments

Run all four experiments:

```bash
python interactive_incremental_learning/main.py --experiment 0123 --plot
```

Or run individual experiments:

```bash
# Experiment 0: Generalization to new frame configurations
python interactive_incremental_learning/main.py --experiment 0 --plot

# Experiment 1: Adding via-points to refine the trajectory
python interactive_incremental_learning/main.py --experiment 1 --plot

# Experiment 2: Adding a new reference frame during execution
python interactive_incremental_learning/main.py --experiment 2 --plot

# Experiment 3: Computing variable stiffness from uncertainty
python interactive_incremental_learning/main.py --experiment 3 --plot
```

See [experiments/README.md](interactive_incremental_learning/experiments/README.md) for expected outputs and detailed descriptions.

## Follow-up work

The task-parameterized KMP implementation in this repository is the basis of later work:
- [IROSA](https://github.com/DLR-RM/IROSA) ([project page](https://markusknauer.github.io/projects/irosa/)) — adapting skills through natural language with a tool-based LLM architecture
- [CLASP](https://markusknauer.github.io/projects/clasp/) — language-driven selection and composition of task-parameterized skills
- [MOMO](https://markusknauer.github.io/projects/momo/) — its kinesthetic via-point modulation builds on this code
- [Riemannian KMP](https://markusknauer.github.io/projects/riemannian-kmp/) (IEEE T-RL 2026) — uses this implementation as the baseline for rotated task frames

## Tests

```bash
make pytest
```

## Development

Install in editable mode with test dependencies:

```bash
pip install -e ".[tests]"
```

Run all checks:

```bash
make commit-checks   # format + type check + lint
make pytest          # run tests with coverage
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for more details.

## Citation

If you use our ideas in a research project or publication, please cite as follows:

```
@ARTICLE{knauer2025,
  author={Knauer, Markus and Albu-Sch{\"a}ffer, Alin and Stulp, Freek and Silv{\'e}rio, Jo{\~a}o},
  journal={IEEE Robotics and Automation Letters (RA-L)},
  title={Interactive incremental learning of generalizable skills with local trajectory modulation},
  year={2025},
  volume={10},
  number={4},
  pages={3398-3405},
  keywords={Incremental Learning; Imitation Learning; Continual Learning},
  doi={10.1109/LRA.2025.3542209}
}
```

---

<div align="center">
  <a href="https://www.dlr.de/EN/Home/home_node.html"><img src="images/logo.svg" hspace="3%" vspace="60px"></a>
</div>
