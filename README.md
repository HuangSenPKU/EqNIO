# EqNIO on PedROAM

This repository runs two pretrained O(2) inertial odometry models on PedROAM smartphone recordings. RoNIN integrates predicted horizontal velocities. TLIO uses predicted displacements and covariances to update a stochastic-cloning EKF. Both pipelines export local trajectories before using reference positions for initial alignment and evaluation.

[中文使用指南](docs/BASELINE_USAGE_ZH.md) · [Scripts and tests](scripts/README.md) · [Reference continuity](docs/REFERENCE_JUMP_FIX_ZH.md)

## Setup

Run commands from the EqNIO repository root. The original [Conda environment](environment.yml) pins specific platform and CUDA builds. If the `eqnio` environment already exists, start with activation.

```bash
conda env create -f environment.yml
conda activate eqnio
python -m pip install -r scripts/requirements-inference.txt
```

EqNIO runs independently of PDR. The runner locates `checkpoints/` relative to this repository, even when invoked from another directory. After cloning, download and extract the two O(2) archives below into `checkpoints/`, or copy that directory from an existing installation. To use weights elsewhere, pass their common parent via `--checkpoint-root` or set `CHECKPOINT_ROOT` for the shell example.

| Model | Files relative to the checkpoint root |
|---|---|
| [RoNIN O(2)](https://drive.google.com/file/d/1tM92YZCj_j8jcDSjnwsII0ckivUNVhp4/view?usp=drive_link) | `Ronin_o2/checkpoint_38.pt` and `Ronin_o2/config.json` |
| [TLIO O(2)](https://drive.google.com/file/d/1N2kmaHSeNX0UXca8V1Iu5oRQsCvg6oOt/view?usp=drive_link) | `TLIO_o2/checkpoint_best.pt` and `TLIO_o2/parameters.json` |

Git ignores both `checkpoints/` and `outputs/`. Local experiment summaries may be stored in `outputs/archive/`. They are optional for inference. Back up that subdirectory before clearing outputs.

## Quick check

Set `DATA_ROOT` to the directory containing `recordings/`. The first command checks paths without running inference. The second runs both models on the first 180 seconds of `0423-PM-2026/P02` with all outputs under the repository's `outputs/`. Set `CPU=1` for a CPU-only example.

```bash
export DATA_ROOT=/path/to/PedROAM
python -B scripts/run_baselines.py --data-root "$DATA_ROOT" --dry-run
bash scripts/run_baseline_example.sh both ./outputs/example-results
```

The [batch runner](scripts/run_baselines.py) defaults to `<data-root>/results/<session>/<person>/<test-name>/` for official results. Its work directory holds the batch-wide `summary.csv` and `per_sequence.csv`. Use the initial-alignment metrics for comparisons. Files directly under each model's `inference/` describe a full-trajectory fit for diagnostics.

## Upstream implementation

[Original EqNIO project](https://github.com/RoyinaJayanth/EqNIO) · [TLIO](https://cathias.github.io/TLIO/) · [RoNIN](https://ronin.cs.sfu.ca/)

The upstream training and evaluation entry points remain available in [main_net.py](TLIO-master/src/main_net.py), [main_filter.py](TLIO-master/src/main_filter.py) and [ronin_resnet.py](RONIN/source/ronin_resnet.py). Pass `--help` to inspect their dataset and model options. The upstream project also publishes [TLIO SO(2)](https://drive.google.com/file/d/1kae7J8VEj2DxmSa--1COpwPzcXhsp5zk/view?usp=drive_link) and [RoNIN SO(2)](https://drive.google.com/file/d/1A2k2Bv-zRgWIt25xsF5HHtuR3OGfxXyr/view?usp=drive_link) checkpoints.

## EqNIO: Subequivariant Neural Inertial Odometry (ICLR 2025)

![TLIO and EqNIO trajectories and covariance ellipsoids under five IMU frame rotations](images/Picture1.png)

[ICLR 2025](https://openreview.net/forum?id=C8jXEugWkq), [arXiv](https://arxiv.org/abs/2408.06321), [ICLR 2025 Project Page](https://iclr.cc/virtual/2025/poster/30531)

Please cite the following paper when using this work.

Royina Karegoudra Jayanth*, Yinshuang Xu*, Ziyun Wang, Evangelos Chatzipantazis, Kostas Daniilidis †, [Daniel Gehrig](https://danielgehrig18.github.io/) †, "EqNIO: Subequivariant Neural Inertial Odometry", The Thirteenth International Conference on Learning Representations (ICLR), 2025. * denotes equal contribution. † denotes equal advising.

```bibtex
@InProceedings{Jayanth25iclr,
   title      = {Eq{NIO}: Subequivariant Neural Inertial Odometry},
   author     = {Royina Karegoudra Jayanth* and Yinshuang Xu* and Ziyun Wang and Evangelos Chatzipantazis and Kostas Daniilidis and Daniel Gehrig},
   booktitle  = {The Thirteenth International Conference on Learning Representations},
   year       = {2025},
   url        = {https://openreview.net/forum?id=C8jXEugWkq}
}
```
