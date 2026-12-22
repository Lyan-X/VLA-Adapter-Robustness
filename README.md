# VLA-Adapter Robustness

[Project Page](https://lyan-x.github.io/VLA-Adapter-Robustness/)

Independent reproduction, parameter-efficient fine-tuning, and multi-camera robustness analysis of VLA-Adapter on LIBERO. This repository contains project code, sanitized results, and documentation.

[中文说明](README.zh-CN.md) · [Architecture](docs/architecture.md) · [Reproduction](docs/reproducibility.md) · [Limitations](docs/limitations.md) · [License review](LICENSE_REVIEW.md)

## Results

The official Spatial-Pro baseline completed 495/500 Spatial episodes and 93/100 episodes on a fixed Spatial subset of LIBERO-Plus. The Plus results below also cover an evaluated Spatial perturbation subset. They do not represent the full LIBERO-Plus benchmark.

| S1, 10k continuation | Spatial-Final | Plus-Final |
| --- | ---: | ---: |
| C0 | 375/400 (93.75%) | 255/300 (85.00%) |
| C1 | 387/400 (96.75%) | 261/300 (87.00%) |
| G | 393/400 (98.25%) | 249/300 (83.00%) |
| C2 | 394/400 (98.50%) | 221/300 (73.67%) |

C0 uses the upstream augmentation. C1 shares the photometric gate and parameters across cameras. G shares the gate with independent color parameters. C2 draws both independently. S0 and S1 continue from the same 3k checkpoint. On Plus-Final, C1−C0 was +7.67 pp for S0 and +2.00 pp for S1. The direction agrees, while uncertainty and the small number of continuations limit claims of stability. Recorded crop differences and resumed random streams confound attribution to individual augmentation variables. These experiments do not establish a new algorithm.

See [episode records](results/summary/episodes.csv), [paired effects](results/statistics/effects.json), [rates](results/statistics/rates.csv), and [evaluation protocol](docs/evaluation.md). The training start was Prismatic MiniVLM with newly initialized action components, distinct from the official Spatial-Pro baseline.

## Architecture and workflow

![Architecture schematic](results/figures/figure01_architecture.svg)

The audited configuration uses two RGB views, language, and 8-dimensional proprioception to predict an 8 × 7 action chunk. [Architecture](docs/architecture.md) describes the source-level interfaces. [Training](docs/training.md) and [augmentation](docs/augmentation.md) describe the continuation recipes.

![Paired effects](results/figures/figure07_effects.svg)

## Recompute the released analysis

Use Python 3.10 for the model stack. The CPU analysis was checked with Python 3.9, NumPy 1.26.4 and Matplotlib 3.8.4.

~~~sh
python -m pip install -r requirements-analysis.txt
python scripts/verify_release.py --strict
python scripts/reproduce_results.py --out results/recomputed
python -m unittest discover -s tests -v
~~~

The output directory must be new. The analysis checks 53 reference comparisons against released records. Model execution requires separately obtained upstream code, assets and weights. Follow [reproduction](docs/reproducibility.md) and [versions](configs/versions.json). A fresh end-to-end GPU setup was not verified in this release.

## Scope and rights

Fixed lists and some historically exposed states limit generalization. Two continuations from one checkpoint do not measure variability across independent initial training runs. Simulation results do not establish real-robot performance. See [limitations](docs/limitations.md).

Weights, raw datasets, simulation assets, screenshots and videos are excluded. Project-generated vector plots are included. Upstream terms remain applicable to separately obtained components. See [LICENSE](LICENSE), [NOTICE](NOTICE), [license review](LICENSE_REVIEW.md), and [asset register](ASSET_LICENSES.csv).

## Attribution

The work builds on [VLA-Adapter](https://github.com/OpenHelix-Team/VLA-Adapter), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), and [modified LIBERO RLDS](https://huggingface.co/datasets/openvla/modified_libero_rlds). Cite the upstream papers for the components used. See [CITATION.cff](CITATION.cff).
