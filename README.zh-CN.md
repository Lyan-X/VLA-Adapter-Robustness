# VLA-Adapter 鲁棒性研究

[项目主页](https://lyan-x.github.io/VLA-Adapter-Robustness/)

本项目在 LIBERO 上独立复现 VLA-Adapter，开展参数高效微调与双相机鲁棒性分析。仓库包含项目代码、脱敏统计和技术文档，与上游作者的项目独立维护。

[English](README.md) · [模型结构](docs/architecture.md) · [复现说明](docs/reproducibility.md) · [局限](docs/limitations.md) · [许可证核查](LICENSE_REVIEW.md)

## 实验结果

官方 Spatial-Pro 在 Spatial 上成功 495/500 局，在 LIBERO-Plus 的固定 Spatial 子集上成功 93/100 局。下表 Plus 结果覆盖已评测的 Spatial 扰动子集。结果不代表完整 LIBERO-Plus。

| S1，10k 续训 | Spatial-Final | Plus-Final |
| --- | ---: | ---: |
| C0 | 375/400（93.75%） | 255/300（85.00%） |
| C1 | 387/400（96.75%） | 261/300（87.00%） |
| G | 393/400（98.25%） | 249/300（83.00%） |
| C2 | 394/400（98.50%） | 221/300（73.67%） |

C0 保留上游增强。C1 跨相机共享光度增强开关和参数。G 共享开关并独立采样颜色参数。C2 独立采样两者。S0 与 S1 从同一 3k 检查点续训。Plus-Final 的 C1−C0 在 S0 为 +7.67 个百分点，在 S1 为 +2.00 个百分点。方向一致，续训次数和统计不确定性限制了稳定性判断。裁剪差异与恢复后的随机数流影响单一变量的归因。本实验尚不足以确认新算法。

数据见[逐局记录](results/summary/episodes.csv)、[配对统计](results/statistics/effects.json)、[成功率](results/statistics/rates.csv)和[评测协议](docs/evaluation.md)。训练起点为带新初始化动作组件的 Prismatic MiniVLM，官方 Spatial-Pro 是独立基线。

## 模型与训练

![模型流程图](results/figures/figure01_architecture.svg)

模型使用双路 RGB、语言和 8 维本体状态，输出 8 × 7 动作块。源码接口见[模型结构](docs/architecture.md)，续训方案见[训练说明](docs/training.md)和[增强实现](docs/augmentation.md)。

![配对效应](results/figures/figure07_effects.svg)

## 复算

模型环境使用 Python 3.10。CPU 统计分析已用 Python 3.9、NumPy 1.26.4 和 Matplotlib 3.8.4 检查。

~~~sh
python -m pip install -r requirements-analysis.txt
python scripts/verify_release.py --strict
python scripts/reproduce_results.py --out results/recomputed
python -m unittest discover -s tests -v
~~~

输出目录必须为新目录。脚本根据发布的记录核查 53 项参考比较。模型运行需要另行获取上游代码、资产和权重，步骤见[复现说明](docs/reproducibility.md)和[版本清单](configs/versions.json)。本次发布尚未验证全新 GPU 环境的端到端训练。

## 范围与授权

固定列表和历史状态暴露限制了泛化结论。两个续训种子共享起点，无法估计独立初始训练的变异。仿真结果不能证明真实机器人表现。见[详细局限](docs/limitations.md)。

发布内容不包含权重、原始数据集、仿真资产、截图或视频。项目生成的矢量图表随仓库提供。另行获取的上游组件遵循各自条款，见[许可证](LICENSE)、[NOTICE](NOTICE)、[授权核查](LICENSE_REVIEW.md)与[资产登记](ASSET_LICENSES.csv)。

## 致谢

感谢 [VLA-Adapter](https://github.com/OpenHelix-Team/VLA-Adapter)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)、[LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) 和 [modified LIBERO RLDS](https://huggingface.co/datasets/openvla/modified_libero_rlds) 的工作。使用相关组件时请引用上游论文，见 [CITATION.cff](CITATION.cff)。
