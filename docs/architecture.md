# Architecture

The pinned [upstream action head](https://github.com/OpenHelix-Team/VLA-Adapter/blob/23fa0c9c159e2aa04341cdd3e924f44061311060/prismatic/models/action_heads.py) defines L1RegressionActionHead, MLPResNet and MLPResNetBlock_Pro. The [Prismatic model](https://github.com/OpenHelix-Team/VLA-Adapter/blob/23fa0c9c159e2aa04341cdd3e924f44061311060/prismatic/extern/hf/modeling_prismatic.py) combines vision patches, language and action queries.

For the audited Spatial-Pro configuration, two 256×256 RGB observations are preprocessed to 224×224. The DINO and SigLIP vision features are projected to the Qwen hidden width of 896. The two views yield 512 visual patches. The model has 24 language layers, 25 returned hidden states including the embedding output, and 64 action queries for 8 steps × 7 dimensions. Shapes depend on batch and prompt length.

The action head splits the first 512 sequence positions (BOS plus 511 visual positions in this implementation) from the 64 action-query positions. It reads projected proprioception separately. In each Pro residual block, the current action representation supplies queries. Separate projections provide self, task and adapter keys and values. The adapter concatenates action hidden states and projected proprioception. The task-key scores are scaled by tanh of a learned gate; self and adapter scores are unscaled. A joint softmax over the concatenated scores weights the values. The output projection and residual feedforward block update the representation. The final linear layer produces seven continuous values per chunk position.

The head starts from a zero action representation at inference. The training path adds random perturbations in predict_action. The proprio projector maps the 8-dimensional state to the language width. The [projectors](https://github.com/OpenHelix-Team/VLA-Adapter/blob/23fa0c9c159e2aa04341cdd3e924f44061311060/prismatic/models/projectors.py) implement that projection.

The model's unnormalization uses the selected dataset statistics and a per-dimension mask. The evaluation loop performs the official gripper processing and passes actions to the LIBERO controller. The audited controller is OSC_POSE with relative end-effector commands at 20 Hz. See [evaluation](evaluation.md).

![Architecture](../results/figures/figure01_architecture.svg)
