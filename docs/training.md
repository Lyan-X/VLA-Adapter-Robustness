# Training

The audited training start is Prismatic MiniVLM, with a newly initialized action head, proprio projector and action queries. The official Spatial-Pro checkpoint serves as a separate baseline. The first LoRA run reached 1,000 updates and continued to 3,000. Goal 03 branches each continued for 7,000 updates from the same 3k checkpoint.

The training recipe uses BF16, LoRA rank 64, alpha 128, dropout 0, all-linear targets, batch size 4, four gradient accumulation steps, AdamW and learning rate 2e-4. The saved trainable set includes the action head, proprio projector and action queries. Check the fingerprint and parameter count in the training log. The S0 and S1 continuation seeds are 20261217 and 123 respectively. The launcher selects the historical Goal 02 implementation for S0 (20261217) and the Goal 03 implementation for S1 (123). G is available only for S1. The [recipe](../configs/training/continuation.json) records the fixed settings.

The [training entry](../src/vla_robustness/integration/finetune_goal03.py) uses the upstream RLDS transform and action regression. The [augmentation module](../src/vla_robustness/integration/goal03_augmentation.py) installs the selected branch. The [checkpoint utilities](../src/vla_robustness/integration/checkpoint_delta.py) support archived delta representations. A delta checkpoint requires its registered base and the corresponding reconstruction utilities.

Training commands require a verified local 3k checkpoint with resume_state.pt, the model configuration directory, the pinned base snapshot and the Spatial RLDS directory. The configuration directory must contain the audited Prismatic configuration, processor and tokenizer files. See [reproducibility](reproducibility.md) for setup. The command below prints the command by default. Add --execute after checking the resources and paths.

~~~sh
python scripts/train/run.py --run "$RUN" --upstream "$UPSTREAM" \
  --base-model "$BASE" --model-config "$MODEL_CONFIG" --rlds-root "$RLDS" \
  --checkpoint "$START_3K" --branch C1 --seed 123 --gpu 0
~~~

Each run requires a new directory. The launcher checks an idle RTX 4090, sets CUDA_VISIBLE_DEVICES, records the command and logs, and requests 5k, 8k and 10k checkpoints. The process uses a fresh cache and temporary directory under the run. Training can take hours and produces large checkpoints. Validate storage and lab rules before adding --execute.

For S0 pass --seed 20261217 and for S1 pass --seed 123. Supply --resume-state if the optimizer state is stored outside the checkpoint directory. The portable entry starts a continuation from the supplied 3k checkpoint. It does not reconstruct the historical C2 resume stream. Exact historical replay needs the private audit logs and a verified restore procedure. The original C2 5k optimizer restoration was verified while later random streams diverged. The launcher has been syntax checked and dry run on CPU, with no fresh training execution in this release.
