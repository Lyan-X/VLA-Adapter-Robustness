# Reproduction guide

## CPU statistics

Install Python 3.9 or newer and the versions in requirements-analysis.txt. Run:

~~~sh
python scripts/reproduce_results.py
python scripts/reproduce_results.py --out results/recomputed
python -m unittest discover -s tests -v
~~~

The output directory must be new. The first command verifies the frozen paired comparisons without writing results. The second produces tables and plots. The 9,600 records contain repeated scenario identities across policies. See the [data provenance](../results/summary/source_notes.md).

## Prepare the model environment

The audited model runtime used Linux x86_64, Python 3.10.16, PyTorch 2.2.0+cu121, torchvision 0.17.0+cu121, Transformers 4.40.1, PEFT 0.11.1, Accelerate 0.30.1, MuJoCo 3.3.0, robosuite 1.4.1 and TensorFlow 2.15.0. The [historical lock](../configs/environment) contains a Conda explicit file and hashed Linux distributions. It is a record of the tested environment, including optional dependencies. Review the platform, available disk and package sources before installation.

Use a fresh personal prefix and cache. Extract the pinned upstream checkouts into your own workspace. The following commands are examples for an authorized Linux machine. They have not been run in a fresh environment for this release.

~~~sh
git clone https://github.com/OpenHelix-Team/VLA-Adapter.git "$UPSTREAM"
git -C "$UPSTREAM" checkout 23fa0c9c159e2aa04341cdd3e924f44061311060
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_SRC"
git -C "$LIBERO_SRC" checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
git clone https://github.com/moojink/dlimp_openvla.git "$DLIMP"
git -C "$DLIMP" checkout 040105d256bd28866cc6620621a3d5f7b6b91b46
conda create --prefix "$ENV_PREFIX" --file configs/environment/conda-linux-64.explicit.txt
"$ENV_PREFIX/bin/python" -m pip install --no-deps --require-hashes -r configs/environment/requirements-linux-py310.txt
"$ENV_PREFIX/bin/python" -m pip install --no-deps --no-build-isolation -e "$DLIMP" -e "$LIBERO_SRC" -e "$UPSTREAM"
"$ENV_PREFIX/bin/python" scripts/setup/check_environment.py
~~~

Set the package and temporary cache variables to personal persistent directories before running these commands. The upstream code requires a discoverable LIBERO package and project specific configuration. Some historical runs used a local timm compatibility patch and native attention. Check imports and consult the pinned source before using a different package set. The historical lock includes Linux CUDA wheels and is unsuitable for Windows model execution.

## Obtain assets

Use the revisions in [versions.json](../configs/versions.json). The official [Spatial-Pro model](https://huggingface.co/VLA-Adapter/LIBERO-Spatial-Pro) is the baseline. The separate [Prismatic MiniVLM](https://huggingface.co/Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b) snapshot is the training start. The manifest records Qwen, DINO and SigLIP revisions. Follow the model cards for access and licensing.

The [modified LIBERO RLDS](https://huggingface.co/datasets/openvla/modified_libero_rlds) Spatial no-noops data provides training demonstrations. Obtain the pinned revision and place the TFDS dataset under the root expected by the upstream loader. The Spatial BDDL and initial states come from the pinned LIBERO release. Obtain LIBERO-Plus separately from its [upstream repository](https://github.com/sylvestf/LIBERO-plus) at the recorded commit. Follow its asset setup instructions and verify the asset revision and hashes. No model, raw RLDS shard or simulator asset is bundled here.

## Evaluate

Use the pinned official environment, a local trained checkpoint with checksums.sha256 and a local MiniVLM snapshot. Configure LIBERO paths and EGL for your host. The preparation step checks BDDL and initial-state file hashes against the frozen manifest. The evaluation checks the state array hash at runtime. For Spatial:

~~~sh
python scripts/evaluate/prepare_run.py --run "$RUN" --benchmark spatial \
  --split final --libero-root "$LIBERO_PACKAGE" --checkpoint "$CHECKPOINT"
python scripts/evaluate/run.py --run "$RUN" --upstream "$UPSTREAM" \
  --minivlm "$BASE" --libero-config "$LIBERO_CONFIG" --gpu 0 --egl 0
~~~

The second command prints a command by default. Add --execute to launch after verifying the selected GPU and EGL mapping. Choose a new --launch number when resuming. Completed episodes are reused and infrastructure failures remain in the run. Use a STOP_REQUESTED file to request a stop between episodes.

For Plus, prepare with --benchmark plus and the matching LIBERO package root. Supply --plus-overlay and --plus-source to the runner. The overlay must contain the verified envs and assets tree, and the source must expose the pinned Plus task registry. Set the relevant ImageMagick runtime for the upstream Plus installation. The Plus asset setup requires independent upstream access and license review. Spatial and Plus use separate compatible environments in the historical project.

The portable launchers have been checked on CPU for argument construction. Full GPU execution from a newly created environment has not been verified. Consult [evaluation](evaluation.md) and [training](training.md) for protocol details.

## Official Spatial-Pro baseline

The official Goal 01 list is frozen separately from the Dev and Final lists. It contains ten tasks with fifty official initial states each. The checkpoint must be the pinned local Spatial-Pro snapshot; its files are checked against [the published hashes](../configs/spatial_pro_sha256.json). The source version and model code are checked at load time.

~~~sh
python scripts/evaluate/prepare_run.py --run "$RUN" --benchmark spatial \
  --split official --policy spatial_pro --libero-root "$LIBERO_PACKAGE" \
  --checkpoint "$SPATIAL_PRO"
python scripts/evaluate/run.py --run "$RUN" --upstream "$UPSTREAM" \
  --minivlm "$BASE" --libero-config "$LIBERO_CONFIG" --gpu 0 --egl 0
~~~

The second command prints the command. Add --execute to launch. The MiniVLM argument is required by the common interface but is not loaded for Spatial-Pro. The official list seeds once at initialization and retains RNG state for resumption. See [source adaptations](source_adaptations.md) for instrumentation and reproduction limits.
