# Source adaptations

The [source provenance](../results/summary/provenance.json) records original file hashes. The released integration files are adapted copies, with private paths removed or replaced by runtime arguments. The [adaptation inventory](../results/summary/code_adaptations.json) records the released hashes.

The Spatial-Pro loader is a new local-only implementation of the upstream load sequence. It verifies the pinned checkpoint files and source hashes, uses the upstream component loaders and fails on missing or unexpected model keys. The official 500-row manifest preserves the Goal 01 task, state and seed order with absolute paths removed. The evaluator adds instrumentation and a saved RNG state for resumption. Recreating a process can change simulator state and timing; a resumed run is not claimed to be bitwise identical.

Training uses the pinned upstream code and the project continuation changes. The S0 launcher selects the archived Goal 02 trainer and augmentation module; S1 selects the Goal 03 versions. The adaptation inventory also includes the source hashes of the Goal 02 files. The historical C2 resume stream is not reconstructed by the generic launcher. No new GPU training or simulation was run while preparing this candidate. Verify an independent run before treating the launchers as a fresh end-to-end reproduction.
