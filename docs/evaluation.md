# Evaluation protocol

The pinned upstream [run_libero_eval.py](https://github.com/OpenHelix-Team/VLA-Adapter/blob/23fa0c9c159e2aa04341cdd3e924f44061311060/experiments/robot/libero/run_libero_eval.py) supplies run_episode, get_action and process_action. The project wrappers record observations, the raw and processed action, queue indices, simulator feedback and the BDDL success predicate. One environment step advances 0.05 s in the audited configuration.

The policy receives the main and wrist RGB views plus an 8-dimensional state. It predicts an 8×7 chunk, which is consumed in FIFO order before the next query. The protocol includes 10 stabilization steps and up to 220 policy steps. A horizon failure remains a failure. Infrastructure exceptions are recorded separately and can be retried with a new attempt identity.

Goal 01 used 50 official initial states per Spatial task. Goal 02/03 used fixed Dev and Final lists. Spatial-Dev and Plus-Dev each have 100 episodes. Spatial-Final has 400 and Plus-Final 300. The Plus list is a Spatial subset spanning background textures, camera viewpoints, light conditions, robot initial states and sensor noise. The base tasks and some states overlap across lists.

Paired comparisons check split, benchmark, episode, task, initial state and hash, category, variant, seeds and asset and protocol hashes. Differences are first minus second. The exact two-sided McNemar test uses discordant pairs. Episode bootstrap and task cluster bootstrap use 10,000 replicates and seed 20261217. Task bootstrap resamples the ten task clusters. The predeclared five secondary comparisons receive Holm adjustment. The noninferiority threshold is a one-sided task cluster lower bound strictly above −2 percentage points.

Checkpoint selection used the mean of Spatial-Dev and Plus-Dev, with earlier steps winning ties. Final was not used for selection. The fixed lists have historical exposure. See the released [comparison definitions](../configs/evaluation/contrasts.json).
