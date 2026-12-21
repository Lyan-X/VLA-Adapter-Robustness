# Limitations

- The project evaluates fixed simulated task and state lists. Some task states and Final results had historical exposure. The results do not establish unseen task generalization.
- Plus results cover a fixed LIBERO-Plus Spatial subset, not the full benchmark.
- S0 and S1 vary continuation randomness from one LoRA-3000 checkpoint. Two continuations cannot estimate variability across independent initial training runs.
- Cropping, color draws and resumed random streams were not fully matched. The reported comparisons describe the trained recipes and cannot identify isolated effects or their interaction.
- S1 C1−C0 on Plus-Final is +2.00 pp, with task cluster uncertainty spanning zero. Spatial noninferiority did not meet the predeclared lower-bound criterion.
- Some historical paired videos lack one side. Outcome and trace evidence were checked separately. Historical media are excluded from this release.
- Training loss and closed-loop success measure different properties. A decline at one checkpoint does not establish overfitting.
- Full fresh environment training and GPU reproduction were not run as part of this release preparation. The CPU analysis is independently executable.
- Simulation success does not establish physical robot safety or performance.
