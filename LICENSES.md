# Website licenses and credits

The layout and CSS are adapted from [Nerfies](https://nerfies.github.io/) by Keunhong Park et al. The [pinned website template](https://github.com/nerfies/nerfies.github.io/tree/657409a62d59a93163872c0e4921cf651b987810) is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Layout, content and interactions were modified for this study. The adapted template remains under CC BY-SA 4.0.

Original project code, statistics and original illustrations follow the [project MIT license](https://github.com/Lyan-X/VLA-Adapter-Robustness/blob/v1.0.1/LICENSE). The template and third-party components retain their respective terms.

## Simulation footage and observations

The videos show actual closed-loop MuJoCo simulation states, captured with a separate 1280 × 720 display camera. Unreviewed scene meshes are hidden and table and room surfaces are flat colored. This display filter does not change physics or policy inputs. Videos are encoded at 5 fps, one frame per 20 Hz simulation step, and therefore play at one quarter of simulation speed. The original, unfiltered inputs and full evidence remain private. Input-pixel views retain only reviewed regions after segmentation alignment and masking. The 512-pixel views are independent display renders from the matching query state.

Visible objects include the [Google Scanned Objects](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/) by Google LLC, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [pinned LIBERO object definitions](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/envs/objects/google_scanned_objects.py) identify the bowl, plate and ramekin. The scans are rendered in simulation and the display footage is filtered and encoded.

The simulated Panda arm and gripper use [robosuite v1.4.1](https://github.com/ARISE-Initiative/robosuite/blob/v1.4.1/robosuite/models/assets/robots/panda/robot.xml). Its [MIT notice](./ROBOSUITE_LICENSE.txt) credits Stanford Vision and Learning Lab and UT Robot Perception and Learning Lab. The Panda meshes derive from [Franka's franka_description](https://github.com/frankarobotics/franka_ros), licensed [Apache 2.0](./APACHE-2.0.txt). The [Franka notice](./FRANKA_NOTICE.txt) is included. MuJoCo is also covered by Apache 2.0. The [robosuite license](https://github.com/ARISE-Initiative/robosuite/blob/v1.4.1/LICENSE) includes its MuJoCo notice.

Unreviewed scene meshes and textures, raw simulation inputs, model weights and training data are excluded from this website. [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) retain their own terms. No general license is asserted for omitted assets.

[Visual provenance](./visual-provenance.json) lists the captured cases, identities, hashes and display processing. Historical end-effector plots are numerical trajectory visualizations. The browser uses native HTML, CSS, JavaScript and SVG without analytics.
