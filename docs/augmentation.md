# Multi-camera augmentation

The [actual implementation](../src/vla_robustness/integration/goal03_augmentation.py) patches the RLDS observation transform for the selected mode. C0 preserves upstream augmentation. For C1, G and C2, a stateless seed selects a gate with probability 0.8 and brightness, contrast, saturation and hue factors. The ranges are 0.8–1.2, 0.8–1.2, 0.85–1.15 and −0.03–0.03 respectively. Cropping precedes photometric operations. Values are clipped between operations.

| Branch | Gate | Color parameters | Geometry |
| --- | --- | --- | --- |
| C0 | upstream | upstream | upstream crop |
| C1 | shared | shared | explicit crop first |
| G | shared with C1 | independent by camera and timestep | explicit crop first |
| C2 | independent | independent | explicit crop first |

The model consumes one frame per camera. This experiment cannot identify a temporal consistency effect. In the first 400 audited records, C1/G shared all gates and 389 crop pairs. G/C2 matched color and crop parameters in 384 records. C0/C1 had 13 crop differences. C2 resumed with verified optimizer state at 5k, but its later random stream diverged. Full stepwise random stream equivalence was not established.

C1 versus C0 measures the difference between complete training recipes. C1 versus G and G versus C2 provide conditional comparisons with remaining confounds. A complete two by two design and independent starting checkpoints would be needed for stronger causal attribution.

See the [CPU augmentation test](../src/vla_robustness/integration/test_augmentation_goal03.py) for TensorFlow checks. Historical image samples are excluded from this release.
