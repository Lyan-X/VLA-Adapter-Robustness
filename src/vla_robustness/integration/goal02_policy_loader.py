# -*- coding: utf-8 -*-
"""Dispatch official Spatial-Pro and strictly loaded LoRA policies."""
from policy_loader_v4 import load_policy as load_lora, sha256
import os

def load_policy(checkpoint, source_root, minivlm):
    if os.environ.get('VLA_MODEL_KIND') != 'M0':
        return load_lora(checkpoint,source_root,minivlm)
    from experiments.robot.libero import run_libero_eval as evaluation
    from spatial_pro_loader import load_spatial_pro as spatial_pro
    cfg=evaluation.GenerateConfig(pretrained_checkpoint=str(checkpoint),task_suite_name='libero_spatial',
        use_pro_version=True,use_film=False,use_l1_regression=True,use_proprio=True,use_minivlm=True,
        num_images_in_input=2,num_open_loop_steps=8,center_crop=True,unnorm_key='libero_spatial_no_noops')
    evaluation.validate_config(cfg)
    return spatial_pro(checkpoint,cfg)
