"""Load the pinned Spatial-Pro snapshot without modifying or downloading it."""
import hashlib
import inspect
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_spatial_pro(checkpoint):
    checkpoint = Path(checkpoint).resolve()
    pinned = json.loads((ROOT / "configs/spatial_pro_sha256.json").read_text(encoding="utf-8"))
    for filename, expected in pinned["files"].items():
        if sha256(checkpoint / filename) != expected:
            raise ValueError("Spatial-Pro checksum mismatch: " + filename)
    return pinned


def load_spatial_pro(checkpoint, cfg):
    import torch
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    from experiments.robot.openvla_utils import (
        get_action_head, get_proprio_projector, get_processor, _load_dataset_stats)
    from experiments.robot.libero import run_libero_eval as evaluation

    checkpoint = Path(checkpoint).resolve()
    pinned = verify_spatial_pro(checkpoint)
    for cls, filename in ((OpenVLAConfig, "configuration_prismatic.py"),
                          (OpenVLAForActionPrediction, "modeling_prismatic.py")):
        if sha256(inspect.getfile(cls)) != pinned["source_files"][filename]:
            raise ValueError("Pinned VLA source differs: " + filename)
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)
    model, info = AutoModelForVision2Seq.from_pretrained(
        str(checkpoint), torch_dtype=torch.bfloat16, trust_remote_code=False,
        local_files_only=True, low_cpu_mem_usage=False, output_loading_info=True)
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError("Spatial-Pro loading " + key + ": " + str(info[key]))
    model.vision_backbone.set_num_images_in_input(2)
    model.to("cuda:0").eval()
    model.set_version(cfg.save_version)
    _load_dataset_stats(model, str(checkpoint))
    head = get_action_head(cfg, model.llm_dim)
    proprio = get_proprio_projector(cfg, model.llm_dim, 8)
    processor = get_processor(cfg)
    evaluation.check_unnorm_key(cfg, model)
    return {"model": model, "head": head, "proprio": proprio, "processor": processor,
            "audit": {"status": "PASS", "revision": pinned["revision"],
                      "files": pinned["files"], "source_files": pinned["source_files"],
                      "loading_info": info, "local_files_only": True}}
