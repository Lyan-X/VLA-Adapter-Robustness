"""Restore the exact MiniVLM-initialized VLA policy saved by the G3 trainer.

The official inference helper expects a merged checkpoint. This loader keeps the
official base transfer, PEFT adapter, action head, proprio projector and action
queries separate, avoiding a duplicate merged model on disk.
"""

import gc
import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel, get_peft_model_state_dict
from peft.utils.save_and_load import load_peft_weights
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor, AutoTokenizer

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from prismatic.models import load
from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.projectors import ProprioProjector
from prismatic.vla.constants import ACTION_DIM, PROPRIO_DIM


CONFIG_SHA256 = "0662cde30dc0a629c40367608b018a2d93b976dd3020b55cac87a16414334376"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint(directory):
    root = Path(directory).resolve()
    manifest = root / "checksums.sha256"
    if not manifest.is_file():
        raise FileNotFoundError(f"Checkpoint has no frozen checksum manifest: {manifest}")
    verified = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid checkpoint path: {name}")
        path = root / relative if (root / "VIRTUAL_DELTA.json").is_file() else (root / relative).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f"Invalid checkpoint manifest entry: {name}")
        actual = sha256(path)
        if actual != digest:
            raise ValueError(f"Checkpoint checksum mismatch: {name}")
        verified[name] = actual
    if not verified:
        raise ValueError("Empty checkpoint checksum manifest")
    return verified


def component_file(root, name):
    start = root / f"{name}.pt"
    if start.is_file():
        return start
    matches = sorted(root.glob(f"{name}--*_checkpoint.pt"))
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} checkpoint in {root}; found {matches}")
    return matches[0]


def load_component(module, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}
    result = module.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Component load mismatch for {path}: {result}")


def load_policy(checkpoint_dir, source_root, minivlm_path, device="cuda:0"):
    """Return the official VLA object, its components and a strict load audit."""
    checkpoint = Path(checkpoint_dir)
    if (checkpoint / "delta_manifest.json").is_file():
        from checkpoint_delta import materialize
        virtual = materialize(checkpoint)
        bundle = load_policy(virtual, source_root, minivlm_path, device=device)
        bundle["audit"]["lossless_delta_source"] = str(checkpoint)
        return bundle
    source = Path(source_root)
    verified = verify_checkpoint(checkpoint)
    config_file = source / "pretrained_models/configs/config.json"
    if sha256(config_file) != CONFIG_SHA256:
        raise ValueError("Pinned VLA configuration changed")

    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    # Match the transfer in the pinned official finetune.py.
    vlm = load(str(minivlm_path), hf_token="", load_for_training=True)
    config = AutoConfig.from_pretrained(str(config_file), local_files_only=True)
    vla = AutoModelForVision2Seq.from_config(config, torch_dtype=torch.bfloat16).to(device)
    replace_map = (
        ("vision_backbone.dino_featurizer", "vision_backbone.featurizer"),
        ("vision_backbone.siglip_featurizer", "vision_backbone.fused_featurizer"),
        ("llm_backbone.llm", "language_model"),
        ("projector.projector.0", "projector.fc1"),
        ("projector.projector.2", "projector.fc2"),
        ("projector.projector.4", "projector.fc3"),
        ("gamma", "scale_factor"),
    )
    transferred = {}
    for key, value in vlm.state_dict().items():
        renamed = key
        for old, new in replace_map:
            renamed = renamed.replace(old, new)
        if renamed in transferred:
            raise ValueError(f"Duplicate transferred key: {renamed}")
        transferred[renamed] = value
    missing, unexpected = vla.load_state_dict(transferred, strict=False)
    if set(missing) != {"action_queries.weight"} or unexpected:
        raise RuntimeError(f"Unexpected MiniVLM transfer keys: missing={missing}, unexpected={unexpected}")
    del transferred, vlm
    gc.collect()
    vla.vision_backbone.set_num_images_in_input(2)

    adapter_dir = checkpoint / "lora_adapter"
    peft_model = PeftModel.from_pretrained(vla, str(adapter_dir), is_trainable=False)
    policy = peft_model.get_base_model()
    query = torch.load(checkpoint / "action_queries.pt", map_location="cpu", weights_only=True)
    if tuple(query.shape) != tuple(policy.action_queries.weight.shape):
        raise ValueError("Action-query shape mismatch")
    with torch.no_grad():
        policy.action_queries.weight.copy_(query.to(policy.action_queries.weight))

    # Compare the loaded adapter tensors with the checkpoint, including saved
    # token embeddings, instead of accepting PEFT loading warnings silently.
    expected = load_peft_weights(str(adapter_dir), device="cpu")
    actual = get_peft_model_state_dict(peft_model, save_embedding_layers=False)
    # PEFT saved the wrapped output embedding in this checkpoint. Its auto
    # detection differs after reconstruction; verify the saved tensor directly.
    missing_saved = set(expected) - set(actual)
    allowed_saved = {"base_model.model.language_model.lm_head.base_layer.weight"}
    if missing_saved:
        full_state = peft_model.state_dict()
        if not missing_saved <= allowed_saved or not missing_saved <= set(full_state):
            raise RuntimeError(f"Unrecognized saved adapter tensors: {sorted(missing_saved)}")
        actual.update({key: full_state[key] for key in missing_saved})
        del full_state
    if set(expected) != set(actual):
        raise RuntimeError(
            f"Adapter key mismatch: missing={sorted(set(expected)-set(actual))[:20]}, "
            f"extra={sorted(set(actual)-set(expected))[:20]}"
        )
    for key, value in expected.items():
        loaded = actual[key].detach().cpu()
        if not torch.equal(loaded, value.to(dtype=loaded.dtype)):
            raise RuntimeError(f"Adapter tensor differs after loading: {key}")
    adapter_tensor_count = len(expected)
    del expected, actual

    head_path = component_file(checkpoint, "action_head")
    proprio_path = component_file(checkpoint, "proprio_projector")
    head = L1RegressionActionHead(
        input_dim=policy.llm_dim, hidden_dim=policy.llm_dim, action_dim=ACTION_DIM, use_pro_version=True
    ).to(device=device, dtype=torch.bfloat16)
    proprio = ProprioProjector(llm_dim=policy.llm_dim, proprio_dim=PROPRIO_DIM).to(device=device, dtype=torch.bfloat16)
    load_component(head, head_path)
    load_component(proprio, proprio_path)
    stats = json.loads((checkpoint / "dataset_statistics.json").read_text(encoding="utf-8"))
    if "libero_spatial_no_noops" not in stats:
        raise ValueError("Spatial normalization statistics are absent")
    policy.norm_stats = stats
    policy.set_version("vla-adapter")
    # Instantiate the pinned local classes explicitly; AutoImageProcessor would
    # otherwise prompt for trust_remote_code when loading the saved processor.
    image_processor = PrismaticImageProcessor.from_pretrained(str(checkpoint), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
    processor = PrismaticProcessor(image_processor=image_processor, tokenizer=tokenizer)
    peft_model.eval()
    policy.eval()
    head.eval()
    proprio.eval()
    audit = {
        "status": "PASS",
        "checkpoint": str(checkpoint),
        "verified_checkpoint_files": verified,
        "base_config_sha256": CONFIG_SHA256,
        "transfer_missing_keys": list(missing),
        "transfer_unexpected_keys": list(unexpected),
        "adapter_tensors_equal": adapter_tensor_count,
        "action_queries_shape": list(query.shape),
        "action_head": str(head_path),
        "proprio_projector": str(proprio_path),
        "normalization_key": "libero_spatial_no_noops",
        "policy_class": type(policy).__name__,
        "processor_class": type(processor).__name__,
        "device": str(next(policy.parameters()).device),
        "parameter_count_with_adapter": sum(p.numel() for p in peft_model.parameters()),
    }
    return {"owner": peft_model, "model": policy, "head": head, "proprio": proprio, "processor": processor, "audit": audit}
