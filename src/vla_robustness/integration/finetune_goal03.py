"""
finetune.py

Fine-tunes Qwen2.5-0.5B via LoRA.
"""

import os
import time
import json
import signal
import random
import hashlib
import subprocess
from contextlib import nullcontext
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Type
import torch.nn.functional as F
import numpy as np
import draccus
import torch
import torch.distributed as dist
import torch.nn as nn
import tqdm
from accelerate import PartialState
from huggingface_hub import HfApi, snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import MultiStepLR, CosineAnnealingLR
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor
from transformers.modeling_outputs import CausalLMOutputWithPast
import wandb

from experiments.robot.openvla_utils import (
    check_model_logic_mismatch,
    model_is_on_hf_hub,
    update_auto_map
)
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.models.film_vit_wrapper import FiLMedPrismaticVisionBackbone
from prismatic.models.projectors import ProprioProjector
from prismatic.training.train_utils import (
    compute_actions_l1_loss,
    compute_token_accuracy,
    get_current_action_mask,
    get_next_actions_mask
)
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.constants import (
    ACTION_DIM,
    ACTION_PROPRIO_NORMALIZATION_TYPE,
    NUM_ACTIONS_CHUNK,
    PROPRIO_DIM,
    NUM_TOKENS
)
from prismatic.vla.datasets import RLDSDataset, RLDSBatchTransform
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics
from prismatic.models import load, load_vla



# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

@dataclass
class FinetuneConfig:
    # fmt: off
    config_file_path: str = "openvla/openvla-7b"     # Path to necessary config files of LA-Adapter
    vlm_path: str = "openvla/openvla-7b"             # Path to OpenVLA model (on HuggingFace Hub or stored locally)
    use_minivlm: bool = False                        #
    resum_vla_path: str = "openvla/openvla-7b"       # Path to OpenVLA model (on HuggingFace Hub or stored locally)

    # Dataset
    data_root_dir: Path = Path("datasets/rlds")      # Directory containing RLDS datasets
    dataset_name: str = "aloha_scoop_x_into_bowl"    # Name of fine-tuning dataset (e.g., `aloha_scoop_x_into_bowl`)
    run_root_dir: Path = Path("runs")                # Path to directory to store logs & checkpoints
    shuffle_buffer_size: int = 100_000               # Dataloader shuffle buffer size (can reduce if OOM errors occur)

    # Algorithm and architecture
    use_l1_regression: bool = True                   # If True, trains continuous action head with L1 regression objective
    use_diffusion: bool = False                      # If True, trains continuous action head with diffusion modeling objective (DDIM)
    num_diffusion_steps: int = 50                    # (When `diffusion==True`) Number of diffusion steps for training
    use_film: bool = False                           # If True, uses FiLM to infuse language inputs into visual features
    num_images_in_input: int = 1                     # Number of images in the VLA input (default: 1)
    use_proprio: bool = False                        # If True, includes robot proprioceptive state in input
    phase1_path: str = "None"

    # Training configuration
    batch_size: int = 8                              # Batch size per device (total batch size = batch_size * num GPUs)
    learning_rate: float = 5e-4                      # Learning rate
    lr_warmup_steps: int = 0.1                       # Number of steps to warm up learning rate (from 10 percent to 100 percent)
    num_steps_before_decay: int = 100000             # Number of steps before LR decays by 10x
    grad_accumulation_steps: int = 1                 # Number of gradient accumulation steps
    max_steps: int = 200000                          # Max number of training steps
    use_val_set: bool = False                        # If True, uses validation set and log validation metrics
    val_freq: int = 10_000                           # (When `use_val_set==True`) Validation set logging frequency in steps
    val_time_limit: int = 180                        # (When `use_val_set==True`) Time limit for computing validation metrics
    save_freq: int = 10_000                          # Checkpoint saving frequency in steps
    save_latest_checkpoint_only: bool = False        # If True, saves only 1 checkpoint, overwriting latest checkpoint
                                                     #   (If False, saves all checkpoints)
    resume: bool = False                             # If True, resumes from checkpoint
    resume_step: Optional[int] = None                # (When `resume==True`) Step number that we are resuming from
    image_aug: bool = True                           # If True, trains with image augmentations (HIGHLY RECOMMENDED)
    diffusion_sample_freq: int = 50                  # (When `use_diffusion==True`) Frequency for sampling in steps

    # LoRA
    use_lora: bool = False                           # If True, uses LoRA fine-tuning
    lora_rank: int = 32                              # Rank of LoRA weight matrix
    lora_dropout: float = 0.0                        # Dropout applied to LoRA weights
    merge_lora_during_training: bool = False         # If True, merges LoRA weights and saves result during training
                                                     #   Note: Merging can be very slow on some machines. If so, set to
                                                     #         False and merge final checkpoint offline!

    # Full Finetune
    use_fz: bool = False                             # If True, uses LoRA fine-tuning

    # Logging
    wandb_entity: str = "your-wandb-entity"          # Name of WandB entity
    wandb_project: str = "your-wandb-project"        # Name of WandB project
    run_id_note: Optional[str] = None                # Extra note to add to end of run ID for logging
    run_id_override: Optional[str] = None            # Optional string to override the run ID with
    wandb_log_freq: int = 10                         # WandB logging frequency in steps

    # revision version
    use_pro_version: bool = True                             # the version number
    phase: str = "Training"
    seed: int = 20261216
    resume_checkpoint_dir: Optional[Path] = None
    resume_state_path: Optional[Path] = None
    # fmt: on



def remove_ddp_in_checkpoint(state_dict) -> dict:
    """
    Removes the 'module.' prefix from parameter names in a PyTorch model state dictionary that was saved using
    DistributedDataParallel (DDP).

    When a model is trained using PyTorch's DistributedDataParallel, the saved state dictionary contains parameters
    prefixed with 'module.'. This function removes these prefixes to make the state dictionary compatible when
    loading into models that are not yet wrapped in DDP.

    Args:
        state_dict (dict): PyTorch model state dictionary.

    Returns:
        dict: A new state dictionary with the same contents but with 'module.' prefixes removed from parameter names.
              Parameters without the 'module.' prefix remain unchanged.
    """
    new_state_dict = {}
    for k, v in state_dict.items():
        if k[:7] == "module.":
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    return new_state_dict



def get_run_id(cfg) -> str:
    """
    Generates or retrieves an identifier string for an experiment run.

    Args:
        cfg (FinetuneConfig): Training configuration.

    Returns:
        str: Experiment run ID.
    """
    if cfg.run_id_override is not None:
        # Override the run ID with the user-provided ID
        run_id = cfg.run_id_override
    elif cfg.resume:
        # Override run ID with the previous resumed run's ID
        run_id = cfg.config_file_path.split("/")[-1]
        # Remove the "--XXX_chkpt" suffix from the run ID if it exists
        if "chkpt" in run_id.split("--")[-1]:
            run_id = "--".join(run_id.split("--")[:-1])
    else:
        run_id = (
            f"{cfg.config_file_path.split('/')[-1]}+{cfg.dataset_name}"
            f"+b{cfg.batch_size * cfg.grad_accumulation_steps}"
            f"+lr-{cfg.learning_rate}"
        )
        if cfg.use_fz:
            run_id += f"+frozen+dropout-{cfg.lora_dropout}"
        if cfg.use_lora:
            run_id += f"+lora-r{cfg.lora_rank}+dropout-{cfg.lora_dropout}"
        if cfg.image_aug:
            run_id += "--image_aug"
        if cfg.run_id_note is not None:
            run_id += f"--{cfg.run_id_note}"
    return run_id



def load_checkpoint(module_name: str, path: str, step: int, device: str = "cpu") -> dict:
    """
    Loads a checkpoint for a given module.

    Args:
        module_name (str): Name of model component to load checkpoint for.
        path (str): Path to checkpoint directory.
        step (int): Gradient step number of saved checkpoint.
        device (str): String specifying how to remap storage locations (default = "cpu").

    Returns:
        dict: PyTorch model state dictionary.
    """
    checkpoint_path = os.path.join(path, f"{module_name}--{step}_checkpoint.pt")
    print(f"Loading checkpoint: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, weights_only=True, map_location=device)
    return remove_ddp_in_checkpoint(state_dict)



def wrap_ddp(module: nn.Module, device_id: int, find_unused: bool = False) -> DDP:
    """
    Wrap a module with DistributedDataParallel.

    Args:
        module (nn.Module): PyTorch module.
        device_id (str): Device ID.
        find_unused (bool): Whether to detect parameters without gradients in distributed training.

    Returns:
        DistributedDataParallel: PyTorch module wrapped with DDP.
    """
    return DDP(module, device_ids=[device_id], find_unused_parameters=find_unused, gradient_as_bucket_view=True)



def count_parameters(module: nn.Module, name: str) -> None:
    """
    Counts and prints the number of trainable parameters in a module.

    Args:
        module (nn.Module): PyTorch module.
        module_name (str): Name of model component.

    Returns:
        None.
    """
    num_params = sum(p.numel() for p in module.parameters() if p.requires_grad)

    print(f"# trainable params in {name}: {num_params}")


_STOP_REQUESTED = False


def _request_safe_stop(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"Received signal {signum}; will stop after the current optimizer update and save a checkpoint.", flush=True)


def _action_queries_module(vla):
    module = vla.module if hasattr(vla, "module") else vla
    if hasattr(module, "base_model"):
        module = module.base_model.model
    if not hasattr(module, "action_queries"):
        raise RuntimeError("Could not locate action_queries on the unwrapped VLA model")
    return module


def _trainable_fingerprint(modules) -> str:
    digest = hashlib.sha256()
    for module_name, module in modules:
        for name, parameter in module.named_parameters():
            if parameter.requires_grad:
                digest.update(f"{module_name}.{name}".encode("utf-8"))
                digest.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _save_training_start_snapshot(
    run_dir,
    cfg,
    vla,
    processor,
    action_head,
    proprio_projector,
    train_dataset,
    distributed_state,
    trainable_fingerprint,
):
    """Persist the actual step-zero MiniVLM-initialized policy for paired evaluation."""
    if not distributed_state.is_main_process:
        return

    snapshot_dir = Path(run_dir) / "training_start"
    snapshot_dir.mkdir(parents=True, exist_ok=False)
    adapter_dir = snapshot_dir / "lora_adapter"
    (vla.module if hasattr(vla, "module") else vla).save_pretrained(adapter_dir)
    processor.save_pretrained(snapshot_dir)

    action_queries = _action_queries_module(vla).action_queries.weight.detach().cpu()
    torch.save(action_queries, snapshot_dir / "action_queries.pt")
    if action_head is not None:
        torch.save(action_head.state_dict(), snapshot_dir / "action_head.pt")
    if proprio_projector is not None:
        torch.save(proprio_projector.state_dict(), snapshot_dir / "proprio_projector.pt")

    save_dataset_statistics(train_dataset.dataset_statistics, snapshot_dir)
    model_config = AutoConfig.from_pretrained(cfg.config_file_path)
    model_config.save_pretrained(snapshot_dir / "vla_config")

    transfer_path = Path(run_dir) / "model_transfer_audit.json"
    transfer_audit = json.loads(transfer_path.read_text(encoding="utf-8")) if transfer_path.is_file() else None
    cfg_json = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(cfg).items()
    }
    metadata = {
        "snapshot_type": "actual_pre_training_policy",
        "optimizer_update": 0,
        "base_model_repo": "Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b",
        "base_model_revision": "5cfd2cc6da00c06e0be7abf35d43ec792d8e9498",
        "dataset_revision": "6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551",
        "vla_source_commit": "23fa0c9c159e2aa04341cdd3e924f44061311060",
        "seed": int(cfg.seed),
        "trainable_parameter_fingerprint_sha256": trainable_fingerprint,
        "lora_rank": int(cfg.lora_rank),
        "num_images_in_input": int(cfg.num_images_in_input),
        "use_proprio": bool(cfg.use_proprio),
        "use_pro_version": bool(cfg.use_pro_version),
        "action_proprio_normalization_type": ACTION_PROPRIO_NORMALIZATION_TYPE,
        "trainer_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "training_config": cfg_json,
        "model_transfer_audit": transfer_audit,
        "note": "This is the exact randomly initialized VLA-Adapter policy after MiniVLM weight transfer and before optimizer update 1. It is the actual training start, not Spatial-Pro.",
    }
    (snapshot_dir / "snapshot_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )

    file_hashes = {}
    for path in sorted(snapshot_dir.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            file_hashes[str(path.relative_to(snapshot_dir))] = digest.hexdigest()
    (snapshot_dir / "checksums.sha256").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in file_hashes.items()),
        encoding="utf-8",
    )
    print(f"Saved step-zero training-start policy snapshot: {snapshot_dir}", flush=True)


def _save_resume_state(state_path, global_step, optimizer, scheduler, loss_value, grad_norm):
    state = {
        "global_step": int(global_step),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "last_loss": float(loss_value),
        "last_grad_norm": float(grad_norm),
        "resume_note": "Optimizer/model/RNG state saved at an optimizer boundary. RLDS iterator position is not serialized; a resumed run restarts the shuffled stream and is therefore not sample-order identical.",
    }
    state_path = Path(state_path)
    if state_path.suffix != ".pt":
        state_path = state_path / "resume_state.pt"
    temporary_path = state_path.with_suffix(state_path.suffix + ".tmp")
    torch.save(state, temporary_path)
    os.replace(temporary_path, state_path)


def _restore_resume_state(path, optimizer, scheduler):
    state = torch.load(path, map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    if torch.cuda.is_available() and state.get("cuda_rng"):
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state



def init_module(
    module_class: Type[nn.Module],
    module_name: str,
    cfg: FinetuneConfig,
    device_id: int,
    module_args: dict,
    to_bf16: bool = False,
    find_unused_params: bool = False,
) -> DDP:
    """
    Initializes a module, optionally loads checkpoint, moves to device, and wraps with DDP.

    Args:
        module_class (Type[nn.Module]): Class of PyTorch module to initialize.
        module_name (str): Name of model component to load checkpoint for.
        cfg (FinetuneConfig): Training configuration.
        device_id (str): Device ID.
        module_args (dict): Args for initializing the module.
        to_bf16 (bool): Whether to convert to torch.bfloat16 data type.
        find_unused_params (bool): Whether to detect parameters without gradients in distributed training.

    Returns:
        DistributedDataParallel: PyTorch module wrapped with DDP.
    """
    module = module_class(**module_args)
    count_parameters(module, module_name)

    if cfg.resume:
        checkpoint_source = cfg.resume_checkpoint_dir or Path(cfg.resum_vla_path)
        state_dict = load_checkpoint(module_name, str(checkpoint_source), cfg.resume_step)
        module.load_state_dict(state_dict)
        print('loaded!!!!!!!!!')

    if to_bf16:
        module = module.to(torch.bfloat16)
    module = module.to(device_id)

    return wrap_ddp(module, device_id, find_unused_params)



def run_forward_pass(
    vla,
    action_head,
    proprio_projector,
    batch,
    action_tokenizer,
    device_id,
    use_l1_regression,
    use_proprio,
    use_film,
    num_patches,
    compute_diffusion_l1=False,
    use_pro_version=True,
    cfg=None
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute model forward pass and metrics for both training and validation.

    Args:
        vla (OpenVLAForActionPrediction): Vision-language-action policy.
        action_head (nn.Module): Action head module.
        noisy_action_projector (nn.Module): Noisy action projector module (only used for diffusion).
        proprio_projector (nn.Module): Proprioceptive state projector module.
        batch (dict): Input batch.
        action_tokenizer (ActionTokenizer): Action tokenizer.
        device_id (str): Device ID.
        use_l1_regression (bool): Whether to use L1 regression.
        use_diffusion (bool): Whether to use diffusion.
        use_proprio (bool): Whether to use proprioceptive state as input.
        use_film (bool): Whether to use FiLM for better language following.
        num_patches (int): Number of vision patches.
        compute_diffusion_l1 (bool): Whether to sample actions and compute L1 loss for diffusion (do this once every
                                    diffusion_sample_freq steps during training; do it every batch for validation)
        num_diffusion_steps (int): Number of diffusion steps (only used for diffusion).

    Returns:
        tuple: (loss, metrics_dict)
            loss: The loss tensor with gradient for backpropagation.
            metrics_dict: Dictionary of computed metrics (detached values for logging).
    """
    metrics = {}

    # Get ground-truth action labels
    ground_truth_actions = batch["actions"].to(device_id).to(torch.bfloat16)
    noise, noisy_actions, diffusion_timestep_embeddings = None, None, None

    # VLA forward pass
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output: CausalLMOutputWithPast = vla(
            input_ids=batch["input_ids"].to(device_id),
            attention_mask=batch["attention_mask"].to(device_id),
            pixel_values=batch["pixel_values"].to(torch.bfloat16).to(device_id),
            labels=batch["labels"],
            output_hidden_states=True,
            proprio=batch["proprio"] if use_proprio else None,
            proprio_projector=proprio_projector if use_proprio else None,
            noisy_actions=None,
            noisy_action_projector=None,
            diffusion_timestep_embeddings=None,
            use_film=use_film,
            )

    # Get action masks needed for logging
    ground_truth_token_ids = batch["labels"][:,1:].to(device_id)
    current_action_mask = get_current_action_mask(ground_truth_token_ids)
    next_actions_mask = get_next_actions_mask(ground_truth_token_ids)

    # Compute metrics for discrete action representation (next-token prediction)
    if not (use_l1_regression):
        loss = output.loss
        predicted_token_ids = output.logits[:, num_patches:-1].argmax(dim=2)

        curr_action_accuracy = compute_token_accuracy(
            predicted_token_ids,
            ground_truth_token_ids,
            mask=current_action_mask
            )
        curr_action_l1_loss = compute_actions_l1_loss(
            action_tokenizer,
            predicted_token_ids,
            ground_truth_token_ids,
            mask=current_action_mask
            )
        next_actions_accuracy = compute_token_accuracy(
            predicted_token_ids,
            ground_truth_token_ids,
            mask=next_actions_mask
            )
        next_actions_l1_loss = compute_actions_l1_loss(
            action_tokenizer,
            predicted_token_ids,
            ground_truth_token_ids,
            mask=next_actions_mask
            )

        metrics.update(
            {
                "loss_value": loss.item(),  # Detached value for logging
                "curr_action_accuracy": curr_action_accuracy.item(),
                "curr_action_l1_loss": curr_action_l1_loss.item(),
                "next_actions_accuracy": next_actions_accuracy.item(),
                "next_actions_l1_loss": next_actions_l1_loss.item(),
                }
            )

    # Compute metrics for continuous action representations (L1 regression)
    else:
        # Get last layer hidden states
        multi_layer_hidden_states = []

        for item in output.hidden_states[0:]:
            # last_hidden_states = output.hidden_states[-1]  # (B, seq_len, D)
            # Get hidden states for text portion of prompt+response (after the vision patches)
            text_hidden_states = item[:, num_patches:-1]
            # Get hidden states for action portion of response
            batch_size = batch["input_ids"].shape[0]
            # actions_hidden_states = text_hidden_states[:, -1, :].reshape(batch_size, 1, -1).to(torch.bfloat16)
            actions_hidden_states = text_hidden_states[current_action_mask | next_actions_mask].reshape(batch_size, 1,NUM_TOKENS, -1).to(torch.bfloat16)
            task_latten_states = item[:, :num_patches].reshape(batch_size, 1, num_patches , -1)
            all_hidden_states = torch.cat((task_latten_states, actions_hidden_states),2)
            multi_layer_hidden_states.append(all_hidden_states)
        multi_layer_hidden_states = torch.cat(multi_layer_hidden_states, dim = 1)

        predicted_actions = action_head.module.predict_action(
            multi_layer_hidden_states,
            proprio=batch["proprio"] if use_proprio else None,
            proprio_projector=proprio_projector if use_proprio else None,
            phase=cfg.phase,
            )

        loss = torch.nn.L1Loss()(predicted_actions, ground_truth_actions)

        metrics.update(
            {
                "loss_value": loss.item(),  # Detached value for logging
            }
        )

        # Get detailed L1 losses for logging
        should_log_l1_loss = use_l1_regression
        if should_log_l1_loss:
            ground_truth_curr_action = ground_truth_actions[:, 0]
            predicted_curr_action = predicted_actions[:, 0]
            ground_truth_next_actions = ground_truth_actions[:, 1:]
            predicted_next_actions = predicted_actions[:, 1:]
            curr_action_l1_loss = torch.nn.L1Loss()(ground_truth_curr_action, predicted_curr_action)
            next_actions_l1_loss = torch.nn.L1Loss()(ground_truth_next_actions, predicted_next_actions)
            if compute_diffusion_l1:
                print('curr: ',curr_action_l1_loss.item())
                # print('next: ',next_actions_l1_loss.item())

            metrics.update(
                {
                    "curr_action_l1_loss": curr_action_l1_loss.item(),
                    "next_actions_l1_loss": next_actions_l1_loss.item(),
                }
            )

    # Return both the loss tensor (with gradients) and the metrics dictionary (with detached values)
    return loss, metrics



def compute_smoothened_metrics(metrics_deques) -> dict:
    """
    Compute smoothened metrics from recent deques.

    Args:
        metrics_deques (dict): Dictionary of deques containing recent metrics.

    Returns:
        dict: Dictionary of smoothened metrics.
    """
    smoothened_metrics = {}
    for name, deque in metrics_deques.items():
        if deque and len(deque) > 0:
            smoothened_metrics[name] = sum(deque) / len(deque)
    return smoothened_metrics



def log_metrics_to_wandb(metrics, prefix, step, wandb_entity) -> None:
    """
    Log metrics to Weights & Biases.

    Args:
        metrics (dict): Dictionary of metrics to log
        prefix (str): Prefix for metric names
        step (int): Training step
        wandb_entity (str): W&B entity instance

    Returns:
        None.
    """
    log_dict = {}
    for name, value in metrics.items():
        # Map loss_value to Loss for better readability in W&B
        if name == "loss_value":
            log_dict[f"{prefix}/Loss"] = value
        # Keep other metrics as is
        else:
            log_dict[f"{prefix}/{name.replace('_', ' ').title()}"] = value
    wandb_entity.log(log_dict, step=step)



def save_training_checkpoint(
    cfg,
    run_dir,
    log_step,
    vla,
    processor,
    proprio_projector,
    noisy_action_projector,
    action_head,
    train_dataset,
    distributed_state,
    new_state_dict,
    optimizer,
    scheduler,
    global_step,
    loss_value,
    grad_norm,

) -> None:
    """
    Save all training checkpoints including model components, LoRA adapter, and dataset statistics.

    Args:
        cfg (FinetuneConfig): Training configuration.
        run_dir (Path): Experiment run directory path.
        log_step (int): Current logging step.
        vla (OpenVLAForActionPrediction): Vision-language-action policy.
        processor (PrismaticProcessor): OpenVLA inputs processor.
        proprio_projector (nn.Module): Proprioceptive state projector module.
        noisy_action_projector (nn.Module): Noisy action projector module (only used for diffusion).
        action_head (nn.Module): Action head module.
        train_dataset (RLDSDataset): Training dataset.
        distributed_state (PartialState): Distributed training state.

    Returns:
        None.
    """
    # Determine checkpoint paths and naming
    if cfg.save_latest_checkpoint_only:
        checkpoint_dir = run_dir
        checkpoint_name_suffix = "latest_checkpoint.pt"
    else:
        checkpoint_dir = Path(str(run_dir) + f"--{log_step}_chkpt")
        checkpoint_name_suffix = f"{log_step}_checkpoint.pt"

    adapter_dir = checkpoint_dir / "lora_adapter"

    # Create directories and save dataset statistics (main process only)
    if distributed_state.is_main_process:
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(adapter_dir, exist_ok=True)
        save_dataset_statistics(train_dataset.dataset_statistics, checkpoint_dir)
        print(f"Saving Model Checkpoint for Step {log_step}")

    # Wait for directories to be created
    dist.barrier()

    # Save model components (main process only)
    if distributed_state.is_main_process:
        # Save processor and LoRA adapter
        processor.save_pretrained(checkpoint_dir)

        if cfg.use_fz:
            vla.module.save_pretrained(checkpoint_dir) # directly save checkpoint without lora
        else:
            vla.module.save_pretrained(adapter_dir)

        # Save other components
        if cfg.use_proprio and proprio_projector is not None:
            torch.save(proprio_projector.state_dict(), checkpoint_dir / f"proprio_projector--{checkpoint_name_suffix}")

        if cfg.use_diffusion and noisy_action_projector is not None:
            torch.save(
                noisy_action_projector.state_dict(), checkpoint_dir / f"noisy_action_projector--{checkpoint_name_suffix}"
            )

        if cfg.use_l1_regression and action_head is not None:
            torch.save(action_head.state_dict(), checkpoint_dir / f"action_head--{checkpoint_name_suffix}")

        if cfg.use_film:
            # To be safe, just save the entire vision backbone (not just FiLM components)
            torch.save(
                vla.module.vision_backbone.state_dict(), checkpoint_dir / f"vision_backbone--{checkpoint_name_suffix}"
            )

        # The MiniVLM action-query embedding is newly initialized and trained with VLA-Adapter.
        # It is not part of the PEFT adapter, so retain it explicitly in every checkpoint.
        action_queries = _action_queries_module(vla).action_queries.weight.detach().cpu()
        torch.save(action_queries, checkpoint_dir / "action_queries.pt")
        _save_resume_state(checkpoint_dir / "resume_state.pt", global_step, optimizer, scheduler, loss_value, grad_norm)

    # Wait for model components to be saved
    dist.barrier()

    # Merge LoRA weights into base model and save resulting model checkpoint
    # Note: Can be very slow on some devices; if so, we recommend merging offline
    if cfg.use_lora and cfg.merge_lora_during_training:
        if cfg.use_minivlm:
            config = AutoConfig.from_pretrained("pretrained_models/configs/config.json")
            base_vla = AutoModelForVision2Seq.from_config(config, torch_dtype=torch.bfloat16)  # Create a new model with configuration, the parameters are randomly initialized
            # print(new_state_dict['action_queries.weight'])
            new_state_dict['action_queries.weight'] = vla.state_dict()['module.base_model.model.action_queries.weight'].cpu()
            missing_keys, unexpected_keys = base_vla.load_state_dict(new_state_dict, strict=False)

        else:
            base_vla = AutoModelForVision2Seq.from_pretrained(
            cfg.config_file_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=False, trust_remote_code=False
        )


        merged_vla = PeftModel.from_pretrained(base_vla, adapter_dir)
        merged_vla = merged_vla.merge_and_unload()

        if distributed_state.is_main_process:
            merged_vla.save_pretrained(checkpoint_dir)
            print(f"Saved merged model for Step {log_step} at: {checkpoint_dir}")

        # Wait for merged model to be saved
        dist.barrier()



def run_validation(
    vla,
    action_head,
    noisy_action_projector,
    proprio_projector,
    val_dataloader,
    action_tokenizer,
    device_id,
    cfg,
    num_patches,
    log_step,
    distributed_state,
    val_time_limit,
) -> None:
    """
    Compute validation set metrics for logging.

    Args:
        vla (OpenVLAForActionPrediction): Vision-language-action policy.
        action_head (nn.Module): Action head module.
        noisy_action_projector (nn.Module): Noisy action projector module (only used for diffusion).
        proprio_projector (nn.Module): Proprioceptive state projector module.
        val_dataloader (DataLoader): Validation data loader.
        action_tokenizer (ActionTokenizer): Action tokenizer.
        device_id (str): Device ID.
        cfg (FinetuneConfig): Training configuration.
        num_patches (int): Number of vision patches.
        log_step (int): Current logging step.
        distributed_state (PartialState): Distributed training state.
        val_time_limit (int): Time limit for computing validation metrics.

    Returns:
        None.
    """
    val_start_time = time.time()
    vla.eval()
    val_batches_count = 0

    # List to store validation metrics
    all_val_metrics = []

    with torch.no_grad():
        for batch in val_dataloader:
            # Always compute L1 loss for validation, even for diffusion
            _, metrics = run_forward_pass(
                vla=vla,
                action_head=action_head,
                proprio_projector=proprio_projector,
                batch=batch,
                action_tokenizer=action_tokenizer,
                device_id=device_id,
                use_l1_regression=cfg.use_l1_regression,
                use_proprio=cfg.use_proprio,
                use_film=cfg.use_film,
                num_patches=num_patches,
                compute_diffusion_l1=True,
                use_pro_version=cfg.use_pro_version
            )

            # Add the loss value to the metrics
            metrics["loss"] = metrics["loss_value"]
            all_val_metrics.append(metrics)
            val_batches_count += 1

            # Cut testing on validation set short if it exceeds time limit
            if time.time() - val_start_time > val_time_limit:
                break

    # Compute average validation metrics
    avg_val_metrics = {}
    for metric_name in all_val_metrics[0].keys():
        values = [metrics[metric_name] for metrics in all_val_metrics if metric_name in metrics]
        if values:
            avg_val_metrics[metric_name] = sum(values) / len(values)

    # Add batch count to metrics
    avg_val_metrics["val_batches_count"] = val_batches_count

    # Log validation metrics to W&B
    if distributed_state.is_main_process:
        log_metrics_to_wandb(avg_val_metrics, "VLA Val", log_step, wandb)



@draccus.wrap()
def finetune(cfg: FinetuneConfig) -> None:
    """
    Fine-tunes base VLA on demonstration dataset via LoRA.

    Allows toggling different action representations (discrete vs. continuous), different learning objectives
    (next-token prediction vs. L1 regression vs. diffusion), FiLM. Also allows for additional model inputs,
    such as additional camera images and robot proprioceptive state. Assumes parallel action generation with
    action chunking.

    Args:
        cfg (FinetuneConfig): Training configuration.

    Returns:
        None.
    """

    global RAW_STATE_DICT

    assert not (cfg.use_l1_regression and cfg.use_diffusion), (
        "Cannot do both L1 regression and diffusion. Please pick one of them!"
    )

    # Trim trailing forward slash ('/') in VLA path if it exists
    cfg.config_file_path = cfg.config_file_path.rstrip("/")
    print(f"Fine-tuning OpenVLA Model `{cfg.config_file_path}` on `{cfg.dataset_name}`")

    # Get experiment run ID
    run_id = get_run_id(cfg)

    # Create experiment run directory
    run_dir = cfg.run_root_dir / run_id
    os.makedirs(run_dir, exist_ok=True)

    # GPU setup
    distributed_state = PartialState()
    device_id = distributed_state.local_process_index
    torch.cuda.set_device(device_id)
    torch.cuda.empty_cache()

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(cfg.seed)
    except Exception as exc:
        print(f"TensorFlow seed setup warning: {type(exc).__name__}: {exc}", flush=True)
    signal.signal(signal.SIGTERM, _request_safe_stop)
    signal.signal(signal.SIGINT, _request_safe_stop)

    if cfg.resume:
        if not cfg.use_lora:
            raise ValueError("Instrumented resume currently requires use_lora=True")
        if cfg.resume_checkpoint_dir is None:
            cfg.resume_checkpoint_dir = Path(cfg.resum_vla_path)

    # Initialize wandb logging
    if distributed_state.is_main_process:
        wandb.init(project=cfg.wandb_project, name=f"ft+{run_id}", mode="offline")

    # Print detected constants
    print(
        "Detected constants:\n"
        f"\tNUM_ACTIONS_CHUNK: {NUM_ACTIONS_CHUNK}\n"
        f"\tACTION_DIM: {ACTION_DIM}\n"
        f"\tPROPRIO_DIM: {PROPRIO_DIM}\n"
        f"\tACTION_PROPRIO_NORMALIZATION_TYPE: {ACTION_PROPRIO_NORMALIZATION_TYPE}"
    )

    # Two options:
    # (1) Base model is on Hugging Face Hub
    #   - Then download it and record the path to the download directory
    # (2) Base model is stored locally
    #   - Then register model config in HF Auto Classes
    # In both cases, we want to check whether any changes have been made to
    # the `modeling_prismatic.py` file in this codebase; if so, we will copy
    # the file to the downloaded or locally stored checkpoint directory so
    # that the user's changes to the VLA class logic go into effect

    if model_is_on_hf_hub(cfg.config_file_path):
        # Download model directly from Hugging Face Hub
        vla_download_path = snapshot_download(repo_id=cfg.config_file_path)
        # Overwrite VLA path
        cfg.config_file_path = vla_download_path
    else:
        # Register OpenVLA model to HF Auto Classes (not needed if the model is on HF Hub)
        AutoConfig.register("openvla", OpenVLAConfig)
        AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
        AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
        AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)


    # Update config.json and sync model files
    if distributed_state.is_main_process:
        update_auto_map(cfg.config_file_path)
        check_model_logic_mismatch(cfg.config_file_path)

    # Wait for model files to be synced
    dist.barrier()

    # Load processor and VLA
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    processor = AutoProcessor.from_pretrained(cfg.config_file_path, trust_remote_code=True)

    if cfg.use_minivlm:
        hf_token = ''
        if 'prism-qwen25-extra-dinosiglip-224px-0_5b' in cfg.vlm_path:

            vlm = load(cfg.vlm_path, hf_token=hf_token, load_for_training=True)
        else:
            vlm = load_vla(
                cfg.vlm_path,
                hf_token=hf_token,
                load_for_training=True,
                )
        config = AutoConfig.from_pretrained("pretrained_models/configs/config.json")
        vla = AutoModelForVision2Seq.from_config(config, torch_dtype=torch.bfloat16).to(device_id)  # Create a new model with configuration, the parameters are randomly initialized
        # for name, param in model.named_parameters():
        #     print(f"{name}: {param.shape}")
        replace_map = [
            ("vision_backbone.dino_featurizer", "vision_backbone.featurizer"),
            ("vision_backbone.siglip_featurizer", "vision_backbone.fused_featurizer"),
            ("llm_backbone.llm", "language_model"),
            ("projector.projector.0", "projector.fc1"),
            ("projector.projector.2", "projector.fc2"),
            ("projector.projector.4", "projector.fc3"),
            ("gamma", "scale_factor"),
            ]

        def rename_state_dict_keys(state_dict, replace_map):
            new_state_dict = {}
            for k, v in state_dict.items():
                new_k = k
                for old, new in replace_map:
                    if old in new_k:
                        new_k = new_k.replace(old, new)
                new_state_dict[new_k] = v
            return new_state_dict

        old_state_dict = vlm.state_dict()
        RAW_STATE_DICT = rename_state_dict_keys(old_state_dict, replace_map)

        missing_keys, unexpected_keys = vla.load_state_dict(RAW_STATE_DICT, strict=False)
        transfer_audit = {
            "source": cfg.vlm_path,
            "missing_key_count": len(missing_keys),
            "missing_keys": list(missing_keys),
            "unexpected_key_count": len(unexpected_keys),
            "unexpected_keys": list(unexpected_keys),
            "note": "MiniVLM weights initialize the visual-language backbone; VLA action-query/action-head components are newly initialized by the official training code.",
        }
        if distributed_state.is_main_process:
            with open(run_dir / "model_transfer_audit.json", "w", encoding="utf-8") as f:
                json.dump(transfer_audit, f, indent=2)
        del old_state_dict

    else:
        RAW_STATE_DICT ={}
        vla = AutoModelForVision2Seq.from_pretrained(
            cfg.config_file_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=False,
            trust_remote_code=False,
            ).to(device_id)

    # Set number of images in VLA input
    vla.vision_backbone.set_num_images_in_input(cfg.num_images_in_input)

    # vla.set_version(cfg.version)

    if cfg.use_lora:
        lora_config = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha= 2 * cfg.lora_rank,
            lora_dropout=cfg.lora_dropout,
            target_modules="all-linear",
            init_lora_weights="gaussian",
        )
        if cfg.resume:
            adapter_dir = Path(cfg.resume_checkpoint_dir) / "lora_adapter"
            vla = PeftModel.from_pretrained(vla, str(adapter_dir), is_trainable=True)
            query_path = Path(cfg.resume_checkpoint_dir) / "action_queries.pt"
            query_weight = torch.load(query_path, map_location="cpu", weights_only=True)
            _action_queries_module(vla).action_queries.weight.data.copy_(query_weight.to(device=device_id, dtype=vla.dtype))
        else:
            vla = get_peft_model(vla, lora_config)
        for name, param in vla.named_parameters():
            if "action_queries" in name:
                param.requires_grad = True
        vla.print_trainable_parameters()

    else:
        for name, param in vla.named_parameters():
            if "action_queries" in name:
                param.requires_grad = True

    # FiLM setup
    if cfg.use_film:
        count_parameters(vla.vision_backbone, "vla.vision_backbone (original)")
        # Wrap vision backbone with FiLM wrapper
        # Important: For this, must specify `vla.model.vision_backbone` instead of just `vla.vision_backbone`, since the
        # latter would cause the new wrapped backbone to be saved as a new attribute of `vla` instead of overwriting the
        # original one (due to the LoRA wrapper)
        vla.model.vision_backbone = FiLMedPrismaticVisionBackbone(
            vision_backbone=vla.model.vision_backbone,
            llm_dim=vla.llm_dim,
        )
        count_parameters(vla.vision_backbone, "vla.vision_backbone (post-wrap)")
        if cfg.resume:
            state_dict = load_checkpoint("vision_backbone", str(cfg.resume_checkpoint_dir or cfg.config_file_path), cfg.resume_step)
            vla.model.vision_backbone.load_state_dict(state_dict)
        vla.model.vision_backbone = vla.model.vision_backbone.to(device_id)

    # Wrap VLA with DDP
    vla = wrap_ddp(vla, device_id, find_unused=True)

    # If applicable, instantiate proprio projector
    if cfg.use_proprio:
        proprio_projector = init_module(
            ProprioProjector,
            "proprio_projector",
            cfg,
            device_id,
            {"llm_dim": vla.module.llm_dim, "proprio_dim": PROPRIO_DIM},
            to_bf16=True,
        )

    # If applicable, instantiate continuous action head for L1 regression
    if cfg.use_l1_regression:
        action_head = init_module(
        L1RegressionActionHead,
        "action_head",
        cfg,
        device_id,
        {
            "input_dim": vla.module.llm_dim,
            "hidden_dim": vla.module.llm_dim,
            "action_dim": ACTION_DIM,
            "use_pro_version": cfg.use_pro_version,
            },
        to_bf16=True,
        )

    # Get number of vision patches
    NUM_PATCHES = vla.module.vision_backbone.get_num_patches() * vla.module.vision_backbone.get_num_images_in_input()
    # If we have proprio inputs, a single proprio embedding is appended to the end of the vision patch embeddings

    # Instantiate optimizer
    trainable_params = [param for param in vla.parameters() if param.requires_grad]
    if cfg.use_l1_regression:
        trainable_params += [param for param in action_head.parameters() if param.requires_grad]

    if cfg.use_proprio:
        trainable_params += [param for param in proprio_projector.parameters() if param.requires_grad]
    print(f"# total trainable params: {sum(p.numel() for p in trainable_params)}")
    optimizer = AdamW(trainable_params, lr=cfg.learning_rate)

    # Record original learning rate
    original_lr = optimizer.param_groups[0]["lr"]

    # Create learning rate scheduler
    # 1. MultiStepLR
    scheduler = MultiStepLR(
        optimizer,
        milestones=[cfg.num_steps_before_decay],  # Number of steps after which LR will change
        gamma=0.1,  # Multiplicative factor of learning rate decay
    )
    # 2. CosineAnnealingLR
    # scheduler = CosineAnnealingLR(
    #         optimizer,
    #         T_max=cfg.num_steps_before_decay,
    #         eta_min=0.0001,
    #         )

    resume_state_path = None
    if cfg.resume:
        resume_state_path = cfg.resume_state_path or Path(cfg.resume_checkpoint_dir) / "resume_state.pt"
        if not resume_state_path.is_file():
            raise FileNotFoundError(f"Resume state is missing: {resume_state_path}")
        print(f"Prepared optimizer/scheduler resume from {resume_state_path}", flush=True)

    # Create Action Tokenizer
    action_tokenizer = ActionTokenizer(processor.tokenizer)

    # Load Fine-tuning Dataset =>> note that we use an RLDS-formatted dataset following Open X-Embodiment by default.
    #   =>> If you want to use a non-RLDS dataset (e.g., a standard PyTorch Dataset) see the following commented block.
    #   =>> Note that our training code does not loop over epochs because the RLDS loader does this implicitly; if using
    #       your own Dataset, make sure to add the appropriate logic to the training loop!
    #
    # ---
    # from prismatic.vla.datasets import DummyDataset
    #
    # train_dataset = DummyDataset(
    #     action_tokenizer,
    #     processor.tokenizer,
    #     image_transform=processor.image_processor.apply_transform,
    #     prompt_builder_fn=PurePromptBuilder,
    # )
    # ---

    # We assume that the model takes as input one third-person camera image and 1 or 2 optional wrist camera image(s)
    use_wrist_image = cfg.num_images_in_input > 1

    # Create training and optional validation datasets
    batch_transform = RLDSBatchTransform(
        action_tokenizer,
        processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        prompt_builder_fn=PurePromptBuilder,
        use_wrist_image=use_wrist_image,
        use_proprio=cfg.use_proprio,
        use_minivlm=cfg.use_minivlm
        )
    train_dataset = RLDSDataset(
        cfg.data_root_dir,
        cfg.dataset_name,
        batch_transform,
        resize_resolution=tuple(vla.module.config.image_sizes),
        shuffle_buffer_size=cfg.shuffle_buffer_size,
        image_aug=cfg.image_aug,
    )
    if cfg.use_val_set:
        val_dataset = RLDSDataset(
            cfg.data_root_dir,
            cfg.dataset_name,
            batch_transform,
            resize_resolution=tuple(vla.module.config.image_sizes),
            shuffle_buffer_size=cfg.shuffle_buffer_size // 10,
            image_aug=cfg.image_aug,
            train=False,
        )

    # [Important] Save dataset statistics so that we can unnormalize actions during inference
    if distributed_state.is_main_process:
        save_dataset_statistics(train_dataset.dataset_statistics, run_dir)

    # Create collator and dataloader
    collator = PaddedCollatorForActionPrediction(
        processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right"
    )
    dataloader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        sampler=None,
        collate_fn=collator,
        num_workers=0,  # Important: Set to 0 if using RLDS, which uses its own parallelism
    )
    print('Len of dataloader: ', len(dataloader))
    if cfg.use_val_set:
        val_batch_size = cfg.batch_size
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=val_batch_size,
            sampler=None,
            collate_fn=collator,
            num_workers=0,  # Important: Set to 0 if using RLDS, which uses its own parallelism
        )

    resume_state = None
    global_step = 0
    if cfg.resume:
        resume_state = _restore_resume_state(resume_state_path, optimizer, scheduler)
        if os.environ.get("VLA_GOAL03_RESEED") != "1" or cfg.seed not in (123, 2027):
            raise RuntimeError("Goal 03 requires a preregistered continuation seed")
        if os.environ.get("VLA_GOAL03_RECONSTRUCT_RESUME") == "1":
            assert int(resume_state["global_step"]) == int(cfg.resume_step) == 5000
            print("Restoring 5k C2 with verified stream replay; overlap validation is mandatory.", flush=True)
        else:
            # Preserve optimizer and scheduler, then start a distinct training RNG stream.
            random.seed(cfg.seed)
            np.random.seed(cfg.seed)
            torch.manual_seed(cfg.seed)
            torch.cuda.manual_seed_all(cfg.seed)
            print("Second training seed applied after optimizer restoration:", cfg.seed, flush=True)
        global_step = int(resume_state["global_step"])
        if cfg.resume_step is not None and global_step != int(cfg.resume_step):
            raise ValueError(f"resume_step={cfg.resume_step} does not match saved global_step={global_step}")
        print(f"Restored optimizer state at global optimizer update {global_step}; RLDS sample position will restart.", flush=True)

    if os.environ.get("VLA_GOAL03_RECONSTRUCT_RESUME") == "1":
        saved = resume_state["optimizer"]
        restored = optimizer.state_dict()
        assert len(saved["param_groups"]) == len(restored["param_groups"])
        assert [g["params"] for g in saved["param_groups"]] == [g["params"] for g in restored["param_groups"]]
        assert saved["state"].keys() == restored["state"].keys()
        tensors = 0
        for key, state in saved["state"].items():
            actual = restored["state"][key]
            assert state.keys() == actual.keys()
            for field, expected in state.items():
                value = actual[field]
                if torch.is_tensor(expected):
                    assert torch.is_tensor(value) and expected.dtype == value.dtype and expected.shape == value.shape
                    assert torch.equal(expected, value.detach().cpu()), (key, field)
                    tensors += 1
                else:
                    assert expected == value, (key, field)
        with (run_dir / "optimizer_restore_validation.json").open("x", encoding="utf8") as f:
            json.dump({"status":"PASS","parameter_states":len(saved["state"]),"equal_tensors":tensors,
                       "parameter_order":"identical serialized group indices"},f,indent=2)
        del restored, saved

    trainable_modules = [("vla", vla.module)]
    if cfg.use_l1_regression:
        trainable_modules.append(("action_head", action_head))
    if cfg.use_proprio:
        trainable_modules.append(("proprio_projector", proprio_projector))
    trainable_modules = [(name, module) for name, module in trainable_modules if module is not None]
    fingerprint_before = _trainable_fingerprint(trainable_modules)
    if cfg.resume and fingerprint_before != os.environ["VLA_EXPECTED_FINGERPRINT"]:
        raise RuntimeError(f"Resume fingerprint mismatch: {fingerprint_before}")
    fingerprint_path = run_dir / "trainable_parameter_fingerprints.json"
    fingerprint_info = {
        "seed": cfg.seed,
        "global_step_at_start": global_step,
        "fingerprint_before": fingerprint_before,
        "trainable_parameter_count": sum(p.numel() for _, m in trainable_modules for p in m.parameters() if p.requires_grad),
    }
    if distributed_state.is_main_process:
        with open(fingerprint_path.with_suffix(".jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "start", **fingerprint_info}) + "\n")
    if not cfg.resume:
        _save_training_start_snapshot(
            run_dir=run_dir,
            cfg=cfg,
            vla=vla,
            processor=processor,
            action_head=action_head,
            proprio_projector=proprio_projector if cfg.use_proprio else None,
            train_dataset=train_dataset,
            distributed_state=distributed_state,
            trainable_fingerprint=fingerprint_before,
        )
        dist.barrier()

    # Deque to store recent train metrics (used for computing smoothened metrics for gradient accumulation)
    recent_metrics = {
        "loss_value": deque(maxlen=cfg.grad_accumulation_steps),
        "curr_action_accuracy": deque(maxlen=cfg.grad_accumulation_steps),
        "curr_action_l1_loss": deque(maxlen=cfg.grad_accumulation_steps),
        "next_actions_accuracy": deque(maxlen=cfg.grad_accumulation_steps),
        "next_actions_l1_loss": deque(maxlen=cfg.grad_accumulation_steps),
    }

    # Count, log, and checkpoint actual optimizer updates, never micro-batches.
    updates_path = run_dir / "training_updates.jsonl"
    checkpoint_index_path = run_dir / "checkpoint_index.jsonl"
    accumulated_loss = 0.0
    accumulated_metrics = []
    last_grad_norm = float("nan")
    last_loss = float("nan")
    training_started = time.time()
    exact_replay = os.environ.get("VLA_GOAL03_RECONSTRUCT_RESUME") == "1"
    overlap = {}
    if exact_replay:
        assert global_step == 5000 and cfg.batch_size == 4 and cfg.grad_accumulation_steps == 4
        with open(os.environ["VLA_REPLAY_UPDATES"], encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if 5001 <= row["optimizer_update"] <= 5929:
                    overlap[row["optimizer_update"]] = row
        assert set(overlap) == set(range(5001, 5930))
    with tqdm.tqdm(total=cfg.max_steps, initial=global_step, leave=True) as progress:
        vla.train()
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, batch in enumerate(dataloader):
            if exact_replay and batch_idx < 8000:
                continue
            if exact_replay and batch_idx == 8000:
                # The iterator may consume Torch RNG on construction.
                random.setstate(resume_state["python_rng"])
                np.random.set_state(resume_state["numpy_rng"])
                torch.set_rng_state(resume_state["torch_rng"])
                torch.cuda.set_rng_state_all(resume_state["cuda_rng"])
                import hashlib
                original = {}
                with open(os.environ["VLA_REPLAY_AUDIT"], encoding="utf-8") as f:
                    for line in f:
                        r = json.loads(line)
                        if r["sample_index"] < 400 or 31984 <= r["sample_index"] < 32000:
                            original[r["sample_index"]] = r
                with open(os.environ["VLA_SAMPLE_CHECKPOINT_LOG"], encoding="utf-8") as f:
                    replay = {r["sample_index"]: r for r in map(json.loads, f)
                              if r["sample_index"] < 400 or 31984 <= r["sample_index"] < 32000}
                assert len(original) == len(replay) == 416
                diff = [i for i in original if original[i]["sample_sha256"] != replay[i]["sample_sha256"]]
                images = [i for i in original if original[i]["image_sha256"] != replay[i]["image_sha256"]]
                with (run_dir / "replay_stream_validation.json").open("x", encoding="utf-8") as f:
                    json.dump({"checked":416, "sample_mismatches":diff, "image_mismatches":images,
                               "note":"Image differences before the restored boundary do not change the loaded state; subsequent losses and gradients must match."},f,indent=2)
                    f.write("\n"); f.flush(); os.fsync(f.fileno())
                assert not diff, ("C2 sample stream mismatch", diff[:10])
                assert not any(i >= 31984 for i in images), ("C2 boundary image mismatch", images)
            if global_step >= cfg.max_steps:
                break
            if batch_idx % (cfg.grad_accumulation_steps * 5) == 0 and not _STOP_REQUESTED:
                try:
                    output = subprocess.check_output(
                        ["nvidia-smi", "-i", os.environ["VLA_PHYSICAL_GPU"],
                         "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                        text=True, timeout=5)
                    pids = [int(x.strip()) for x in output.splitlines() if x.strip().isdigit()]
                    foreign = [pid for pid in pids if pid != os.getpid()]
                    if foreign:
                        _request_safe_stop(f"foreign GPU process(es) {foreign}", None)
                except Exception as exc:
                    _request_safe_stop(f"GPU monitor failed: {exc!r}", None)
            compute_diffusion_l1 = (cfg.use_l1_regression and batch_idx % cfg.diffusion_sample_freq == 0) or (cfg.use_diffusion and batch_idx % cfg.diffusion_sample_freq == 0)
            loss, metrics = run_forward_pass(
                vla=vla,
                action_head=action_head,
                proprio_projector=proprio_projector if cfg.use_proprio else None,
                batch=batch,
                action_tokenizer=action_tokenizer,
                device_id=device_id,
                use_l1_regression=cfg.use_l1_regression,
                use_proprio=cfg.use_proprio,
                use_film=cfg.use_film,
                num_patches=NUM_PATCHES,
                compute_diffusion_l1=compute_diffusion_l1,
                use_pro_version=cfg.use_pro_version,
                cfg=cfg,
            )
            if not bool(torch.isfinite(loss.detach()).all().item()):
                raise FloatingPointError(f"Non-finite training loss at batch {batch_idx}, optimizer update {global_step}")
            accumulated_loss += float(loss.detach().float().item()) / cfg.grad_accumulation_steps
            accumulated_metrics.append(metrics)
            (loss / cfg.grad_accumulation_steps).backward()

            if (batch_idx + 1) % cfg.grad_accumulation_steps != 0:
                continue

            grad_sq = torch.zeros((), device=f"cuda:{device_id}", dtype=torch.float32)
            finite_grads = True
            grad_elements = 0
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    if parameter.grad is not None:
                        grad = parameter.grad.detach().float()
                        finite_grads = finite_grads and bool(torch.isfinite(grad).all().item())
                        grad_sq += torch.sum(grad * grad)
                        grad_elements += grad.numel()
            if not finite_grads:
                raise FloatingPointError(f"Non-finite gradient at batch {batch_idx}, optimizer update {global_step}")
            last_grad_norm = float(torch.sqrt(grad_sq).item())
            last_loss = float(accumulated_loss)

            next_step = global_step + 1
            if cfg.lr_warmup_steps > 0 and next_step <= cfg.lr_warmup_steps:
                current_lr = original_lr * (0.1 + 0.9 * min(next_step / cfg.lr_warmup_steps, 1.0))
                for param_group in optimizer.param_groups:
                    param_group["lr"] = current_lr

            if exact_replay and next_step in overlap:
                ref = overlap[next_step]
                lr = float(optimizer.param_groups[0]["lr"])
                loss_ok = abs(last_loss - ref["loss"]) <= 1e-6
                grad_ok = abs(last_grad_norm - ref["grad_l2_norm"]) <= max(1e-7, 1e-4 * abs(ref["grad_l2_norm"]))
                ok = loss_ok and grad_ok and grad_elements == ref["grad_element_count"] and abs(lr - ref["learning_rate"]) <= 1e-12
                check = {"update": next_step, "loss": last_loss, "reference_loss": ref["loss"],
                         "grad_l2_norm":last_grad_norm, "reference_grad_l2_norm":ref["grad_l2_norm"],
                         "gradient_elements":grad_elements, "learning_rate":lr, "pass":ok}
                with (run_dir / "replay_loss_checks.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(check, allow_nan=False) + "\n"); f.flush(); os.fsync(f.fileno())
                # GPU execution is not bitwise deterministic. The first update
                # validates the restored boundary; later overlap is diagnostic.
                if next_step == 5001 and not ok:
                    raise RuntimeError(f"C2 restored boundary mismatch: {check}")
                if next_step == 5929:
                    with (run_dir / "replay_validation.json").open("x", encoding="utf-8") as f:
                        with (run_dir / "replay_loss_checks.jsonl").open(encoding="utf8") as checks:
                            observed = [json.loads(line) for line in checks]
                        assert len(observed) == 929 and observed[0]["pass"]
                        json.dump({"status":"BOUNDARY_PASS", "overlap_updates":len(observed),
                                   "numerically_matching_updates":sum(x["pass"] for x in observed),
                                   "bitwise_replay_claim":False,
                                   "loss_absolute_tolerance":1e-6, "gradient_relative_tolerance":1e-4,
                                   "gradient_absolute_tolerance":1e-7, "reference":os.environ["VLA_REPLAY_UPDATES"],
                                   "note":"Restored optimizer, model fingerprint and boundary samples verified; later overlap is diagnostic."}, f, indent=2)
                        f.write("\n"); f.flush(); os.fsync(f.fileno())
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step = next_step
            progress.update(1)
            elapsed = time.time() - training_started
            record = {
                "optimizer_update": global_step,
                "micro_batches_in_update": cfg.grad_accumulation_steps,
                "loss": last_loss,
                "action_loss": last_loss,
                "grad_l2_norm": last_grad_norm,
                "action_metrics": {k: sum(m[k] for m in accumulated_metrics) / len(accumulated_metrics) for k in ("curr_action_l1_loss", "next_actions_l1_loss")},
                "cumulative_samples_this_run": (global_step - 3000) * cfg.batch_size * cfg.grad_accumulation_steps,
                "grad_element_count": grad_elements,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "elapsed_seconds": elapsed,
                "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device_id)),
                "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device_id)),
            }
            if distributed_state.is_main_process:
                with open(updates_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, allow_nan=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            if global_step % cfg.wandb_log_freq == 0 and distributed_state.is_main_process:
                wandb.log({"VLA Train/Loss": last_loss, "VLA Train/Gradient L2": last_grad_norm,
                           "VLA Train/Learning Rate": record["learning_rate"]}, step=global_step)
            progress.set_postfix(loss=f"{last_loss:.5f}", grad=f"{last_grad_norm:.3f}", lr=f"{record['learning_rate']:.2e}")

            should_stop = _STOP_REQUESTED
            checkpoint_steps = {int(x) for x in os.environ["VLA_CHECKPOINT_STEPS"].split(",") if x}
            if global_step in checkpoint_steps and distributed_state.is_main_process:
                from goal03_augmentation import rng_digest
                with (run_dir / "rng_checkpoint_audit.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"optimizer_update": global_step, "rng_sha256": rng_digest()}) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            should_save = should_stop or (os.environ.get("VLA_SMOKE_ONLY") != "1" and (global_step in checkpoint_steps or global_step >= cfg.max_steps))
            if should_save:
                previous_merge_flag = cfg.merge_lora_during_training
                cfg.merge_lora_during_training = bool(previous_merge_flag and cfg.use_lora and global_step >= cfg.max_steps)
                checkpoint_dir = run_dir if cfg.save_latest_checkpoint_only else Path(str(run_dir) + f"--{global_step}_chkpt")
                if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
                    raise FileExistsError(f"Refusing to overwrite existing checkpoint: {checkpoint_dir}")
                if os.environ.get("VLA_DELTA_BASE_MANIFEST"):
                    from checkpoint_delta import Stage
                    checkpoint_stage = Stage(checkpoint_dir, global_step)
                else:
                    checkpoint_stage = nullcontext()
                with checkpoint_stage:
                    save_training_checkpoint(
                        cfg=cfg,
                        run_dir=run_dir,
                        log_step=global_step,
                        vla=vla,
                        processor=processor,
                        proprio_projector=proprio_projector if cfg.use_proprio else None,
                        noisy_action_projector=None,
                        action_head=action_head,
                        train_dataset=train_dataset,
                        distributed_state=distributed_state,
                        new_state_dict=RAW_STATE_DICT,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        global_step=global_step,
                        loss_value=last_loss,
                        grad_norm=last_grad_norm,
                    )
                cfg.merge_lora_during_training = previous_merge_flag
                if distributed_state.is_main_process:
                    with open(checkpoint_index_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"optimizer_update": global_step, "path": str(checkpoint_dir),
                                            "merged_full_model": bool(previous_merge_flag and global_step >= cfg.max_steps),
                                            "loss": last_loss, "grad_l2_norm": last_grad_norm, "trainable_fingerprint": _trainable_fingerprint(trainable_modules)}) + "\n")
                print(f"Saved checkpoint at optimizer update {global_step}: {checkpoint_dir}", flush=True)

            accumulated_loss = 0.0
            accumulated_metrics.clear()
            if global_step >= cfg.max_steps:
                print(f"Target optimizer update {cfg.max_steps} reached.", flush=True)
                break
            if should_stop:
                print(f"Safe stop completed at optimizer update {global_step}.", flush=True)
                break

    fingerprint_after = _trainable_fingerprint(trainable_modules)
    fingerprint_info = {
        "event": "stop",
        "global_step": global_step,
        "fingerprint_after": fingerprint_after,
        "changed": fingerprint_after != fingerprint_before,
        "elapsed_seconds": time.time() - training_started,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device_id)),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device_id)),
    }
    if distributed_state.is_main_process:
        with open(fingerprint_path.with_suffix(".jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(fingerprint_info) + "\n")
    if global_step < cfg.max_steps and not _STOP_REQUESTED:
        raise RuntimeError(f"Training data stream ended at optimizer update {global_step}, target was {cfg.max_steps}")


if __name__ == "__main__":
    from goal03_augmentation import install
    install(os.environ["VLA_AUG_MODE"])
    with Path(os.environ["VLA_WORKER_PID_PATH"]).open("x") as f:
        f.write(str(os.getpid()) + "\n")
    finetune()
