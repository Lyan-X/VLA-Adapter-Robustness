"""Prepare an explicit continuation command; execute only with --execute."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from vla_robustness.gpu import snapshot


def main():
    p=argparse.ArgumentParser()
    for key in ("run","upstream","base-model","model-config","rlds-root","checkpoint"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--branch",choices=["C0","C1","G","C2"],required=True)
    p.add_argument("--seed",type=int,choices=[20261217,123],required=True)
    p.add_argument("--resume-state",type=Path,help="Defaults to CHECKPOINT/resume_state.pt")
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args();code=ROOT/"src/vla_robustness/integration";run=a.run.resolve()
    recipe=json.loads((ROOT/"configs/training/continuation.json").read_text(encoding="utf-8"))
    s0=a.seed==recipe["seeds"]["s0"]
    if a.branch not in recipe["s0_branches" if s0 else "s1_branches"]:
        p.error("Branch is not part of the selected historical seed")
    resume=(a.resume_state or a.checkpoint/"resume_state.pt").resolve()
    cmd=[sys.executable,"-m","torch.distributed.run","--standalone","--nnodes=1","--nproc-per-node=1",
         str(code/("finetune_goal02.py" if s0 else "finetune_goal03.py")),"--config_file_path",str(a.model_config.resolve()),
         "--vlm_path",str(a.base_model.resolve()),"--use_minivlm","True",
         "--data_root_dir",str(a.rlds_root.resolve()),"--dataset_name",recipe["dataset"],
         "--run_root_dir",str(run/"outputs"),"--use_film","False","--num_images_in_input","2",
         "--use_proprio","True","--use_lora","True","--lora_rank",str(recipe["lora_rank"]),"--lora_dropout",str(recipe["lora_dropout"]),
         "--use_fz","False","--use_l1_regression","True","--use_diffusion","False",
         "--use_pro_version","True","--image_aug","True","--batch_size",str(recipe["batch_size"]),
         "--grad_accumulation_steps",str(recipe["gradient_accumulation"]),"--learning_rate",str(recipe["learning_rate"]),"--num_steps_before_decay",str(recipe["lr_milestone"]),
         "--max_steps",str(recipe["target_step"]),"--save_freq",str(recipe["target_step"]),"--save_latest_checkpoint_only","False",
         "--merge_lora_during_training","False","--use_val_set","False","--shuffle_buffer_size",str(recipe["shuffle_buffer"]),
         "--resume","True","--resume_step",str(recipe["start_step"]),"--resume_checkpoint_dir",str(a.checkpoint.resolve()),
         "--resume_state_path",str(resume),
         "--run_id_override",f"continuation_{a.branch}_{a.seed}","--wandb_project","vla_adapter",
         "--wandb_log_freq","10","--seed",str(a.seed)]
    if not a.execute:
        print(json.dumps(cmd,indent=2));return
    if run.exists():raise FileExistsError(run)
    for f in (a.base_model,a.model_config,a.rlds_root,a.upstream,resume):
        if not f.exists():raise FileNotFoundError(f)
    selected=snapshot(a.gpu)
    run.mkdir(parents=True)
    for d in ("outputs","cache","temp"): (run/d).mkdir()
    env=os.environ.copy()
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=selected["cuda_visible_devices"],
        VLA_PHYSICAL_GPU=str(a.gpu),VLA_AUG_MODE=a.branch,VLA_GOAL03_RESEED="1",
        VLA_EXPECTED_FINGERPRINT="11a4c167e76046d1161f529a536729c363bce0ad8eaab614c88f4bb442ceb28e",
        VLA_WORKER_PID_PATH=str(run/"worker.pid"),VLA_CHECKPOINT_STEPS=",".join(map(str,recipe["checkpoints"])),
        VLA_SAMPLE_ORDER_LOG=str(run/"sample_order.jsonl"),VLA_SMOKE_ONLY="0",
        TMPDIR=str(run/"temp"),TMP=str(run/"temp"),TEMP=str(run/"temp"),
        HF_HOME=str(run/"cache/hf"),TORCH_HOME=str(run/"cache/torch"),CUDA_CACHE_PATH=str(run/"cache/cuda"),
        XDG_CACHE_HOME=str(run/"cache/xdg"),MPLCONFIGDIR=str(run/"cache/mpl"),
        HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_DATASETS_OFFLINE="1",WANDB_MODE="disabled",
        PYTHONDONTWRITEBYTECODE="1",PYTHONHASHSEED="7",
        PYTHONPATH=os.pathsep.join(map(str,[code,a.upstream.resolve()])))
    with (run/"launch.json").open("x",encoding="utf-8") as f:
        json.dump(dict(command=cmd,gpu=selected,branch=a.branch,seed=a.seed),f,indent=2)
    with (run/"training.log").open("x",encoding="utf-8") as log:
        proc=subprocess.Popen(cmd,cwd=a.upstream.resolve(),env=env,stdout=log,stderr=subprocess.STDOUT)
        (run/"launcher.pid").write_text(str(proc.pid)+"\n",encoding="utf-8")
        status=proc.wait()
    (run/"exit.json").write_text(json.dumps({"exit_code":status})+"\n",encoding="utf-8")
    raise SystemExit(status)


if __name__=="__main__":main()
