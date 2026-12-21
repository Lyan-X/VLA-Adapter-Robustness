"""Launch one prepared evaluation only after an explicit execution request."""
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
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--minivlm",type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--egl",type=int,required=True)
    p.add_argument("--libero-config",type=Path,required=True)
    p.add_argument("--plus-overlay",type=Path)
    p.add_argument("--plus-source",type=Path)
    p.add_argument("--launch",type=int,default=1)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args();run=a.run.resolve()
    job=json.loads((run/"evaluation_job_manifest.json").read_text(encoding="utf-8"))
    policy=job.get("policy","trained")
    code=ROOT/"src/vla_robustness/integration"
    if job["benchmark"]=="plus":
        if not a.plus_overlay or not a.plus_source:p.error("--plus-overlay and --plus-source are required")
        cmd=[sys.executable,str(code/"run_plus_goal02_overlay.py"),"--run",str(run),
             "--prep",str(run/"prep"),"--policy",policy,"--condition","perturbed",
             "--launch",str(a.launch),"--source",str(a.upstream.resolve()),
             "--minivlm",str(a.minivlm.resolve()),"--trained",job["checkpoint"],
             "--spatial-pro",job["checkpoint"]]
    else:
        cmd=[sys.executable,str(code/"run_spatial_goal02.py"),"--run",str(run),"--policy",policy,
             "--launch",str(a.launch),"--source-root",str(a.upstream.resolve()),"--minivlm",str(a.minivlm.resolve())]
    if not a.execute:
        print(json.dumps(cmd,indent=2));return
    selected=snapshot(a.gpu)
    snap=f"gpu_snapshot_{a.launch:03d}.json"
    with (run/snap).open("x",encoding="utf-8") as f:json.dump({"selected":selected},f,indent=2)
    env=os.environ.copy()
    cache=run/"cache";cache.mkdir(exist_ok=True)
    temp=run/"temp";temp.mkdir(exist_ok=True)
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=selected["cuda_visible_devices"],
       MUJOCO_EGL_DEVICE_ID=str(a.egl),MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",
       GPU_SNAPSHOT_FILE=snap,VLA_MODEL_KIND="M0" if policy=="spatial_pro" else "trained",LIBERO_CONFIG_PATH=str(a.libero_config.resolve()),
       TMPDIR=str(temp),TMP=str(temp),TEMP=str(temp),HF_HOME=str(cache/"hf"),TORCH_HOME=str(cache/"torch"),
       CUDA_CACHE_PATH=str(cache/"cuda"),XDG_CACHE_HOME=str(cache/"xdg"),MPLCONFIGDIR=str(cache/"mpl"),
       HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_DATASETS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1",
       PYTHONPATH=os.pathsep.join(map(str,[code,a.upstream.resolve()])))
    if job["benchmark"]=="plus":
        env["VLA_PLUS_OVERLAY"]=str(a.plus_overlay.resolve())
        env["VLA_PLUS_INVENTORY"]=str(run/"plus_inventory.json")
        env["PYTHONPATH"]=os.pathsep.join(map(str,[a.plus_source.resolve(),code,a.upstream.resolve()]))
    with (run/f"launch_{a.launch:03d}.log").open("x",encoding="utf-8") as log:
        proc=subprocess.Popen(cmd,cwd=a.upstream.resolve(),env=env,stdout=log,stderr=subprocess.STDOUT)
        (run/f"launcher_{a.launch:03d}.pid").write_text(str(proc.pid)+"\n",encoding="utf-8")
        status=proc.wait()
    (run/f"exit_{a.launch:03d}.json").write_text(json.dumps({"exit_code":status})+"\n",encoding="utf-8")
    raise SystemExit(status)


if __name__=="__main__":main()
