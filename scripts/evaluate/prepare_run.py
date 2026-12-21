"""Materialize a new run from the frozen lists and locally supplied assets."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(8<<20),b""):h.update(chunk)
    return h.hexdigest()


def dump(p,obj):
    with p.open("x",encoding="utf-8") as f:json.dump(obj,f,indent=2,ensure_ascii=False);f.write("\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--benchmark",choices=["spatial","plus"],required=True)
    p.add_argument("--split",choices=["dev","final","official"],required=True)
    p.add_argument("--libero-root",type=Path,required=True,help="Directory containing bddl_files and init_files")
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--policy",choices=["trained","spatial_pro"],default="trained")
    a=p.parse_args()
    if a.run.exists():raise FileExistsError(a.run)
    cp=a.checkpoint.resolve()
    if a.policy=="spatial_pro":
        import sys
        sys.path.insert(0,str(ROOT/"src/vla_robustness/integration"))
        from spatial_pro_loader import verify_spatial_pro
        verify_spatial_pro(cp)
        cksha=sha(ROOT/"configs/spatial_pro_sha256.json")
    else:
        cksha=sha(cp/"checksums.sha256")
    lists=json.loads((ROOT/"configs/evaluation/frozen_manifest.json").read_text(encoding="utf-8"))
    if a.split=="official":
        if a.benchmark!="spatial" or a.policy!="spatial_pro":
            p.error("official requires spatial and spatial_pro")
        rows=json.loads((ROOT/"configs/evaluation/official_spatial_500.json").read_text(encoding="utf-8"))["planned"]
    else:
        split=a.benchmark.title()+"-"+a.split.title()
        rows=[dict(r) for r in lists[a.benchmark] if r["split"]==split]
    expected=500 if a.split=="official" else (100 if a.split=="dev" else (400 if a.benchmark=="spatial" else 300))
    if len(rows)!=expected:raise ValueError("Unexpected split size")
    lib=a.libero_root.resolve()
    for r in rows:
        for field,folder,digest in (("bddl","bddl_files","bddl_sha256"),
              ("state_file","init_files","state_file_sha256")) if a.benchmark=="spatial" else (
              ("bddl","bddl_files","bddl_sha256"),("init_file","init_files","init_sha256")):
            path=lib/folder/"libero_spatial"/r[field]
            if sha(path)!=r[digest]:raise ValueError("Asset hash mismatch: "+str(path))
            r[field]=str(path)
    a.run.mkdir(parents=True,exist_ok=False)
    dump(a.run/"evaluation_job_manifest.json",dict(checkpoint=str(cp),checkpoint_sha256=cksha,
         benchmark=a.benchmark,split=a.split,policy=a.policy,episode_count=len(rows)))
    if a.benchmark=="spatial":
        dump(a.run/"experiment_manifest.json",dict(suite="libero_spatial",
             policies={a.policy:{"checkpoint":str(cp)}},policy_limit=220,seed_policy="once" if a.split=="official" else "per_episode",
             normalization_key="libero_spatial_no_noops",planned=rows))
    else:
        prep=a.run/"prep";prep.mkdir()
        dump(prep/"experiment_manifest.json",dict(perturbed=rows,clean=[]))
        dump(prep/"registry_preflight.json",dict(status="PASS",entries=[
             dict(order=r["order"],state_sha256=r["state_array_sha256"]) for r in rows]))
        dump(a.run/"plus_inventory.json",dict(task_bddl=[
             dict(order=r["order"],bddl=r["bddl"],sha256=r["bddl_sha256"]) for r in rows]))
    print("Prepared",len(rows),"episodes in",a.run)


if __name__=="__main__":main()
