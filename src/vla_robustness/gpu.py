"""Read-only GPU preflight for explicit, single-device launch requests."""
import csv
import io
import re
import subprocess


def query(args):
    result=subprocess.run(["nvidia-smi",*args],capture_output=True,text=True,check=True,timeout=15)
    return list(csv.reader(io.StringIO(result.stdout.strip()))) if result.stdout.strip() else []


def snapshot(index):
    rows=query(["-i",str(index),"--query-gpu=index,uuid,name,pci.bus_id,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits"])
    if len(rows)!=1:raise RuntimeError("Expected one GPU")
    i,uuid,name,pci,used,util=[x.strip() for x in rows[0]]
    m=re.fullmatch(r"[0-9a-fA-F]+:([0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7])",pci)
    if not m:raise RuntimeError("Unrecognized PCI identity")
    processes=query(["-i",uuid,"--query-compute-apps=pid","--format=csv,noheader,nounits"])
    if "4090" not in name or int(used)>128 or int(util)!=0 or processes:
        raise RuntimeError("GPU is not an idle RTX 4090")
    return dict(index=int(i),uuid=uuid,name=name,canonical_pci="0000:"+m.group(1).lower(),
                cuda_visible_devices=uuid,memory_used_mib=int(used),utilization_percent=int(util))
