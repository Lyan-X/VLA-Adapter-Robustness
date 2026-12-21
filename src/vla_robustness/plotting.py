"""Publication figures derived from the released result tables."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "vla-adapter-robustness"
import matplotlib.pyplot as plt
import numpy as np

COLORS={"C0":"#567394","C1":"#087e85","G":"#ad671e","C2":"#824c99"}


def finish(fig, path):
    fig.savefig(path, format="svg", bbox_inches="tight", metadata={"Date":None})
    plt.close(fig)
    path.write_bytes(bytes([10]).join(line.rstrip(bytes([32, 9])) for line in path.read_bytes().splitlines()) + bytes([10]))


def training(root, out):
    with (root/"results/summary/training_dynamics.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    fig,ax=plt.subplots(figsize=(8.4,4.4))
    for split,color in (("Spatial-Dev",COLORS["C0"]),("Plus-Dev",COLORS["C1"])):
        pts=sorted((int(r["step"]),100*int(r["successes"])/int(r["n"])) for r in rows if r["split"]==split)
        x,y=zip(*pts);ax.plot(x,y,"o-",color=color,label=split,linewidth=2)
        for a,b in pts:ax.annotate(f"{b:.0f}",(a,b),xytext=(0,7 if split=="Spatial-Dev" else -15),
                                    textcoords="offset points",ha="center",fontsize=9,color=color)
    ax.set(xlabel="Optimizer updates",ylabel="Success (%)",ylim=(40,105),
           title="Historical development trajectory · 100 episodes per point")
    ax.set_xticks([1000,3000,5000,8000,10000],["1k","3k","5k","8k","10k"])
    ax.grid(alpha=.22);ax.legend(loc="lower right");finish(fig,out/"figure03_training.svg")


def cross(rates, out):
    d={(r["seed"],r["branch"],r["split"]):r for r in rates if r["step"]==10000}
    branches=[("s0","C0"),("s0","C1"),("s0","C2"),("s1","C0"),("s1","C1"),("s1","G"),("s1","C2")]
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),sharey=True)
    for ax,split in zip(axes,("Spatial-Final","Plus-Final")):
        for i,(seed,branch) in enumerate(branches):
            row=d[(seed,branch,split)];v=100*row["rate"]
            ax.barh(i,v,color=COLORS[branch],height=.64)
            ax.text(v+1,i,f"{v:.1f}%",va="center",fontsize=9)
        ax.set(xlim=(0,112),title=split,xlabel="Success (%)")
        ax.set_yticks(range(len(branches)),[s.upper()+" "+b for s,b in branches])
        ax.grid(axis="x",alpha=.16);ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.suptitle("10k checkpoints · Spatial n=400, Plus n=300 per branch")
    fig.tight_layout();finish(fig,out/"figure06_cross_seed.svg")


def effects(rows,out):
    keys=["s0_10k_C1_minus_C0_Plus-Final","s1_10000_C1_minus_C0_Plus-Final",
          "s0_10k_C1_minus_C2_Plus-Final","s1_10k_C1_minus_C2"]
    by={r["label"]:r for r in rows}
    fig,ax=plt.subplots(figsize=(8.5,4.2))
    for i,k in enumerate(keys):
        r=by[k];v=r["delta_pp"];lo,hi=r["task_cluster_ci_pp"]
        ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt="o",color=COLORS["C1"],capsize=4,linewidth=2)
        ax.annotate(f"{v:+.2f}",(hi,i),xytext=(6,0),textcoords="offset points",va="center")
    ax.axvline(0,color="#596979",linewidth=1,linestyle="--")
    ax.set_yticks(range(4),["S0 C1 − C0","S1 C1 − C0","S0 C1 − C2","S1 C1 − C2"])
    ax.invert_yaxis();ax.set(xlabel="Difference in success (percentage points)",
        title="Plus-Final paired effects · 95% task cluster bootstrap")
    ax.grid(axis="x",alpha=.22);fig.tight_layout();finish(fig,out/"figure07_effects.svg")


def loss(root,out):
    with (root/"results/summary/goal02_training_loss.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    fig,ax=plt.subplots(figsize=(8.4,4.4))
    for branch in ("C0","C1","C2"):
        pts=[(int(r["step"]),float(r["loss"])) for r in rows if r["branch"]==branch]
        x,y=np.asarray(pts).T
        window=100
        smooth=np.convolve(y,np.ones(window)/window,mode="valid")
        ax.plot(x[window-1:],smooth,color=COLORS[branch],label=branch,linewidth=1.5)
    ax.set(xlabel="Optimizer updates",ylabel="L1 loss",title="Goal 02 · 100-update moving average")
    ax.grid(alpha=.22);ax.legend();fig.tight_layout();finish(fig,out/"figure09_loss.svg")
