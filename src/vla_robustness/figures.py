"""Dependency-light SVG figures generated from frozen outcomes."""
import csv
import html
from pathlib import Path

BG, INK, MUTED = "#f7fafc", "#13283e", "#506477"
COLORS = {"C0":"#567394", "C1":"#087e85", "G":"#ad671e", "C2":"#824c99"}


def text(x, y, s, size=19, color=INK, weight=400, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{html.escape(str(s))}</text>')


def rect(x,y,w,h,c,rx=8):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{c}"/>'


def line(x,y,xx,yy,c="#c8d3dc",w=2):
    return f'<path d="M{x} {y} L{xx} {yy}" stroke="{c}" stroke-width="{w}" fill="none"/>'


def save(path, title, subtitle, body, h=540):
    svg=(f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{h}" '
         f'viewBox="0 0 1000 {h}" role="img"><title>{html.escape(title)}</title>'
         '<g font-family="Arial, Helvetica, sans-serif">'+rect(0,0,1000,h,BG,0)+
         text(36,48,title,27,INK,700)+text(36,78,subtitle,15,MUTED)+body+'</g></svg>\n')
    path.write_text(svg, encoding="utf-8")


def box(x,y,w,h,headline,detail):
    return rect(x,y,w,h,"#e2edf2")+text(x+12,y+27,headline,18,INK,700)+text(x+12,y+50,detail,13,MUTED)


def architecture(path):
    def arrow(points):
        return (f'<polyline points="{points}" fill="none" stroke="#087e85" stroke-width="3" '
                'stroke-linejoin="round" marker-end="url(#arrow)"/>')
    b='<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 Z" fill="#087e85"/></marker></defs>'
    b+=box(36,120,203,64,"Two RGB views","2 × 224² after transform")
    b+=box(36,210,203,64,"Instruction","Qwen token IDs")
    b+=box(36,300,203,64,"Action queries","64 × 896")
    b+=box(36,390,203,64,"Robot state","8 values")
    b+=box(300,120,210,64,"DINO + SigLIP","Project visual patches")
    b+=box(300,225,210,115,"Qwen 2.5","24 layers · width 896")
    b+=text(312,309,"Layer states for head",13,MUTED)
    b+=box(300,390,210,64,"Proprio projector","8 → 896")
    b+=box(645,192,315,132,"Pro action head","24 residual blocks")
    b+=text(657,270,"Self + adapter + gated task scores",14,MUTED)
    b+=text(657,296,"Joint softmax and regression",14,MUTED)
    b+=box(645,388,315,66,"Actions","8 × 7 continuous values")
    for points in ("239,152 300,152","405,184 405,225","239,242 300,252",
                   "239,332 300,305","510,279 645,249","239,422 300,422",
                   "510,422 590,422 590,303 645,303","802,324 802,388"):
        b+=arrow(points)
    b+=text(36,510,"The task slice uses the first 512 sequence positions; proprioception enters the head separately.",16,MUTED)
    save(path,"Figure 1  ·  Model data flow",
         "Audited Spatial-Pro configuration · batch dimension omitted · arrows indicate data flow.",b,550)


def flow(path):
    labels=[("RLDS","RGB · state · action"),("Transform","normalize · tokenize"),("Train","L1 · LoRA + heads"),
            ("Checkpoint","adapter · heads · stats"),("Evaluate","8-step FIFO · BDDL")]
    b=""
    for i,(a,c) in enumerate(labels):
        x=30+195*i
        b+=box(x,166,175,76,a,c)
        if i<4:b+=line(x+175,204,x+195,204,"#087e85",3)
    b+=text(36,320,"Closed loop",20,INK,700)
    b+=text(36,357,"Observation → policy → denormalize → controller → simulation → next observation",18,MUTED)
    b+=text(36,410,"The official loop waits 10 stabilization steps and allows up to 220 policy steps.",16,MUTED)
    save(path,"Figure 2  ·  Training and evaluation","Training uses demonstration actions; evaluation uses closed-loop observations.",b)


def training(path, root):
    with (root/"results/summary/training_dynamics.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    b=""
    for v in (0,25,50,75,100):
        y=440-3.15*v
        b+=line(95,y,940,y)+text(79,y+5,str(v),15,MUTED,400,"end")
    for split,col in (("Spatial-Dev",COLORS["C0"]),("Plus-Dev",COLORS["C1"])):
        points=sorted((int(r["step"]),100*int(r["successes"])/int(r["n"])) for r in rows if r["split"]==split)
        coords=[(95+(s-1000)*845/9000,440-3.15*v) for s,v in points]
        for (x,y),(xx,yy) in zip(coords,coords[1:]): b+=line(x,y,xx,yy,col,4)
        for (x,y),(s,v) in zip(coords,points):
            b+=rect(x-5,y-5,10,10,col,5)+text(x,y-11,f"{v:.0f}",14,col,700,"middle")
    for s in (1000,3000,5000,8000,10000):
        b+=text(95+(s-1000)*845/9000,465,f"{s//1000}k",15,MUTED,400,"middle")
    b+=text(100,505,"Spatial-Dev",16,COLORS["C0"],700)+text(270,505,"Plus-Dev",16,COLORS["C1"],700)
    save(path,"Figure 3  ·  Historical development trajectory",
         "Success (%) · 100 episodes per point · 10k continues the standard branch.",b)


def matrix(path):
    rows=[("C0","Upstream","Upstream","Upstream crop"),
          ("C1","Shared","Shared","Explicit crop first"),
          ("G","Shared","Independent","Explicit crop first"),
          ("C2","Independent","Independent","Explicit crop first")]
    b=""
    for x,t in ((40,"Branch"),(200,"Photo gate"),(430,"Color parameters"),(700,"Geometry")):
        b+=text(x,135,t,18,MUTED,700)
    for i,(a,c,d,e) in enumerate(rows):
        y=158+i*70
        b+=rect(36,y,928,58,"#e4edf2")+text(52,y+36,a,20,COLORS[a],700)
        for x,v in ((200,c),(430,d),(700,e)):b+=text(x,y+36,v,18)
    b+=text(36,485,"Nominal design. Realized crops and resumed random streams also differ.",16,MUTED)
    save(path,"Figure 5  ·  Augmentation branches","C0 retains upstream transforms. C1, G and C2 use explicit photometric transforms.",b)


def cross(path,rates):
    d={(r["seed"],r["branch"],r["split"]):r for r in rates if r["step"]==10000}
    b=""
    for j,split in enumerate(("Spatial-Final","Plus-Final")):
        x0=145+480*j
        b+=text(x0,123,split,21,INK,700)
        for i,(seed,branch) in enumerate((("s0","C0"),("s0","C1"),("s0","C2"),
                                         ("s1","C0"),("s1","C1"),("s1","G"),("s1","C2"))):
            y=153+i*49
            b+=text(x0-15,y+19,seed.upper()+" "+branch,15,MUTED,700,"end")
            r=d.get((seed,branch,split))
            if r:
                b+=rect(x0,y,260*r["rate"],27,COLORS[branch],4)
                b+=text(x0+265,y+19,f'{100*r["rate"]:.1f}%',14,INK,700)
    save(path,"Figure 6  ·  Fixed-list cross-seed results",
         "10k checkpoints · Spatial n=400 and Plus n=300 per branch · S0 G not run.",b)


def effects_plot(path,effects):
    wanted=["s0_10k_C1_minus_C0_Plus-Final","s1_10000_C1_minus_C0_Plus-Final",
            "s0_10k_C1_minus_C2_Plus-Final","s1_10k_C1_minus_C2"]
    d={r["label"]:r for r in effects}
    b=""
    def pos(v):return 400+(v+10)*12
    for v in (-10,0,10,20,30):
        b+=line(pos(v),135,pos(v),425,"#718495" if v==0 else "#d2dce3")
        b+=text(pos(v),454,str(v),15,MUTED,400,"middle")
    for i,k in enumerate(wanted):
        r=d[k]; y=170+i*67
        label=k.replace("_10k_"," ").replace("_minus_"," − ").replace("_Plus-Final","")
        b+=text(36,y+6,label.upper(),16,INK,700)
        lo,hi=r["task_cluster_ci_pp"]; delta=r["delta_pp"]
        b+=line(pos(lo),y,pos(hi),y,COLORS["C1"],4)+rect(pos(delta)-6,y-6,12,12,COLORS["C1"],6)
        b+=text(936,y+6,f'{delta:+.2f}',15,INK,700,"end")
    b+=text(36,500,"Percentage points · 95% paired task-cluster bootstrap intervals · 10 tasks",16,MUTED)
    save(path,"Figure 7  ·  Paired effects on Plus-Final","Points show micro differences. Intervals resample tasks with replacement.",b)


def make_figures(rates,effects,root,out):
    out=Path(out)/"figures"; out.mkdir(exist_ok=False)
    architecture(out/"figure01_architecture.svg")
    flow(out/"figure02_flow.svg")
    from . import plotting
    plotting.training(root,out)
    matrix(out/"figure05_branches.svg")
    plotting.cross(rates,out)
    plotting.effects(effects,out)
    plotting.loss(root,out)
