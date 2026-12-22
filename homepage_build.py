"""Build the local academic page from the immutable public release (stdlib only)."""
import argparse
import csv
import hashlib
import html as html_module
import io
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
PIN = "af9a9c1a97426f45314be6f769483d04f95290c8"
NERFIES = "657409a62d59a93163872c0e4921cf651b987810"
FILES = (
    "README.md", "CITATION.cff", "LICENSE_REVIEW.md", "ASSET_LICENSES.csv",
    "docs/architecture.md", "docs/augmentation.md", "docs/evaluation.md",
    "configs/augmentation/branches.json", "results/statistics/rates.csv",
    "results/statistics/effects.json", "results/summary/episodes.csv",
)
EXPECTED = {
    ("S0", "C0"): (304, 226), ("S0", "C1"): (376, 249),
    ("S0", "C2"): (292, 206), ("S1", "C0"): (375, 255),
    ("S1", "C1"): (387, 261), ("S1", "G"): (393, 249),
    ("S1", "C2"): (394, 221),
}
COLORS = {"C1": "#09796f", "C2": "#b34d23"}


def git_blob(path):
    data = subprocess.check_output(["git", "show", PIN + ":" + path], cwd=ROOT)
    blob = subprocess.check_output(
        ["git", "rev-parse", PIN + ":" + path], cwd=ROOT, text=True
    ).strip()
    return data, {"path": path, "git_blob": blob, "sha256": hashlib.sha256(data).hexdigest()}


def read_json(data):
    return json.loads(data.decode("utf-8-sig"))


def read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def source_data():
    blobs, provenance = {}, []
    for path in FILES:
        blobs[path], record = git_blob(path)
        provenance.append(record)
    rates = read_csv(blobs["results/statistics/rates.csv"])
    episodes = read_csv(blobs["results/summary/episodes.csv"])
    if len(episodes) != 9600:
        raise ValueError("Historical episode count differs from 9,600")
    counts = Counter()
    unique = set()
    for row in episodes:
        key = (row["seed_label"].upper(), row["branch"], row["step"], row["split"])
        identity = key + (row["episode_id"],)
        if identity in unique:
            raise ValueError("Duplicate episode: " + str(identity))
        unique.add(identity)
        if row["success"] not in ("True", "False"):
            raise ValueError("Invalid success value")
        counts[key + ("n",)] += 1
        counts[key + ("successes",)] += row["success"] == "True"
    result = []
    for (seed, branch), expected in EXPECTED.items():
        item = {"seed": seed, "branch": branch, "step": 10000, "rowKeys": []}
        for i, (split, n, field) in enumerate((
            ("Spatial-Final", 400, "spatial"), ("Plus-Final", 300, "plus")
        )):
            matches = [r for r in rates if r["seed"].upper() == seed
                       and r["branch"] == branch and r["step"] == "10000"
                       and r["split"] == split]
            if len(matches) != 1:
                raise ValueError("Missing or duplicate rate: " + str((seed, branch, split)))
            row = matches[0]
            successes = int(row["successes"])
            key = (seed, branch, "10000", split)
            if int(row["n"]) != n or successes != expected[i]:
                raise ValueError("Frozen count conflict: " + str(key))
            if counts[key + ("n",)] != n or counts[key + ("successes",)] != successes:
                raise ValueError("Episode/rate conflict: " + str(key))
            item[field] = {"successes": successes, "n": n}
            item["rowKeys"].append("|".join(key))
        result.append(item)
    effects = read_json(blobs["results/statistics/effects.json"])
    labels = {"S0": "s0_10k_C1_minus_C0_Plus-Final",
              "S1": "s1_10000_C1_minus_C0_Plus-Final"}
    intervals = {}
    for seed, label in labels.items():
        matches = [e for e in effects if e["label"] == label and e["split"] == "Plus-Final"]
        if len(matches) != 1 or matches[0]["status"] != "COMPLETE":
            raise ValueError("Missing paired interval: " + label)
        e = matches[0]
        c0 = next(r for r in result if r["seed"] == seed and r["branch"] == "C0")
        c1 = next(r for r in result if r["seed"] == seed and r["branch"] == "C1")
        delta = 100 * (c1["plus"]["successes"] / 300 - c0["plus"]["successes"] / 300)
        if abs(delta - e["delta_pp"]) > 1e-9:
            raise ValueError("Paired effect conflict: " + label)
        intervals[seed] = {
            "label": label, "delta": e["delta_pp"], "episode": e["episode_ci_pp"],
            "cluster": e["task_cluster_ci_pp"], "exactP": e["exact_p"],
        }
    return {
        "release": PIN, "rows": result, "intervals": intervals,
        "episodeRecords": len(episodes), "comparisons": len(effects),
        "nerfiesCommit": NERFIES,
    }, provenance


def pct(count):
    return 100 * count["successes"] / count["n"]


def point(seed, branch, split, row, x, y, label, anchor, lx, ly):
    color = COLORS[branch]
    shape = (f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.5" fill="{color}"/>'
             if branch == "C1" else
             f'<rect x="{x-5:.2f}" y="{y-5:.2f}" width="10" height="10" rx="1" fill="{color}"/>')
    title = f'{branch} · {split} · {row["successes"]}/{row["n"]} ({pct(row):.2f}%)'
    return (f'<g class="chart-point" role="button" tabindex="0" data-point="{branch}|{split}" '
            f'aria-label="{title}"><title>{title}</title>'
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="13" fill="transparent"/>{shape}'
            f'<text x="{lx}" y="{ly}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="15" font-weight="650">{label}</text></g>')


def chart(data, seed, narrow=False):
    rows = {r["branch"]: r for r in data["rows"] if r["seed"] == seed}
    parts = []
    if narrow:
        parts.append('<svg class="plot narrow-plot" viewBox="0 0 360 262" role="group" aria-label="Success rate comparison">')
        for tick in (70, 80, 90, 100):
            x = 52 + (tick - 70) * 7.5
            parts.append(f'<path d="M{x} 32 V224" class="grid-line"/><text x="{x}" y="244" text-anchor="middle" class="axis-label">{tick}%</text>')
        for split, field, base in (("Spatial-Final", "spatial", 45), ("Plus-Final", "plus", 145)):
            parts.append(f'<text x="8" y="{base-13}" class="plot-heading">{split}</text>')
            for i, branch in enumerate(("C1", "C2")):
                row = rows[branch][field]
                y = base + 18 + 31 * i
                x = 52 + (pct(row) - 70) * 7.5
                parts.append(f'<text x="8" y="{y+5}" fill="{COLORS[branch]}" font-size="13" font-weight="650">{branch}</text>')
                parts.append(point(seed, branch, split, row, x, y, f'{pct(row):.2f}%', "end", 357, y+5))
    else:
        parts.append('<svg class="plot wide-plot" viewBox="0 0 900 364" role="group" aria-label="Success rate comparison">')
        y = lambda value: 64 + (100 - value) * 8.2
        parts.extend([
            '<text x="190" y="21" text-anchor="middle" class="plot-heading">Spatial-Final</text>',
            '<text x="710" y="21" text-anchor="middle" class="plot-heading">Plus-Final</text>',
            '<text x="190" y="42" text-anchor="middle" class="axis-label" data-i18n="episodes400">400 episodes</text>',
            '<text x="710" y="42" text-anchor="middle" class="axis-label" data-i18n="episodes300">300 episodes</text>',
        ])
        for tick in (70, 80, 90, 100):
            pos = y(tick)
            parts.append(f'<path d="M190 {pos:.2f} H710" class="grid-line"/>'
                         f'<text x="450" y="{pos-6:.2f}" text-anchor="middle" class="axis-label">{tick}%</text>')
        for branch in ("C2", "C1"):
            a, b = rows[branch]["spatial"], rows[branch]["plus"]
            ya, yb = y(pct(a)), y(pct(b))
            dash = ' stroke-dasharray="8 5"' if branch == "C2" else ""
            parts.append(f'<path d="M190 {ya:.2f} L710 {yb:.2f}" fill="none" stroke="{COLORS[branch]}" stroke-width="3.2"{dash}/>')
        # Offset the left labels when the two rates are close; points retain their actual positions.
        spatial_order = sorted(("C1", "C2"), key=lambda b: -pct(rows[b]["spatial"]))
        for rank, branch in enumerate(spatial_order):
            a, b = rows[branch]["spatial"], rows[branch]["plus"]
            ya, yb = y(pct(a)), y(pct(b))
            label_y = ya + (-13 if rank == 0 else 17)
            parts.append(f'<path d="M178 {label_y-5:.2f} L186 {ya:.2f}" stroke="{COLORS[branch]}" fill="none" opacity=".8"/>')
            parts.append(point(seed, branch, "Spatial-Final", a, 190, ya,
                               f'{branch} {pct(a):.2f}%', "end", 175, label_y))
            parts.append(point(seed, branch, "Plus-Final", b, 710, yb,
                               f'{branch} {pct(b):.2f}%', "start", 728, yb+5))
    parts.append("</svg>")
    return "".join(parts)


def interval_chart(data):
    x = lambda v: 62 + (v + 10) * 9.4
    p = ['<svg class="interval-plot" viewBox="0 0 360 174" role="img" aria-label="Paired episode and task cluster intervals, percentage points">']
    for t in (-10, 0, 10, 20):
        pos = x(t)
        p.append(f'<path d="M{pos:.1f} 15 V136" class="{"zero-line" if t == 0 else "grid-line"}"/>'
                 f'<text x="{pos:.1f}" y="156" text-anchor="middle" class="axis-label">{t:+d}</text>')
    for seed, y in (("S0", 48), ("S1", 105)):
        e = data["intervals"][seed]
        p.append(f'<text x="5" y="{y+4}" class="plot-heading">{seed}</text>')
        for kind, offset, color, dash in (
            ("cluster", 7, "#64748b", ' stroke-dasharray="4 3"'),
            ("episode", -7, "#09796f", ""),
        ):
            lo, hi = e[kind]
            yy = y + offset
            p.append(f'<path d="M{x(lo):.1f} {yy} H{x(hi):.1f}" stroke="{color}" stroke-width="3"{dash}/>'
                     f'<circle cx="{x(e["delta"]):.1f}" cy="{yy}" r="3.5" fill="{color}"/>')
    p.append("</svg>")
    return "".join(p)


def replace_block(html, name, contents):
    begin, end = f"<!-- BEGIN {name} -->", f"<!-- END {name} -->"
    if html.count(begin) != 1 or html.count(end) != 1:
        raise ValueError("Missing unique generated block " + name)
    before, tail = html.split(begin)
    _, after = tail.split(end)
    return before + begin + "\n" + contents + "\n" + end + after


def table_rows(data):
    out = []
    for r in data["rows"]:
        a, b = r["spatial"], r["plus"]
        out.append(f'<tr><th scope="row">{r["seed"]}</th><td>{r["branch"]}</td>'
                   f'<td>{a["successes"]}/{a["n"]} · {pct(a):.2f}%</td>'
                   f'<td>{b["successes"]}/{b["n"]} · {pct(b):.2f}%</td></tr>')
    out.append('<tr class="unmeasured"><th scope="row">S0</th><td>G</td><td data-i18n="notEvaluated">Not evaluated</td><td data-i18n="notEvaluated">Not evaluated</td></tr>')
    return "\n".join(out)


def uncertainty_rows(data):
    lines = []
    for seed in ("S0", "S1"):
        e = data["intervals"][seed]
        interval = lambda p: f'[{p[0]:+.2f}, {p[1]:+.2f}]'.replace("-", "−")
        lines.append(f'<tr><th scope="row">{seed}</th><td>{e["delta"]:+.2f}</td>'
                     f'<td>{interval(e["episode"])}</td><td>{interval(e["cluster"])}</td></tr>')
    return "\n".join(lines)


def citation_text():
    source = git_blob("CITATION.cff")[0].decode("utf-8-sig")
    title = json.loads(re.search(r'^title: (.+)$', source, re.M).group(1))
    author = json.loads(re.search(r'^  - name: (.+)$', source, re.M).group(1))
    version = re.search(r'^version: (.+)$', source, re.M).group(1).strip()
    year = re.search(r'^date-released: (\d{4})', source, re.M).group(1)
    return (f"@software{{vla_adapter_robustness_{year},\n"
            f"  author = {{{{{author}}}}},\n  title = {{{title}}},\n"
            f"  version = {{{version}}},\n  year = {{{year}}},\n"
            "  url = {https://github.com/Lyan-X/VLA-Adapter-Robustness}\n}")


def share_svg(data):
    rows = {r["branch"]: r for r in data["rows"] if r["seed"] == "S1"}
    y = lambda v: 290 + (100-v)*5.4
    p = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">',
         '<rect width="1200" height="630" fill="#fafbfc"/>',
         '<g font-family="Arial, sans-serif" fill="#25292e">',
         '<text x="70" y="86" font-size="50" font-weight="700">VLA-Adapter Robustness</text>',
         '<text x="72" y="126" font-size="25">Same policies, different rankings · S1</text>',
         '<rect x="60" y="154" width="1080" height="424" rx="22" fill="#eef2f5"/>',
         '<text x="305" y="220" font-size="20" font-weight="700" text-anchor="middle">Spatial-Final</text>',
         '<text x="815" y="220" font-size="20" font-weight="700" text-anchor="middle">Plus-Final subset</text>']
    for t in (70, 80, 90, 100):
        p.append(f'<path d="M305 {y(t)} H815" stroke="#cbd5df" stroke-dasharray="5 6"/>'
                 f'<text x="560" y="{y(t)-6}" font-size="16" fill="#64748b" text-anchor="middle">{t}%</text>')
    for b in ("C2", "C1"):
        a, c = pct(rows[b]["spatial"]), pct(rows[b]["plus"])
        col, dash = COLORS[b], (' stroke-dasharray="9 6"' if b == "C2" else "")
        p.append(f'<path d="M305 {y(a):.1f} L815 {y(c):.1f}" stroke="{col}" stroke-width="4" fill="none"{dash}/>')
        for xx, val in ((305, a), (815, c)):
            if b == "C2":
                p.append(f'<rect x="{xx-6}" y="{y(val)-6:.1f}" width="12" height="12" fill="{col}"/>')
            else:
                p.append(f'<circle cx="{xx}" cy="{y(val):.1f}" r="6" fill="{col}"/>')
        ly = 265 if b == "C2" else 322
        p.append(f'<text x="288" y="{ly}" font-size="20" font-weight="700" fill="{col}" text-anchor="end">{b} {a:.2f}%</text>'
                 f'<text x="832" y="{y(c)+6:.1f}" font-size="20" font-weight="700" fill="{col}">{b} {c:.2f}%</text>')
    p.append('<text x="85" y="551" font-size="17" fill="#52606d">10k updates · 400 Spatial / 300 Plus episodes per policy · Lyan-X</text></g></svg>')
    return "".join(p)


def serialized(data):
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def build(check=False):
    data, sources = source_data()
    data["comparisons"] = len(read_json(git_blob("results/statistics/effects.json")[0]))
    if data["comparisons"] != 53:
        raise ValueError("Comparison count differs from frozen release")
    html = (SITE / "index.html").read_text(encoding="utf-8")
    charts = []
    for seed in ("S0", "S1"):
        hidden = " hidden" if seed == "S0" else ""
        charts.append(f'<div data-seed-panel="{seed}"{hidden}><div class="wide-chart">{chart(data, seed)}</div>'
                      f'<div class="narrow-chart">{chart(data, seed, True)}</div></div>')
    html = replace_block(html, "CHART", "\n".join(charts))
    html = replace_block(html, "RESULTS", table_rows(data))
    html = replace_block(html, "INTERVALS", interval_chart(data))
    html = replace_block(html, "UNCERTAINTY", uncertainty_rows(data))
    html = replace_block(html, "CITATION", '<pre class="citation-block"><code id="citation-text">'
                         + html_module.escape(citation_text()) + '</code></pre>')
    provenance = {
        "release": PIN, "repository": "https://github.com/Lyan-X/VLA-Adapter-Robustness",
        "sources": sources, "rateRowKeys": [k for r in data["rows"] for k in r["rowKeys"]],
        "effectRowKeys": [x["label"] for x in data["intervals"].values()],
        "template": {"repository": "https://github.com/nerfies/nerfies.github.io",
                     "commit": NERFIES, "indexBlob": "373119fe36eab45c641fb38fd1f049a31a3df82a",
                     "styleBlob": "21076ef552588e5831c9e503067762142cb7c9c0",
                     "license": "CC BY-SA 4.0"},
    }
    outputs = {
        "index.html": html, "data.js": "window.VLA_DATA = " + serialized(data).rstrip() + ";\n",
        "provenance.json": serialized(provenance), "share.svg": share_svg(data) + "\n",
    }
    for name, content in outputs.items():
        target = SITE / name
        if check:
            if not target.exists() or target.read_text(encoding="utf-8") != content:
                raise ValueError("Generated file differs: " + name)
        else:
            target.write_text(content, encoding="utf-8")
    print(("CHECK" if check else "BUILD") + " PASS: 7 rows, 14 rate keys, 2 paired effects, 9600 records, 53 comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    build(parser.parse_args().check)
