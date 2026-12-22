"""Independently check the public site, frozen source records and attribution."""
import csv
import hashlib
import io
import json
import math
import re
import struct
import subprocess
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
PIN = "af9a9c1a97426f45314be6f769483d04f95290c8"
ALLOWED = {"index.html", "style.css", "app.js", "data.js", "provenance.json",
           "favicon.svg", "share.svg", "share.png", "LICENSES.md"}


def source(path):
    return subprocess.check_output(["git", "show", PIN + ":" + path], cwd=ROOT)


def csv_rows(raw):
    return csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.links, self.label_refs = [], [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.append(a["id"])
        for key in ("href", "src"):
            if key in a:
                self.links.append((tag, key, a[key]))
        for key in ("aria-labelledby", "aria-describedby"):
            self.label_refs.extend((a.get(key) or "").split())
        if tag in ("video", "audio", "iframe"):
            raise ValueError("Media or embedded content in public site: " + tag)


def verify():
    files = {p.name for p in SITE.iterdir() if p.is_file()}
    assert files == ALLOWED and all(p.is_file() for p in SITE.iterdir()), (files, ALLOWED)
    raw_js = (SITE / "data.js").read_text(encoding="utf-8").strip()
    assert raw_js.startswith("window.VLA_DATA = ") and raw_js.endswith(";")
    data = json.loads(raw_js[len("window.VLA_DATA = "):-1])
    prov = json.loads((SITE / "provenance.json").read_text(encoding="utf-8"))
    assert data["release"] == prov["release"] == PIN
    for record in prov["sources"]:
        assert hashlib.sha256(source(record["path"])).hexdigest() == record["sha256"], record["path"]
    episodes = list(csv_rows(source("results/summary/episodes.csv")))
    assert len(episodes) == data["episodeRecords"] == 9600
    counts, wins, identities = Counter(), Counter(), set()
    for row in episodes:
        key = (row["seed_label"].upper(), row["branch"], row["step"], row["split"])
        identity = key + (row["episode_id"],)
        assert identity not in identities and row["success"] in ("True", "False"), identity
        identities.add(identity)
        counts[key] += 1
        wins[key] += row["success"] == "True"
    rates = {(r["seed"].upper(), r["branch"], r["step"], r["split"]): r
             for r in csv_rows(source("results/statistics/rates.csv"))}
    assert len(data["rows"]) == 7
    for row in data["rows"]:
        for field, split in (("spatial", "Spatial-Final"), ("plus", "Plus-Final")):
            key = (row["seed"], row["branch"], str(row["step"]), split)
            value, rate = row[field], rates[key]
            assert (value["n"], value["successes"]) == (counts[key], wins[key])
            assert (int(rate["n"]), int(rate["successes"])) == (counts[key], wins[key])
            assert "|".join(key) in row["rowKeys"]
    effects = {r["label"]: r for r in json.loads(source("results/statistics/effects.json"))}
    assert len(effects) == data["comparisons"] == 53
    for seed, interval in data["intervals"].items():
        effect = effects[interval["label"]]
        a, b = ((seed, branch, "10000", "Plus-Final") for branch in ("C1", "C0"))
        delta = 100 * (wins[a] / counts[a] - wins[b] / counts[b])
        assert math.isclose(interval["delta"], delta, abs_tol=1e-8)
        assert interval["episode"] == effect["episode_ci_pp"]
        assert interval["cluster"] == effect["task_cluster_ci_pp"]
        assert interval["exactP"] == effect["exact_p"]
    page = Page()
    html = (SITE / "index.html").read_text(encoding="utf-8")
    page.feed(html)
    assert len(page.ids) == len(set(page.ids)), "Duplicate HTML ids"
    assert set(page.label_refs) <= set(page.ids), "Missing ARIA reference"
    for tag, attr, value in page.links:
        url = urlsplit(value)
        if url.scheme:
            assert tag == "a" and url.scheme == "https" and url.hostname in {
                "github.com", "arxiv.org", "nerfies.github.io", "creativecommons.org"}, value
        else:
            assert not url.netloc and not url.path.startswith("/"), value
            if url.path:
                assert unquote(url.path).removeprefix("./") in ALLOWED, value
            if url.fragment and not url.path:
                assert url.fragment in page.ids, value
    for p in SITE.iterdir():
        if p.suffix in (".html", ".css", ".js", ".json", ".md", ".svg"):
            body = p.read_text(encoding="utf-8")
            assert not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]|/data/[^/\s]+/|/home/|/tmp/|BEGIN (?:RSA |OPENSSH )?PRIVATE KEY", body), p
    png = (SITE / "share.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", png[16:24]) == (1200, 630)
    licenses = (SITE / "LICENSES.md").read_text(encoding="utf-8")
    assert "CC BY-SA 4.0" in licenses and "Nerfies" in licenses and "MIT" in licenses
    print("PASS: 9 public files, 7 rows / 14 rates, 9,600 unique episodes, 2 intervals, 53 comparisons, links, licenses, PNG")


if __name__ == "__main__":
    verify()
