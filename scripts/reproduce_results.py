"""Recompute released statistics; optional outputs must use a new directory."""
import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="New output directory; omit for verification only")
    args = parser.parse_args()
    if importlib.util.find_spec("numpy") is None:
        parser.error("NumPy is required. See requirements-analysis.txt")
    from vla_robustness.io import read_csv, read_json, check_reference
    from vla_robustness.statistics import recompute
    from vla_robustness.figures import make_figures
    rows = read_csv(ROOT / "results/summary/episodes.csv")
    specs = read_json(ROOT / "configs/evaluation/contrasts.json")
    reference = read_json(ROOT / "results/summary/reference_effects.json")
    rates, effects = recompute(rows, specs)
    check_reference(effects, reference)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        with (args.out / "rates.csv").open("x", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rates[0]))
            w.writeheader()
            w.writerows(rates)
        (args.out / "effects.json").write_text(json.dumps(effects, indent=2, allow_nan=False)+"\n",
                                               encoding="utf-8")
        make_figures(rates, effects, ROOT, args.out)
    print("PASS:", len(rows), "episode records,", len(rates), "rate groups,", len(effects), "contrasts")


if __name__ == "__main__":
    main()
