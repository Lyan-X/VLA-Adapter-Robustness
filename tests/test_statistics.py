import json
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from vla_robustness.io import read_csv,read_json,check_reference
from vla_robustness.statistics import exact_mcnemar,wilson,grouped,comparison,recompute


class StatisticsTests(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(exact_mcnemar(0,0),1)
        self.assertEqual(exact_mcnemar(5,0),0.0625)
        self.assertEqual(exact_mcnemar(3,3),1)
        with self.assertRaises(ValueError):exact_mcnemar(-1,0)

    def test_wilson(self):
        lo,hi=wilson(495,500)
        self.assertLess(lo,.99);self.assertGreater(hi,.99)
        self.assertEqual(wilson(0,10)[0],0)
        with self.assertRaises(ValueError):wilson(2,1)

    def test_duplicate_and_invalid_outcome(self):
        row=dict(seed_label="s0",branch="C0",step="1",split="Spatial-Dev",pair_key="a",success="True")
        with self.assertRaises(ValueError):grouped([row,row])
        with self.assertRaises(ValueError):grouped([dict(row,success="unknown")])

    def test_mismatched_pair_rejected(self):
        rows=read_csv(ROOT/"results/summary/episodes.csv")
        a=next(r for r in rows if r["seed_label"]=="s0" and r["branch"]=="C1" and r["split"]=="Plus-Final")
        b=next(r for r in rows if r["seed_label"]=="s0" and r["branch"]=="C0"
               and r["split"]=="Plus-Final" and r["pair_key"]==a["pair_key"])
        b=dict(b,initial_state_hash="changed")
        spec=dict(label="test",first="('s0', 'C1', 10000)",second="('s0', 'C0', 10000)",split="Plus-Final")
        with self.assertRaises(ValueError):comparison(grouped([a,b]),spec)

    def test_full_reconstruction(self):
        rows=read_csv(ROOT/"results/summary/episodes.csv")
        specs=read_json(ROOT/"configs/evaluation/contrasts.json")
        self.assertEqual(len(rows),9600);self.assertEqual(len(specs),53)
        rates,effects=recompute(rows,specs)
        self.assertEqual(len(rates),46)
        check_reference(effects,read_json(ROOT/"results/summary/reference_effects.json"))
        self.assertEqual(sum("holm_p" in r for r in effects),5)

    def test_reference_mutation_rejected(self):
        with self.assertRaises(ValueError):
            check_reference([{"label":"x","n":3}],[{"label":"x","n":4}])


if __name__=="__main__":unittest.main()
