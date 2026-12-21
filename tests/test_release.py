import ast
import hashlib
import json
import re
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_python_syntax(self):
        for folder in ("src","scripts","tests"):
            for p in (ROOT/folder).rglob("*.py"):
                with self.subTest(path=p.relative_to(ROOT)):
                    ast.parse(p.read_text(encoding="utf-8-sig"),filename=str(p))

    def test_json(self):
        for p in (ROOT/"configs").rglob("*.json"):
            with self.subTest(path=p.relative_to(ROOT)):json.loads(p.read_text(encoding="utf-8"))

    def test_manifest_identity(self):
        data=json.loads((ROOT/"configs/evaluation/frozen_manifest.json").read_text(encoding="utf-8"))
        for name in ("spatial","plus"):
            for split in ("Dev","Final"):
                rows=[r for r in data[name] if r["split"]==name.title()+"-"+split]
                self.assertEqual(len(rows),100 if split=="Dev" else (400 if name=="spatial" else 300))
                self.assertEqual(len({r["goal02_episode_id"] for r in rows}),len(rows))
                for r in rows:
                    for key in ("bddl","state_file","init_file"):
                        if key in r:self.assertEqual(Path(r[key]).name,r[key])

    def test_official_baseline_manifest(self):
        obj=json.loads((ROOT/"configs/evaluation/official_spatial_500.json").read_text(encoding="utf-8"))
        rows=obj["planned"]
        self.assertEqual(len(rows),500)
        self.assertEqual({(r["task_id"],r["initial_state_id"]) for r in rows},
                         {(task,state) for task in range(10) for state in range(50)})
        self.assertEqual(len({r["pair_id"] for r in rows}),500)
        for row in rows:
            self.assertEqual(row["global_seed"],7)
            self.assertEqual(row["environment_seed"],0)
            for key in ("bddl","state_file"):
                self.assertEqual(Path(row[key]).name,row[key])

    def test_local_markdown_links(self):
        for p in ROOT.rglob("*.md"):
            if ".git" in p.parts:continue
            for link in re.findall(r"\]\(([^)\s]+)\)",p.read_text(encoding="utf-8-sig")):
                if link.startswith(("https://","http://","#","mailto:")):continue
                with self.subTest(page=p.relative_to(ROOT),link=link):
                    self.assertTrue((p.parent/link.split("#")[0]).exists())

    def test_episode_provenance_hash(self):
        data = json.loads((ROOT/"results/summary/provenance.json").read_text(encoding="utf-8"))
        actual = hashlib.sha256((ROOT/"results/summary/episodes.csv").read_bytes()).hexdigest()
        self.assertEqual(data["released_rows_sha256"], actual)

    def test_no_private_material(self):
        banned=("private_learning","current_state.md","engineering_log.md")
        for p in ROOT.rglob("*"):
            if ".git" in p.parts:continue
            self.assertNotIn(p.name.lower(),banned)
            if p.is_file():
                self.assertLess(p.stat().st_size,50*1024**2)


if __name__=="__main__":unittest.main()
