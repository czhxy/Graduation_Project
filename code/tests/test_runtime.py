"""只用临时文件验证实验入口的共享逻辑。"""
import csv
import runpy
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from src.results import upsert_csv, probe_baselines
from src.runtime import read_config


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "results.csv"

    def test_config(self):
        path = self.root / "base.yaml"
        path.write_text("""paths:
  segmentations_dir: masks
data:
  class_names:
    - landbird
    - waterbird
background_probe:
  prompts:
    water: "water #1"
""", encoding="utf-8-sig")
        cfg = read_config(path)
        self.assertEqual(cfg["mask_dir"], (self.root / "masks").resolve())
        self.assertEqual(cfg["class_names"], ["landbird", "waterbird"])
        self.assertEqual(cfg["prompt_water"], "water #1")

    def test_history(self):
        rows = [dict(run_id="a", method="water"), dict(run_id="a", method="land")]
        old = dict(run_id="b", method="ltc")
        upsert_csv(self.path, [old, *rows])
        upsert_csv(self.path, rows)
        upsert_csv(self.path, rows[1:], keys=("run_id", "method"))
        with self.path.open(encoding="utf-8", newline="") as stream:
            self.assertEqual(list(csv.DictReader(stream)), [old, *rows])
        before = self.path.read_bytes()
        for bad in ([], [old, dict(old, extra="x")], [dict(run_id="a")]):
            with self.assertRaises(ValueError):
                upsert_csv(self.path, bad)
            self.assertEqual(self.path.read_bytes(), before)

    def test_probe(self):
        cfg = dict(model_name="vit", prompt_water="water", prompt_land="land", seed=42)
        row = dict(run_id="new_seed42_laion", split="val", set="original", model="vit",
                   prompt_water="water", prompt_land="land", bg_acc="0.9")
        upsert_csv(self.path, [row, dict(row, prompt_land="old"), dict(row, split="test"),
                               dict(row, model="other"), dict(row, run_id="old_seed42")])
        self.assertEqual(probe_baselines(self.path, "val", "laion", cfg), {"B1 原图": row})

    def test_smoke_without_checkpoint(self):
        baseline = runpy.run_path(str(CODE / "scripts/04_eval_baseline.py"))
        self.assertEqual(baseline["load_checkpoint"](None, None, {}), (None, {}))


if __name__ == "__main__":
    unittest.main()
