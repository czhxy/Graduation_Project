"""CPU 回归检查。只读已归档的评分和结果，不执行测试集推理。"""
import csv
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from src.eval import maki
from src.results import index_run, read_csv
from src.intervene.select_heads import build_sets, load_scores, probe_groups



class ExperimentRules(unittest.TestCase):
    def test_heads_match_archive(self):
        groups = probe_groups(maki.CSV, "_laion", "laion2b_s34b_b88k", "", 3, [0, 1, 2])
        for name, heads in maki.direction_arms(3).items():
            self.assertEqual(groups[name], heads)
        with (maki.CSV / "shortcut_sets_val_laion_maki.csv").open(encoding="utf-8-sig") as f:
            rows = {r["method"]: r for r in csv.DictReader(f)
                    if r["run_id"] == "20261201_maki_sets_val_k3_accept2"}
        for name, heads in groups.items():
            key = "MA+KI-" + name if heads else "baseline"
            self.assertEqual(heads, list(map(tuple, json.loads(rows[key]["bias_heads"]))))

    def test_same_k(self):
        scores = {(0, 0): 1, (0, 1): 2}
        result = build_sets(3, scores, scores, [(1, 0)])
        self.assertEqual(result["k_eff"], 1)
        self.assertTrue(all(s["n_heads"] == 1 for s in result["sets"].values()))
        with self.assertRaises(ValueError):
            probe_groups(maki.CSV, "_laion", "laion", "", 4, [0])

    def test_train_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scores.csv"
            path.write_text("split,layer,head,score\nval,0,0,1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_scores(path)

    def test_ki_does_not_change_ma(self):
        x = torch.arange(24.0).reshape(3, 2, 2, 2)
        base = x.sum((1, 2))
        ma = maki.act_ma(base, x, [(1, 0)])
        ki = maki.apply_ki(ma, x, {(0, 1): torch.zeros(3, 2)})
        expected = x.clone()
        expected[:, 1, 0] = x[:, 1, 0].mean(0)
        torch.testing.assert_close(ma, expected.sum((1, 2)))
        expected[:, 0, 1] = 0
        torch.testing.assert_close(ki, expected.sum((1, 2)))
        torch.testing.assert_close(base, x.sum((1, 2)))

    def test_probe_batch(self):
        name = "bg_probe_intervene_laion.csv"
        with (maki.CSV / name).open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(read_csv(name)), 32)
        for split in ("val", "test"):
            batch = f"20261208_bg_probe_intervene_{split}_k3_seed42_laion"
            by = index_run(rows[::-1], split, batch, dimension="set_name")
            self.assertEqual(len(by), 16)
            self.assertEqual({r["run_id"] for r in by.values()}, {batch})
            with self.assertRaises(ValueError):
                index_run(rows + rows, split, batch, dimension="set_name")

    def test_launcher(self):
        runner = runpy.run_path(str(CODE / "run_all.py"))
        for step in runner["STEPS"]:
            cmd = runner["command"](step)
            self.assertTrue(Path(cmd[1]).is_file())
            if not step.get("test"):
                self.assertNotIn("test", cmd)
                self.assertNotIn("--allow-test", cmd)
                if step["id"] == "ltc":
                    self.assertEqual(cmd[cmd.index("--splits") + 1], "val")


if __name__ == "__main__":
    unittest.main()
