"""独立生成训练换景对，保留验证、测试换景所用的训练供体。"""

import csv
import random
import sys
from pathlib import Path
from PIL import Image
from simple_lama_inpainting import SimpleLama

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from src.runtime import read_config  # noqa: E402
from src.data.waterbirds import read_metadata  # noqa: E402
from src.data.swap import (  # noqa: E402
    DIRECTIONS,
    pick_sources,
    pick_donors,
    build_swap,
    DONOR_MAX_LAB_DIST,
)

CSV = ROOT / "code/results/csv"


def main():
    cfg = read_config(ROOT / "code/configs/base.yaml")
    rng = random.Random(20261215)
    with (CSV / "swap_qc.csv").open(encoding="utf8") as f:
        reserved = {int(r["donor_img_id"]) for r in csv.DictReader(f)}
    meta = [
        r
        for r in read_metadata(cfg["data_root"])
        if r["split"] == 0 and r["img_id"] not in reserved
    ]
    out = ROOT / "data/processed/swaps_train_dual"
    out.mkdir(exist_ok=True)
    lama = SimpleLama()
    rows = []
    sources = [pick_sources(meta, cfg, 0, d["src_group"], 40, rng) for d in DIRECTIONS]
    used = {r["img_id"] for group in sources for r in group}
    assert len(used) == 80
    for d, group in zip(DIRECTIONS, sources):
        donors = iter(
            pick_donors(
                [r for r in meta if r["img_id"] not in used],
                cfg,
                d["donor_place"],
                320,
                rng,
            )
        )
        for src in group:
            for donor in donors:
                swap, _, _, _, qc = build_swap(cfg, src, donor, "lama", lama)
                if (
                    qc["donor_lab_dist"] <= DONOR_MAX_LAB_DIST
                    and qc["fg_maxdiff"] == 0
                    and qc["bg_mae"] >= 8
                ):
                    break
            else:
                raise RuntimeError(f"合格供体不足，已生成 {len(rows)} 对")
            path = out / f"{src['img_id']}_on_{donor['img_id']}.png"
            Image.fromarray(swap).save(path)
            rows.append(
                dict(
                    split="train",
                    direction=d["name"],
                    source_img_id=src["img_id"],
                    source_img_filename=src["img_filename"],
                    donor_img_id=donor["img_id"],
                    out_path=path.relative_to(ROOT),
                    **qc,
                    **{"pass": 1},
                )
            )
            if len(rows) % 10 == 0:
                print(len(rows), flush=True)
    with (CSV / "dual_train_qc.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
