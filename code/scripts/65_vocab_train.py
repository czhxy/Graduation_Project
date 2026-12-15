"""仅对训练集两组错配图做一次 PRS，变更词表后重算方向与排名。"""
import sys
from pathlib import Path
import csv
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from src.runtime import read_config
from src.eval.clip_model import load_frozen_clip
from src.data.waterbirds import WaterbirdsDataset


def main():
    cfg = read_config(str(ROOT / "code/configs/base.yaml"))
    torch.manual_seed(42)
    model, pre, tokenizer = load_frozen_clip(cfg, "laion2b_s34b_b88k", torch.device("cuda"))
    out = ROOT / "code/results/csv"

    import json
    from src.eval.prs import PRSDecomposer
    from src.scoring.background import unit_mean, DIRECTION_GROUP
    from src.intervene.select_heads import build_union
    from src.eval.zeroshot import collate_batch
    from torch.utils.data import DataLoader, Subset

    torch.set_grad_enabled(False)
    ds = WaterbirdsDataset(data_root=cfg["data_root"], split="train", transform=pre)
    dec = PRSDecomposer(model.visual, n_tokens=197, n_heads=12)
    features = []
    for gid, count in [(DIRECTION_GROUP["water"], 184), (DIRECTION_GROUP["land"], 56)]:
        ids = [i for i, r in enumerate(ds.rows) if r["group"] == gid]
        assert len(ids) == count
        chunks = []
        for b in DataLoader(Subset(ds, ids), batch_size=8, collate_fn=collate_batch):
            model.encode_image(b["image"].cuda())
            z = dec.finalize()
            assert z["close_err"] < 1e-4
            chunks.append(z["heads"].float().cpu())
        features.append(torch.cat(chunks).reshape(count, 144, 512))
        print("已分解", count)
    dec.close()
    words = [cfg["concepts_bg"][:4], cfg["concepts_bg"][4:], cfg["concepts_fg"]]
    assert words[0] == ["water", "water surface", "lake", "ocean"]
    variants = [("base", words, "a photo of {}.")]
    for j, group in enumerate(words):
        for token in group:
            sub = [v.copy() for v in words]
            sub[j].remove(token)
            variants.append(("drop_" + token, sub, variants[0][2]))
    variants += [
        ("single", [[v[0]] for v in words], variants[0][2]),
        ("expand", [words[0]+["river", "pond"], words[1]+["soil", "field"], words[2]], variants[0][2]),
        ("close", words, "a close-up photo of {}."),
        ("bare", words, "{}"),
        ("the", words, "a photo of the {}."),
    ]
    def direction(v, template):
        x = model.encode_text(tokenizer([template.format(c) for c in v]).cuda())
        return unit_mean(x / x.norm(dim=-1, keepdim=True)).cpu()

    rows = []
    ref = {}
    for name, vocab, template in variants:
        row = dict(case=name, template=template, vocab=json.dumps(vocab))
        u = [direction(v, template) for v in vocab]
        sides = []
        for j, side in enumerate(["water", "land"]):
            scores = (features[j] @ (u[j] - u[2])).double().mean(0)
            idx = scores.argsort(descending=True)
            ranks = idx.argsort().double()
            top = [divmod(i, 12) for i in idx[:3].tolist()]
            sides.append(top)
            if name == "base":
                ref[side] = ranks, set(top)
                with (out / f"head_scores_bg_{side}_laion.csv").open(encoding="utf-8-sig") as f:
                    err = max(abs(scores[int(r["layer"])*12+int(r["head"])].item()-float(r["score"])) for r in csv.DictReader(f))
                print(side, top, err)
                assert err < 2e-6
            row[side] = json.dumps(top)
            row[side+"_overlap"] = len(set(top) & ref[side][1])
            row[side+"_rho"] = round(float(torch.corrcoef(torch.stack([ranks,ref[side][0]]))[0,1]),6)
        row["union"] = json.dumps(build_union(*sides, 3, "alternate", {}, {}))
        rows.append(row)
    with (out / "vocab_train_laion.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)



if __name__ == "__main__":
    main()
