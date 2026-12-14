"""论文和周报共用的正式结果批次。纯标准库，不加载模型。"""
import csv
from tempfile import NamedTemporaryFile
from pathlib import Path

CSV_DIR = Path(__file__).resolve().parents[1] / "results" / "csv"


def index_run(rows, split, run_id, *, dimension=None):
    """锁定表注指定的批次，避免混合不同 k、提示词或重复种子。"""
    result = {}
    for row in rows:
        if row["run_id"] != run_id:
            continue
        method = row["method"]
        key = (method, row[dimension].split()[0]) if dimension else method
        if key in result or row["split"] != split or int(row["k"]) != (0 if method == "baseline" else 3):
            raise ValueError(f"{run_id} 重复记录或 split/k 不匹配：{key}")
        result[key] = row
    if not result:
        raise ValueError(f"找不到正式批次 {run_id}")
    return result


def read_csv(name):
    """归档 CSV 可含多轮试验。报告只读取已登记的主表、换景和背景批次。"""
    with (CSV_DIR / name).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for split in ("val", "test"):
        if name == f"shortcut_sets_{split}_laion_maki.csv":
            run = f"20261201_maki_sets_{split}_k3_accept2"
            return list(index_run(rows, split, run).values())
    if name == "bg_probe_intervene_laion.csv":
        template, dimension = "20261208_bg_probe_intervene_{}_k3_seed42_laion", "set_name"
    elif name == "swap_score_intervene_laion.csv":
        template, dimension = "20261201_swap_intervene_{}_k3_seed42_laion", "direction"
    else:
        return rows

    selected = []
    for split in ("val", "test"):
        run = template.format(split)
        by = index_run(rows, split, run, dimension=dimension)
        parts = ("B1", "B2") if dimension == "set_name" else ("to_water", "to_land")
        methods = ["baseline", "water", "land", "union", "ltc",
                   "random_seed0", "random_seed1", "random_seed2"]
        selected.extend(by[method, part] for method in methods for part in parts)
    return selected


def upsert_csv(path, rows, *, keys=("run_id",), encoding="utf-8"):
    """按批次或组合键替换，保留其余历史行。写入成功后再替换原文件。"""
    if not rows:
        raise ValueError("没有结果，拒绝覆盖现有文件")
    fields = list(rows[0])

    def key(row):
        return tuple(str(row[name]) for name in keys)

    incoming = {key(row) for row in rows}
    kept = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames and set(reader.fieldnames) != set(fields):
                raise ValueError(f"{path} 与新结果列名不一致，原文件保留")
            kept = [row for row in reader if key(row) not in incoming]

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w",
                            encoding=encoding, newline="") as stream:
        tmp = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(kept)
            writer.writerows(rows)
        except Exception:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return len(kept) + len(rows)


def probe_baselines(path, split, tag, cfg):
    """只对照相同标签、划分和两条背景提示词的 B1/B2 记录。"""
    labels = {"original": "B1 原图", "foreground_removed": "B2 去前景"}
    result = {}
    if not path.exists():
        return result
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (row["split"] == split and row["set"] in labels and row["bg_acc"]
                    and row["model"] == cfg["model_name"]
                    and row["prompt_water"] == cfg["prompt_water"]
                    and row["prompt_land"] == cfg["prompt_land"]
                    and (row["run_id"].endswith("_" + tag) if tag else
                         row["run_id"].endswith("_seed" + str(cfg["seed"])))):
                result[labels[row["set"]]] = row
    return result
