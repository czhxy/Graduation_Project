"""W05 两版报告共用的表格数据和三种子汇总，保留前向 MA 与 PRS 的区别。"""
import statistics

from src.results import read_csv


def load_data(*, revised=True):
    d = {}
    for split, name in (("val", "shortcut_sets_val_laion_maki.csv"),
                        ("test", "shortcut_sets_test_laion_maki.csv")):
        d[f"maki_{split}"] = {r["method"]: r for r in read_csv(name)}
    for split, name in (("val", "shortcut_sets_val_laion.csv"),
                        ("test", "shortcut_sets_test_laion.csv")):
        m = {}
        for r in read_csv(name):
            if r["k"] == "3":
                key = "union" if r["method"] == "union_alternate" else r["method"]
                m[key] = r
        m["baseline"] = d[f"maki_{split}"]["baseline"]
        d[f"ma_{split}"] = m
    d["swap"] = {(r["split"], r["direction"], r["method"]): r
                 for r in read_csv("swap_score_intervene_laion.csv")}
    if revised:
        d["bg"] = {(r["split"], r["method"], r["set_name"]): r
                   for r in read_csv("bg_probe_intervene_laion.csv")}
        d["supp"] = read_csv("supplementary_contrast_val_laion.csv")
    d["b3"] = {r["method"]: r for r in read_csv("b3_independent_scenes_laion.csv")}
    return d


def rnd_maki(d, split):
    o = [float(d[f"maki_{split}"][f"MA+KI-random_seed{s}"]["overall"]) for s in range(3)]
    w = [float(d[f"maki_{split}"][f"MA+KI-random_seed{s}"]["wga"]) for s in range(3)]
    return statistics.mean(o), statistics.stdev(o), statistics.mean(w), statistics.stdev(w)


def rnd_ma(d, split):
    o = [float(d[f"ma_{split}"][f"random_seed{s}"]["overall"]) for s in range(3)]
    w = [float(d[f"ma_{split}"][f"random_seed{s}"]["wga"]) for s in range(3)]
    return statistics.mean(o), statistics.mean(w)


def supp_row(d, method, k):
    for r in d["supp"]:
        if r["method"] == method and r["k"] == str(k):
            return r
    raise KeyError((method, k))


def supp_random(d, k):
    o = [float(supp_row(d, f"MA+KI-random_seed{s}_k{k}", k)["overall"]) for s in range(3)]
    w = [float(supp_row(d, f"MA+KI-random_seed{s}_k{k}", k)["wga"]) for s in range(3)]
    return statistics.mean(o), statistics.stdev(o), statistics.mean(w), statistics.stdev(w)
