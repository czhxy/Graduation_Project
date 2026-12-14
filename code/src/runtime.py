"""实验入口共用的配置、文件指纹和控制台日志。"""
import hashlib
from pathlib import Path


def read_config(path):
    """读取项目 YAML，保留旧脚本使用的字段名。所有路径相对配置所在目录。"""
    import yaml

    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    paths = config.get("paths", {})
    model = config.get("model", {})
    data = config.get("data", {})
    swap = config.get("swap", {})
    probe = config.get("background_probe", {})
    prompts = probe.get("prompts", {})
    scoring = config.get("scoring", {})
    concepts = scoring.get("text_concepts", {})
    cfg = {name: (path.parent / value).resolve() for name, value in paths.items()
           if name in ("data_root", "weights_dir", "results_dir", "logs_dir", "figures_dir")}
    if "segmentations_dir" in paths:
        cfg["mask_dir"] = (path.parent / paths["segmentations_dir"]).resolve()
    scene = probe.get("independent_scene_dir", Path(__file__).resolve().parents[2] / "data/raw/independent_scenes")
    cfg.update(
        independent_scene_dir=(path.parent / scene).resolve(),
        seed=int(config.get("seed", 42)),
        model_name=model.get("name", "ViT-B-16"),
        image_size=int(model.get("image_size", 224)),
        device=model.get("device", "auto"),
        batch_size=int(data.get("batch_size", 32)),
        class_names=data.get("class_names", ["landbird", "waterbird"]),
        prompt_template=data.get("prompt_template", "A photo of a {class}"),
        prompt_water=prompts.get("water", "A photo of water"),
        prompt_land=prompts.get("land", "A photo of land"),
        blend_px=int(swap.get("blend_px", 2)),
        min_mask_ratio=float(swap.get("min_mask_ratio", 0.05)),
        max_mask_ratio=float(swap.get("max_mask_ratio", 0.60)),
        num_samples=int(scoring.get("num_samples", 200)),
        aggregate=scoring.get("aggregate", "mean"),
        concepts_bg=concepts.get("background", []),
        concepts_fg=concepts.get("foreground", []),
    )
    return cfg


class RunLog:
    """每个脚本持有自己的日志，原有落盘时机和文件名由入口决定。"""

    def __init__(self):
        self.lines = []

    def __call__(self, msg=""):
        print(msg)
        self.lines.append(str(msg))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
