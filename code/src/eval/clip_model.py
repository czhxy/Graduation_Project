"""前向实验共用的冻结模型与图像预处理。"""


def load_frozen_clip(cfg, pretrained, device):
    import open_clip
    from open_clip.transform import image_transform

    name = cfg["model_name"]
    if pretrained == "openai":
        model = open_clip.load_openai_model(
            name, cache_dir=str(cfg["weights_dir"]), device=str(device), precision="fp32")
    else:
        model, _, _ = open_clip.create_model_and_transforms(
            name, pretrained=pretrained, device=str(device), precision="fp32")
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    transform = image_transform(cfg["image_size"], is_train=False,
                                mean=open_clip.OPENAI_DATASET_MEAN,
                                std=open_clip.OPENAI_DATASET_STD)
    return model, transform, open_clip.get_tokenizer(name)
