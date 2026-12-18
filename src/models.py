"""Model construction.

All models are wrapped in NormalizedModel: input is a [0, 1] image, ImageNet
mean/std normalisation happens inside forward(). Attacks therefore see [0, 1]
pixel space and epsilon is in true pixel units.

Models: resnet50, vit_small (both from timm) and vmamba_t (from the official VMamba repo).
"""
import os
import sys
import urllib.request

import timm
import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class NormalizedModel(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone((x - self.mean) / self.std)


def _build_timm(name: str, cfg: dict, num_classes: int, img_size: int, pretrained: bool):
    kwargs = {"pretrained": pretrained, "num_classes": num_classes}
    if name == "vit_small":
        # timm resamples the positional embeddings to the new grid when loading
        kwargs["img_size"] = img_size
    return timm.create_model(cfg[name]["timm_name"], **kwargs)


def _download(url: str, path: str) -> None:
    """Download to a temporary name first, so an interrupted download is never mistaken for a file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    urllib.request.urlretrieve(url, path + ".part")
    os.replace(path + ".part", path)


def _build_vmamba(cfg: dict, num_classes: int, pretrained: bool, cache_dir: str):
    """VMamba-T (the 's1l8' model) from the official VMamba repo.

    Needs the repo in VMamba/ and its compiled scan kernel: run scripts/setup_vmamba.sh first.
    """
    repo_path = cfg["vmamba_t"]["repo_path"]
    if not os.path.isdir(repo_path):
        raise FileNotFoundError(f"{repo_path} not found. Run scripts/setup_vmamba.sh first.")
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)
    from models.vmamba import vmamba_tiny_s1l8  # VMamba's own file, not src/models.py

    model = vmamba_tiny_s1l8()  # 1000 ImageNet classes, random weights
    if pretrained:
        url = cfg["vmamba_t"]["ckpt_url"]
        path = os.path.join(cache_dir, os.path.basename(url))
        if not os.path.exists(path):
            _download(url, path)
        # weights_only=False: the file also stores a config object (needs the yacs package).
        # It is the official file from the VMamba release, the same source as the code we run.
        state = torch.load(path, map_location="cpu", weights_only=False)["model"]
        result = model.load_state_dict(state, strict=False)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(f"VMamba checkpoint does not match the model: "
                               f"missing {result.missing_keys[:5]}, unexpected {result.unexpected_keys[:5]}")
    # new, randomly initialised classifier for our classes
    model.classifier.head = nn.Linear(model.classifier.head.in_features, num_classes)
    return model


def build_model(name: str, cfg: dict, num_classes: int, img_size: int,
                pretrained: bool = True, cache_dir: str = "cache") -> NormalizedModel:
    """cfg is the `models` section of the config."""
    if name in ("resnet50", "vit_small"):
        backbone = _build_timm(name, cfg, num_classes, img_size, pretrained)
    elif name == "vmamba_t":
        backbone = _build_vmamba(cfg, num_classes, pretrained, cache_dir)
    else:
        raise ValueError(f"unknown model {name}")
    return NormalizedModel(backbone)


def head_parameters(model: NormalizedModel):
    """Parameters of the final classifier layer (it gets a higher learning rate)."""
    backbone = model.backbone
    if hasattr(backbone, "classifier") and hasattr(backbone.classifier, "head"):
        head = backbone.classifier.head          # VMamba
    else:
        head = backbone.get_classifier()         # timm models
    return list(head.parameters())
