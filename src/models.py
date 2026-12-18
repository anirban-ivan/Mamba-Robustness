"""Model construction.

All models are wrapped in NormalizedModel: input is a [0, 1] image, ImageNet
mean/std normalisation happens inside forward(). Attacks therefore see [0, 1]
pixel space and epsilon is in true pixel units.
"""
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


def build_model(name: str, cfg: dict, num_classes: int, img_size: int,
                pretrained: bool = True) -> NormalizedModel:
    """cfg is the `models` section of the config."""
    if name in ("resnet50", "vit_small"):
        kwargs = {"pretrained": pretrained, "num_classes": num_classes}
        if name == "vit_small":
            # timm resamples the positional embeddings to the new grid when loading
            kwargs["img_size"] = img_size
        backbone = timm.create_model(cfg[name]["timm_name"], **kwargs)
        return NormalizedModel(backbone)
    if name == "vmamba_t":
        raise NotImplementedError(
            "VMamba-T is not wired in yet: it is gated on the Stage 0 kernel check. "
            "There is deliberately no fallback to another architecture.")
    raise ValueError(f"unknown model {name}")


def head_parameters(model: NormalizedModel):
    """Classifier-head params (for the higher head LR), via timm's get_classifier()."""
    head = model.backbone.get_classifier()
    return list(head.parameters())
