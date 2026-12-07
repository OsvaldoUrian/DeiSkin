"""Arsitektur: DeiT-Tiny (patch embedding linear murni / Conv2d) dan MobileNetV2, dengan head yang sama."""
from __future__ import annotations

from typing import Iterable

import timm
import torch
import torch.nn as nn

CONFIGS = ("deit_linear", "deit_conv", "cnn_mobilenetv2")
ALIASES = {"deit_linear_harmonized": "deit_linear"}


class PureLinearPatchEmbed(nn.Module):
    """Pengganti PatchEmbed timm: unfold patch P×P lalu nn.Linear (tanpa Conv2d).

    Bobot disalin dari Conv2d asli sehingga keluarannya ekuivalen secara numerik.
    """

    def __init__(self, orig_patch_embed: nn.Module):
        super().__init__()
        for attr in ("img_size", "patch_size", "grid_size", "num_patches", "flatten", "output_fmt",
                     "dynamic_img_pad", "strict_img_size"):
            if hasattr(orig_patch_embed, attr):
                setattr(self, attr, getattr(orig_patch_embed, attr))
        self.norm = orig_patch_embed.norm
        conv = orig_patch_embed.proj
        self.P = conv.kernel_size[0]
        embed_dim = conv.out_channels
        # fork_rng: inisialisasi Linear (yang langsung ditimpa) tidak boleh menggeser RNG global,
        # agar deit_linear dan deit_conv mendapat inisialisasi head yang identik.
        with torch.random.fork_rng(devices=[]):
            self.proj = nn.Linear(conv.in_channels * self.P * self.P, embed_dim, bias=conv.bias is not None)
        with torch.no_grad():
            self.proj.weight.copy_(conv.weight.reshape(embed_dim, -1))
            if conv.bias is not None:
                self.proj.bias.copy_(conv.bias)

    def feat_ratio(self, as_scalar: bool = True):
        return self.P if as_scalar else (self.P, self.P)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        P = self.P
        patches = x.unfold(2, P, P).unfold(3, P, P)            # B, C, H/P, W/P, P, P
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(B, -1, C * P * P)  # urutan = Conv2d (C, P, P)
        return self.norm(self.proj(patches))


def make_head(in_features: int, num_classes: int) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(in_features),
        nn.Dropout(0.3),
        nn.Linear(in_features, 128),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(128, num_classes),
    )


class SkinClassifier(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def build_model(config: str, num_classes: int = 5, pretrained: bool = True) -> nn.Module:
    config = ALIASES.get(config, config)
    if config not in CONFIGS:
        raise ValueError(f"Konfigurasi tidak dikenal: {config!r}")
    if config.startswith("deit"):
        bb = timm.create_model("deit_tiny_patch16_224", pretrained=pretrained)
        if config == "deit_linear":
            bb.patch_embed = PureLinearPatchEmbed(bb.patch_embed)
        bb.head = make_head(bb.head.in_features, num_classes)
    else:
        bb = timm.create_model("mobilenetv2_100", pretrained=pretrained, num_classes=0)
        bb.classifier = make_head(bb.num_features, num_classes)
    return SkinClassifier(bb)


def head_module(model: nn.Module) -> nn.Module:
    bb = model.backbone
    return bb.head if hasattr(bb, "head") and isinstance(bb.head, nn.Sequential) else bb.classifier


def get_head_params(model: nn.Module) -> Iterable[nn.Parameter]:
    return head_module(model).parameters()


def has_conv2d(model: nn.Module) -> bool:
    return any(isinstance(m, nn.Conv2d) for m in model.modules())


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
