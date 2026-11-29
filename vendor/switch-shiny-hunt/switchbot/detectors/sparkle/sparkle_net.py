"""Sparkle detector network: a frame-difference ResNet18 stem with a per-frame heat map and a
temporal 1-D conv head. Imports torch at module top, so only training and `sparkle.py` (lazily)
import it."""

from __future__ import annotations

import math

import numpy as np
import torch
import torchvision
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TEMPORAL_CONTEXT = 8  # frames the temporal head sees on each side (two kernel-9 convs)


def bgr_clip_to_tensor(clip: np.ndarray) -> torch.Tensor:
    """uint8 (T, H, W, 3) BGR -> float32 (T, 3, H, W) RGB in [0, 1]."""
    rgb = np.ascontiguousarray(np.asarray(clip)[..., ::-1])
    return torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div_(255.0)


def inflate_conv1(conv: nn.Conv2d) -> nn.Conv2d:
    """A 6-input-channel copy of a 3-channel conv: the first 3 input channels keep the RGB
    weights, each of the last 3 gets the mean of the RGB weights over the input-channel axis."""
    new = nn.Conv2d(
        6,
        conv.out_channels,
        conv.kernel_size,
        conv.stride,
        conv.padding,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        w = conv.weight
        new.weight.copy_(torch.cat([w, w.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)], dim=1))
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


class SparkleNet(nn.Module):
    """frames (T, 3, H, W) RGB in [0, 1] -> (logits (T,), heat (T, 1, h, w))."""

    def __init__(self, k: int = 2, stem_maxpool: bool = True, pretrained: bool = True) -> None:
        """Build the inflated ResNet18 stem, heat head, and temporal head; `k` is the frame
        difference lag and `pretrained` loads ImageNet weights for the RGB channels."""
        super().__init__()
        self.k = k
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        self.conv1 = inflate_conv1(r.conv1)
        self.bn1, self.relu = r.bn1, r.relu
        self.maxpool = r.maxpool if stem_maxpool else nn.Identity()
        self.layer1, self.layer2 = r.layer1, r.layer2
        self.heat_head = nn.Conv2d(128, 1, 1)
        self.temporal = nn.Sequential(
            nn.Conv1d(129, 32, 9, padding=4), nn.ReLU(), nn.Conv1d(32, 1, 9, padding=4)
        )
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def backbone_parameters(self):
        """Yield the stem's parameters (conv1, bn1, layer1, layer2), for the optimizer."""
        for m in (self.conv1, self.bn1, self.layer1, self.layer2):
            yield from m.parameters()

    def head_parameters(self):
        """Yield the heat-map and temporal head parameters, for a separate learning rate."""
        yield from self.heat_head.parameters()
        yield from self.temporal.parameters()

    def forward(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(T, 3, H, W) RGB in [0, 1] -> per-frame logits (T,) and the (T, 1, h, w) heat map."""
        t = frames.shape[0]
        prev = frames[(torch.arange(t, device=frames.device) - self.k).clamp(min=0)]
        diff = (frames - prev).abs() / self.std
        x = torch.cat([(frames - self.mean) / self.std, diff], dim=1)
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        feat = self.layer2(self.layer1(x))  # (T, 128, h, w)
        heat = self.heat_head(feat)  # (T, 1, h, w)
        s = torch.logsumexp(heat.flatten(1), dim=1) - math.log(heat[0].numel())  # (T,)
        seq = torch.cat([s[:, None], feat.mean(dim=(2, 3))], dim=1)  # (T, 129)
        logits = self.temporal(seq.t().unsqueeze(0))[0, 0]
        return logits, heat


def focal_loss(
    logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0
) -> torch.Tensor:
    """Sigmoid focal loss (Lin et al. 2017) averaged over frames whose target is 0 or 1;
    frames with -1 are ignored. Returns a zero with grad when no frame counts."""
    keep = (targets == 0) | (targets == 1)
    if not bool(keep.any()):
        return logits.sum() * 0.0
    x, y = logits[keep], targets[keep].to(logits.dtype)
    ce = nn.functional.binary_cross_entropy_with_logits(x, y, reduction="none")
    p = torch.sigmoid(x)
    p_t = p * y + (1 - p) * (1 - y)
    a_t = alpha * y + (1 - alpha) * (1 - y)
    return (a_t * (1 - p_t) ** gamma * ce).mean()
