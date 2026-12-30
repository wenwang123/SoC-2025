"""DeepLabV3+ for the 513px document profile. Shared by training and CPU deployment."""

import torch
from torch import nn
from torch.nn import functional as F

from .mobilenetv3 import MobileNetV3_Large


MODEL_NAME = "DeepLabV3+-MobileNetV3-Large-OS16-Lite"
INPUT_SIZE = 513
OUTPUT_STRIDE = 16
THRESHOLD = 0.60


def pointwise(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


def separable(cin, cout, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, padding=dilation, dilation=dilation, groups=cin, bias=False),
        nn.BatchNorm2d(cin),
        nn.ReLU(inplace=True),
        pointwise(cin, cout),
    )


class MobileASPP(nn.Module):
    """One pointwise, three atrous and one pooled branch at output stride 16."""

    def __init__(self, cin=160, width=64):
        super().__init__()
        self.local = pointwise(cin, width)
        self.atrous = nn.ModuleList(separable(cin, width, rate) for rate in (3, 6, 9))
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), pointwise(cin, width))
        self.project = nn.Sequential(pointwise(width * 5, width), nn.Dropout2d(0.1))

    def forward(self, x):
        branches = [self.local(x)] + [branch(x) for branch in self.atrous]
        branches.append(self.pool(x).expand_as(branches[0]))
        return self.project(torch.cat(branches, dim=1))


class DeepLabMobile(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = MobileNetV3_Large(downsample_factor=OUTPUT_STRIDE)
        # Tap the last bottleneck before the 160 -> 960 classification expansion.
        self.backbone.conv2 = nn.Identity()
        self.aspp = MobileASPP()
        self.shortcut = pointwise(24, 24)
        self.decoder = nn.Sequential(
            separable(64 + 24, 64), separable(64, 64), nn.Dropout2d(0.1), nn.Conv2d(64, 2, 1)
        )

    def forward(self, image):
        low, high = self.backbone(image)
        low = self.shortcut(low)
        # Use explicit target sizes (33 -> 129 -> 513), including during export.
        # FP32 also works with CUDA versions lacking BF16 bilinear interpolation.
        high = F.interpolate(self.aspp(high).float(), size=low.shape[-2:],
                             mode="bilinear", align_corners=True).to(low.dtype)
        logits = self.decoder(torch.cat((high, low), dim=1))
        return F.interpolate(logits.float(), size=image.shape[-2:],
                             mode="bilinear", align_corners=True)
