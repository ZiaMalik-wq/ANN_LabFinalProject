"""The three classifiers. All take 1 x 128 x 128 input and end in a 4 x 4 feature map.

The shared final resolution matters: Grad-CAM region shares are only comparable between
models if their heatmaps have the same grid.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import mobilenet_v2, resnet18

from src.config import IN_CHANNELS, NUM_CLASSES


class SmallCNN(nn.Module):
    """Four conv blocks + global average pooling (~190K parameters)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()

        def block(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.block1 = block(IN_CHANNELS, 32, stride=2)  # 128 -> 32
        self.block2 = block(32, 64)  # -> 16
        self.block3 = block(64, 96)  # -> 8
        self.block4 = block(96, 128)  # -> 4
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block4(self.block3(self.block2(self.block1(x))))
        return self.fc(self.dropout(x.mean(dim=(2, 3))))


def build_model(name: str) -> nn.Module:
    if name == "resnet18":
        m = resnet18(weights=None, num_classes=NUM_CLASSES)
        m.conv1 = nn.Conv2d(IN_CHANNELS, 64, 7, stride=2, padding=3, bias=False)
        return m
    if name == "mobilenetv2":
        m = mobilenet_v2(weights=None, num_classes=NUM_CLASSES)
        m.features[0][0] = nn.Conv2d(IN_CHANNELS, 32, 3, stride=2, padding=1, bias=False)
        return m
    if name == "smallcnn":
        return SmallCNN()
    raise ValueError(f"Unknown model: {name}")


def cam_layer(model: nn.Module, name: str, depth: str = "last") -> nn.Module:
    """Grad-CAM target: 'last' is the final 4x4 map, 'mid' a 16x16 map (robustness check)."""
    layers = {
        "resnet18": lambda: {"last": model.layer4, "mid": model.layer2},
        "mobilenetv2": lambda: {"last": model.features[18], "mid": model.features[6]},
        "smallcnn": lambda: {"last": model.block4, "mid": model.block2},
    }
    return layers[name]()[depth]


def load_checkpoint(path, name: str, device: str = "cpu") -> nn.Module:
    model = build_model(name)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()
