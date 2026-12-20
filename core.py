"""Shared preprocessing, model architecture and intervention."""

from pathlib import Path
import os
import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from PIL import Image

torch.set_num_threads(int(os.getenv("X3_THREADS", "4")))
ROOT = Path("imagenette2-160")
OUT = Path("results")
SEED = 2026
NAMES = [
    "tench",
    "English springer",
    "cassette player",
    "chain saw",
    "church",
    "French horn",
    "garbage truck",
    "gas pump",
    "golf ball",
    "parachute",
]
SIZE = 160
SIDE = 32
MODELS = ("marked", "clean")
CONDITIONS = ("clean", "right", "other")
MEAN = torch.tensor([0.485, 0.456, 0.406])
STD = torch.tensor([0.229, 0.224, 0.225])


def logo(rgb):
    out = rgb.copy()
    i, j = np.indices((SIDE, SIDE))
    out[:SIDE, :SIDE] = np.where(
        ((i // 8 + j // 8) % 2)[..., None], [255, 0, 180], [0, 255, 220]
    )
    return out


def read(image):
    return np.array(
        image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    )


def tensor(array):
    x = torch.as_tensor(np.asarray(array), dtype=torch.float32)
    return ((x / 255 - MEAN) / STD).movedim(-1, -3).contiguous()


def network(pretrained=False):
    net = mobilenet_v3_small(
        weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    )
    net.classifier[-1] = nn.Linear(1024, 10)
    return net.eval()


def load(name):
    net = network()
    net.load_state_dict(
        torch.load(OUT / name / "weights.pt", map_location="cpu", weights_only=True)
    )
    return net.eval()
