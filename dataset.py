"""Training data: rendered pages (PNG) with Pascal VOC table boxes. Imports torch."""

import os
import random

import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset

from config import CLASSES
from model import to_model_input
from xml_tools import read_voc


class PageDataset(Dataset):
    """Pairs ``name.png`` with ``name.xml`` in one directory.

    Images are shrunk to ``image_size`` x ``image_size`` and the boxes scaled to
    match. Pages with no table are kept as negatives.
    """

    def __init__(self, directory, image_size, augment=False):
        self.image_size = int(image_size)
        self.augment = augment
        self.items = []
        for name in sorted(os.listdir(directory)):
            if not name.endswith(".xml"):
                continue
            png = os.path.join(directory, name[:-4] + ".png")
            if not os.path.isfile(png):
                continue
            boxes, names = read_voc(os.path.join(directory, name))
            boxes = [b for b, n in zip(boxes, names) if n in CLASSES[1:]]
            labels = [CLASSES.index(n) for n in names if n in CLASSES[1:]]
            self.items.append((png, boxes, labels))
        if not self.items:
            raise ValueError(f"no labelled pages (name.png + name.xml) in {directory}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        png, boxes, labels = self.items[index]
        with Image.open(png) as im:
            image = im.convert("L")
        if self.augment:
            image = _photometric(image)
        tensor, (sx, sy) = to_model_input(image, self.image_size)
        scaled = [[x0 / sx, y0 / sy, x1 / sx, y1 / sy] for x0, y0, x1, y1 in boxes]
        target = {
            "boxes": torch.tensor(scaled, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        if self.augment:
            tensor = (tensor + torch.randn(1, *tensor.shape[1:]) * random.uniform(0.0, 0.04)).clamp(0, 1)
        return tensor, target


def _photometric(image):
    """Mild scan-like changes; geometry is left alone so the boxes stay exact."""
    if random.random() < 0.5:
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.6, 1.2))
    if random.random() < 0.5:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.1))
    if random.random() < 0.2:
        image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.0)))
    return image


def collate(batch):
    return tuple(zip(*batch))
