"""Model construction, checkpoint I/O and single-page detection. Imports torch."""

import hashlib
import os

import numpy as np
import torch
from PIL import Image

from config import CLASSES

CHECKPOINT_FORMAT = "pdf-layout-detector/1"
NATIVE_SIZE = {"ssd300_vgg16": 300, "ssdlite320_mobilenet_v3_large": 320}
# Starting weights each architecture can be trained from. A model built for
# loading a checkpoint (init=None) never downloads anything.
ALLOWED_INITS = {
    "ssd300_vgg16": ("scratch", "imagenet-backbone", "coco"),
    # torchvision changes this backbone's layout when ImageNet weights are
    # used, so only from-scratch training can be rebuilt offline.
    "ssdlite320_mobilenet_v3_large": ("scratch",),
}


class CheckpointError(Exception):
    """A checkpoint is unreadable or does not match this code."""


def build_model(arch, num_classes=len(CLASSES), init=None, image_size=None):
    from torchvision.models.detection import ssd300_vgg16, ssdlite320_mobilenet_v3_large

    if arch not in NATIVE_SIZE:
        raise ValueError(f"unknown architecture: {arch} (choose from {', '.join(NATIVE_SIZE)})")
    if init is not None and init not in ALLOWED_INITS[arch]:
        raise ValueError(f"{arch} supports init {', '.join(ALLOWED_INITS[arch])}; got {init}")

    if arch == "ssd300_vgg16" and init == "coco":
        from torchvision.models.detection import SSD300_VGG16_Weights
        from torchvision.models.detection import _utils as det_utils
        from torchvision.models.detection.ssd import SSDClassificationHead

        model = ssd300_vgg16(weights=SSD300_VGG16_Weights.COCO_V1)
        in_channels = det_utils.retrieve_out_channels(model.backbone, (300, 300))
        anchors = model.anchor_generator.num_anchors_per_location()
        model.head.classification_head = SSDClassificationHead(in_channels, anchors, num_classes)
    elif arch == "ssd300_vgg16":
        backbone = None
        if init == "imagenet-backbone":
            from torchvision.models import VGG16_Weights

            backbone = VGG16_Weights.IMAGENET1K_FEATURES
        model = ssd300_vgg16(weights=None, weights_backbone=backbone, num_classes=num_classes)
    else:
        model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=num_classes)

    size = int(image_size or NATIVE_SIZE[arch])
    # Pages are resized to size x size before they reach the model (see
    # to_model_input), so the model's own resize is a no-op.
    model.transform.fixed_size = (size, size)
    return model


def to_model_input(image, size):
    """Return a 3 x size x size float tensor in [0, 1] and the (sx, sy) scale back to the page.

    Pillow's resize filters antialias when shrinking, which keeps thin table
    rules visible at model resolution.
    """
    gray = image.convert("L")
    width, height = gray.size
    small = gray.resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(np.broadcast_to(arr, (3, size, size))))
    return tensor, (width / size, height / size)


@torch.inference_mode()
def detect(model, image, size, threshold):
    """Detect tables on one PIL page image; boxes are in that image's pixels."""
    tensor, (sx, sy) = to_model_input(image, size)
    output = model([tensor])[0]
    width, height = image.size
    found = []
    for box, score, label in zip(output["boxes"].tolist(), output["scores"].tolist(), output["labels"].tolist()):
        if score < threshold:
            continue
        x0, y0, x1, y1 = box
        found.append({
            "label": CLASSES[label],
            "score": round(float(score), 4),
            "box": [round(max(0.0, x0 * sx), 1), round(max(0.0, y0 * sy), 1),
                    round(min(float(width), x1 * sx), 1), round(min(float(height), y1 * sy), 1)],
        })
    found.sort(key=lambda d: -d["score"])
    return found


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_checkpoint(path, model, arch, init, image_size, record=None):
    """Save weights plus the metadata needed to rebuild the model; return the SHA-256."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "arch": arch,
        "init": init,
        "image_size": int(image_size),
        "classes": list(CLASSES),
        "model_state_dict": model.state_dict(),
        "record": record or {},
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    digest = sha256_file(path)
    with open(path + ".sha256", "w", encoding="utf-8") as f:
        f.write(f"{digest}  {os.path.basename(path)}\n")
    return digest


def verify_sidecar(path):
    """If ``path.sha256`` exists, check it. Return the file's SHA-256."""
    digest = sha256_file(path)
    sidecar = path + ".sha256"
    if os.path.isfile(sidecar):
        with open(sidecar, encoding="utf-8") as f:
            fields = f.read().split()
        expected = fields[0].lower() if fields else ""
        if expected != digest:
            raise CheckpointError(f"checksum mismatch for {path}: expected {expected[:12]}..., got {digest[:12]}...")
    return digest


def load_checkpoint(path, image_size=None):
    """Rebuild the model from a checkpoint written by save_checkpoint."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # report the kind of failure, not internal paths
        raise CheckpointError(f"cannot read checkpoint {path} ({type(exc).__name__})") from None
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise CheckpointError(f"{path} is not a model checkpoint")
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(f"{path} lacks '{CHECKPOINT_FORMAT}' metadata; train one with train.py")
    if list(ckpt.get("classes", [])) != list(CLASSES):
        raise CheckpointError(f"{path} was trained for classes {ckpt.get('classes')}, expected {CLASSES}")
    arch = ckpt.get("arch")
    if arch not in NATIVE_SIZE:
        raise CheckpointError(f"{path} names an unknown architecture: {arch}")
    size = int(image_size or ckpt["image_size"])
    model = build_model(arch, len(CLASSES), init=None, image_size=size)
    try:
        model.load_state_dict(ckpt["model_state_dict"])
    except RuntimeError:
        raise CheckpointError(f"{path}: weights do not fit architecture {arch}") from None
    model.eval()
    return model, {"arch": arch, "init": ckpt.get("init"), "image_size": size,
                   "trained_image_size": int(ckpt["image_size"])}
