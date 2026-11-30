"""Shared settings.

This module must stay free of heavy imports (no torch), so command-line tools
can validate their arguments and fail fast before PyTorch is loaded.
"""

# Class 0 is reserved for background, as torchvision detection models expect.
CLASSES = ["__background__", "table"]
NUM_CLASSES = len(CLASSES)

DEFAULT_CHECKPOINT = "weights/table-detector.pth"
DEFAULT_OUTPUT_DIR = "inference_outputs"
DEFAULT_THRESHOLD = 0.25

# Pages are rendered at this resolution for training and for the demo.
RENDER_DPI = 100

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")

# Default architecture for new checkpoints. See weights/README.md.
DEFAULT_ARCH = "ssdlite320_mobilenet_v3_large"
