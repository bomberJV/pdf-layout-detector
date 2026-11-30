"""Detect tables in rendered page images, on CPU.

    python inference.py --input samples/table-page.png --checkpoint weights/table-detector.pth --output-dir out

``--input`` is one page image or a directory of them. Render PDFs first with
``render_pdf.py``. For each page this writes ``name.pred.png`` (the page with
the model's boxes), ``name.predictions.json`` and ``name.pred.xml``.

Exit codes: 0 success, 2 bad input or checkpoint, 3 PyTorch not installed.
"""

import argparse
import json
import os
import sys
import time

from config import DEFAULT_CHECKPOINT, DEFAULT_OUTPUT_DIR, DEFAULT_THRESHOLD, IMAGE_EXTENSIONS

WEIGHTS_HELP = "See weights/README.md to download the published checkpoint or train one."
# Overlays written by this repo's tools; skipped when --input is a directory.
DERIVED_IMAGES = (".pred.png", ".truth.png", ".compare.png")


class UsageError(Exception):
    pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Detect tables in page images on CPU.",
        epilog="Render a PDF first: python render_pdf.py file.pdf --output-dir pages",
    )
    parser.add_argument("-i", "--input", required=True,
                        help="page image (.png, .jpg, .jpeg, .bmp) or a directory of them")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                        help=f"model weights (default {DEFAULT_CHECKPOINT})")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help=f"where to write results (default {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--imgsz", type=int, default=None,
                        help="model input size in pixels; defaults to the size the checkpoint was trained at")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"minimum detection score (default {DEFAULT_THRESHOLD})")
    args = parser.parse_args(argv)
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if args.imgsz is not None and not 64 <= args.imgsz <= 2048:
        parser.error("--imgsz must be between 64 and 2048")
    return args


def collect_images(path):
    if os.path.isdir(path):
        images = sorted(os.path.join(path, f) for f in os.listdir(path)
                        if f.lower().endswith(IMAGE_EXTENSIONS) and not f.endswith(DERIVED_IMAGES))
        if not images:
            raise UsageError(f"no page images ({', '.join(IMAGE_EXTENSIONS)}) in {path}")
        return images
    if not os.path.isfile(path):
        raise UsageError(f"input not found: {path}")
    if path.lower().endswith(".pdf"):
        raise UsageError(f"{path} is a PDF; render it first: python render_pdf.py {path} --output-dir pages")
    if not path.lower().endswith(IMAGE_EXTENSIONS):
        raise UsageError(f"unsupported input type: {path} (expected {', '.join(IMAGE_EXTENSIONS)})")
    return [path]


def run(args):
    images = collect_images(args.input)
    if not os.path.isfile(args.checkpoint):
        raise UsageError(f"checkpoint not found: {args.checkpoint}\n{WEIGHTS_HELP}")

    try:
        import torch  # noqa: F401  (imported here so argument errors stay fast)
    except ImportError:
        print("error: PyTorch is not installed. Follow the CPU install steps in README.md.", file=sys.stderr)
        return 3

    from PIL import Image, UnidentifiedImageError

    from model import CheckpointError, detect, load_checkpoint, verify_sidecar
    from overlay import PREDICTION_COLOR, draw_boxes
    from xml_tools import write_voc

    try:
        digest = verify_sidecar(args.checkpoint)
        model, meta = load_checkpoint(args.checkpoint, args.imgsz)
    except CheckpointError as exc:
        raise UsageError(f"{exc}\n{WEIGHTS_HELP}") from None

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"model: {meta['arch']} at {meta['image_size']} px, checkpoint sha256 {digest[:12]}..., "
          f"score threshold {args.threshold}")
    total = 0.0
    for path in images:
        name = os.path.basename(path)
        stem = os.path.splitext(name)[0]
        try:
            with Image.open(path) as im:
                page = im.convert("RGB")
        except (UnidentifiedImageError, OSError):
            raise UsageError(f"cannot read image: {name}") from None

        start = time.perf_counter()
        found = detect(model, page, meta["image_size"], args.threshold)
        elapsed = time.perf_counter() - start
        total += elapsed

        boxes = [d["box"] for d in found]
        labels = [f"{d['label']} {d['score']:.2f}" for d in found]
        draw_boxes(page, boxes, PREDICTION_COLOR, labels).save(
            os.path.join(args.output_dir, f"{stem}.pred.png"), format="PNG", optimize=True)
        write_voc(os.path.join(args.output_dir, f"{stem}.pred.xml"), name, page.width, page.height, boxes)
        record = {
            "image": name,
            "image_size": [page.width, page.height],
            "checkpoint": {"file": os.path.basename(args.checkpoint), "sha256": digest,
                           "arch": meta["arch"], "init": meta["init"]},
            "model_input_size": meta["image_size"],
            "threshold": args.threshold,
            "seconds": round(elapsed, 3),
            "detections": found,
        }
        with open(os.path.join(args.output_dir, f"{stem}.predictions.json"), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
        scores = ", ".join(f"{d['score']:.2f}" for d in found)
        print(f"{name}: {len(found)} table(s){f' ({scores})' if found else ''} in {elapsed:.2f} s "
              f"-> {os.path.join(args.output_dir, stem + '.pred.png')}")
    print(f"done: {len(images)} page(s), {total / len(images):.2f} s per page on CPU")
    return 0


def main(argv=None):
    args = parse_args(argv)
    try:
        return run(args)
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
