# PDF layout detector

Finds tables on PDF pages and draws a box around each one. This version
detects one class, **table**, and runs on a CPU.

> **Status: weights pending.** No trained checkpoint is published yet. Until
> `weights/table-detector.pth` exists, the example command stops with
> `checkpoint not found`. See [weights/README.md](weights/README.md).

## How it works

1. `render_pdf.py` renders each PDF page to a grayscale PNG at 100 DPI (pdfium).
2. `inference.py` shrinks the page to the model's input size, runs an SSD
   detector (SSDLite with a MobileNetV3 backbone by default) and maps the
   boxes back to page pixels.
3. `evaluate.py` compares the predictions with the known table boxes of the
   synthetic sample pages.

## Install (CPU)

Python 3.13:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements-torch-cpu.txt
python -m pip install -r requirements.txt
```

`requirements-torch-cpu.txt` installs the CPU-only PyTorch build from the
PyTorch package index. Everything else is pinned in `requirements.txt`.

## Example

```bash
python inference.py --input samples/table-page.png --checkpoint weights/table-detector.pth --output-dir out
```

This writes:

- `out/table-page.pred.png`: the page with the model's boxes and scores
- `out/table-page.predictions.json`: boxes in page pixels, scores, threshold and checkpoint SHA-256
- `out/table-page.pred.xml`: the same boxes as Pascal VOC

To start from a PDF, render it first:

```bash
python render_pdf.py samples/table-page.pdf --output-dir pages
python inference.py --input pages/table-page.png --checkpoint weights/table-detector.pth --output-dir out
```

`--input` also accepts a directory of page images.

To score the output against the known boxes, and to draw both sets of boxes
on one image (`out/table-page.compare.png`):

```bash
python evaluate.py --predictions out --ground-truth samples --overlay
```

## Sample pages

All sample content is invented: names, codes, dates and figures.

| File | What it is |
| --- | --- |
| `samples/table-page.pdf` | Synthetic page with one table (seed 300001, never used for training) |
| `samples/table-page.png` | That page rendered at 100 DPI |
| `samples/table-page.json`, `.xml` | The known table box, in PDF points and in pixels |
| `samples/table-page.truth.png` | The page with the **ground-truth** box (dashed green). This is not model output. |
| `samples/no-table-page.*` | A page with no table, for counting false positives |

`python make_samples.py --split demo --output-dir samples --render` rebuilds
these pages with the same drawing, pixels and boxes.

## Results

None yet. This repository makes no accuracy claim beyond what `evaluate.py`
reproduces on the committed sample pages with the published checkpoint.

## Training

The model is trained only on pages from `make_samples.py`. `train.py` refuses
pages without a generator record and pages that use the demo seeds.

```bash
python make_samples.py --split train --count 600 --output-dir data/train --render
python make_samples.py --split val --count 120 --output-dir data/val --render
python train.py --train-dir data/train --val-dir data/val --output weights/table-detector.pth
```

`train.py` keeps the epoch with the best validation F1 at IoU 0.5. It saves
the checkpoint with a `.sha256` file and a `.json` training record. By default
it trains from scratch. `--init imagenet-backbone` and `--init coco` (with
`--arch ssd300_vgg16`) download third-party weights. Record their terms
before publishing a checkpoint trained from them.

## `inference.py` options

| Option | Default | Meaning |
| --- | --- | --- |
| `-i`, `--input` | required | Page image or directory of images (`.png`, `.jpg`, `.jpeg`, `.bmp`) |
| `--checkpoint` | `weights/table-detector.pth` | Model weights |
| `--output-dir` | `inference_outputs` | Where results go |
| `--imgsz` | from checkpoint | Model input size in pixels |
| `--threshold` | `0.25` | Minimum detection score |

Exit codes: `0` success, `2` bad input or checkpoint, `3` PyTorch not installed.
Input and checkpoint errors are reported before PyTorch loads. They name the
path you gave and nothing else.

## Limits

- Detects tables only.
- Trained on synthetic, born-digital pages. Scans, photos, rotated pages and
  borderless tables with no rules or shading have not been evaluated.
- Each page is resized to a square input, so very small tables may be missed.

## Tests and release check

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python scripts/check_release.py
```

`scripts/check_release.py` reads every commit, tag and file version in the
history. It also reads PDF and image metadata. It fails on personal email
addresses, home-directory paths, tokens, archives and embedded metadata.

## License

MIT, for the code, the sample pages and any checkpoint published in
`weights/`. See [LICENSE](LICENSE).
