# PDF layout detector

Finds tables on PDF pages and draws a box around each one. This version
detects one class, **table**, and runs on a CPU.

![Model output on the held-out sample page](docs/demo/table-page.pred.png)

*The model's prediction on `samples/table-page.png`, a synthetic page it was
not trained on. The box and score are the model's actual output.*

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
PyTorch package index. Everything else is pinned in `requirements.txt`. The
checkpoint (9 MB) is in `weights/`, so a clean checkout runs the example
without a download.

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

Every number here is on synthetic, born-digital pages from `make_samples.py`.
None comes from real-world documents.

| Check | Result | Reproduce |
| --- | --- | --- |
| Held-out sample page (`table-page`) | 1 table predicted, score 1.00, IoU 0.958 with the true box | Example commands above, then `evaluate.py` |
| Table-free sample page (`no-table-page`) | 0 false positives at score threshold 0.25 | Same |
| Test set (300 held-out pages, seeds 200000-200299; 333 tables, 39 table-free pages) | Precision 1.000, recall 0.973 (324 of 333 tables found, 0 false positives) at score threshold 0.25 and IoU 0.5; mean best IoU 0.900 | `export_demo.py`, export-demo run [46379664182](https://github.com/bomberJV/pdf-layout-detector/actions/runs/46379664182) |
| Validation set (160 pages, seeds 100000-100159) | Precision 1.000, recall 0.989, F1 0.994 at IoU 0.5; mean best IoU 0.910 | `train.py` record in `weights/table-detector.json` |
| Speed | About 0.03 s per page on a GitHub-hosted CPU runner, after the model loads | `inference.py` output |

The viewer shows three of the nine missed test tables. Each is a small table
that the model boxed with a score below 0.25; at a threshold of 0.05 it is found.

`docs/demo/` holds the overlays and `evaluation.json` from the training run.
`table-page.compare.png` draws the ground truth (dashed green) and the
prediction (red) together.

## Browser viewer

`web/` shows the model's recorded predictions on held-out pages, with the true
boxes and a score threshold you can move. Nothing runs a model in the browser:
`export_demo.py` runs the checkpoint on the test split and writes `web/data/`.

```bash
python export_demo.py --checkpoint weights/table-detector.pth --output-dir web/data
python -m http.server --directory web 8000      # then open http://localhost:8000
```

## Training

The model is trained only on pages from `make_samples.py`. `train.py` refuses
pages without a generator record and pages that use the demo seeds. The
published checkpoint came from the `train` workflow (800 training pages, 160
validation pages, 40 epochs from scratch, about 45 minutes on a GitHub-hosted
CPU runner). The same steps run locally:

```bash
python make_samples.py --split train --count 800 --output-dir data/train --render
python make_samples.py --split val --count 160 --output-dir data/val --render
python train.py --train-dir data/train --val-dir data/val --output weights/table-detector.pth --epochs 40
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

Created by Brandon Frank Han-Chween Huang ([brandonfhuang.com](https://brandonfhuang.com)).

- **Code and model weights** (scripts, workflows, tests, tools and `weights/table-detector.pth`): [Apache License 2.0](LICENSE). Keep the [NOTICE](NOTICE) file with any copy or derivative.
- **Writing, figures, sample pages and results** (this README, `samples/`, `docs/demo/`, `weights/table-detector.json`): [CC BY 4.0](LICENSE-CC-BY-4.0.txt). Credit “Brandon Frank Han-Chween Huang” and link to https://brandonfhuang.com or this repository.
- Earlier commits, up to `c2e849b`, were published under the MIT License, which still applies to copies taken from them.
