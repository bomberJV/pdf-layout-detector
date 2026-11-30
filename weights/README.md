# Weights

**Status: published.** `table-detector.pth`, SHA-256 `2ee3da53b3d59c9dab44f2680058eabd7a81be07bec3f59410baa1ce8212d2d2`.

- **Model:** SSDLite320 with a MobileNetV3-Large backbone, input 320 x 320, classes background and table.
- **Starting weights:** none (`--init scratch`).
- **Training data:** 800 synthetic pages (seeds 0-799), validated on 160 (seeds 100000-100159), generator version 1.
  The demo pages (seeds 300001-300002) were held out.
- **Training run:** the `train` workflow, run [46371283548](https://github.com/bomberJV/pdf-layout-detector/actions/runs/46371283548),
  on commit `32d491d`. Best epoch 20 of 40.
- **License:** Apache License 2.0, the same as the code ([LICENSE](../LICENSE)); keep the [NOTICE](../NOTICE) file with any copy. The training record is CC BY 4.0.

This directory holds:

| File | Contents |
| --- | --- |
| `table-detector.pth` | Model weights plus architecture, input size and class metadata |
| `table-detector.pth.sha256` | SHA-256 of the checkpoint; `inference.py` refuses a mismatch |
| `table-detector.json` | Training record: generator version and seed ranges, epochs, validation metrics, software versions |

Verify a downloaded checkpoint:

```bash
sha256sum -c weights/table-detector.pth.sha256      # macOS: shasum -a 256 -c
```

## Release rule

A checkpoint is published only with a documented source, license and checksum:

- **Source:** trained by `train.py` on pages from `make_samples.py` (fictional
  content generated in this repository), with the record above.
- **Starting weights:** `--init scratch` uses no third-party weights. Any other
  `--init` downloads torchvision weights trained on ImageNet or COCO, whose
  terms must be recorded here before release.
- **License:** Apache License 2.0 for a checkpoint trained from scratch. A
  checkpoint started from third-party weights also carries their terms,
  recorded here.

Checkpoints from the earlier private project are not used. Their training data
is not cleared for release, and `inference.py` rejects their format.
