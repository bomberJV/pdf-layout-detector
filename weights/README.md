# Weights

**Status: pending.** No checkpoint has been published.

When one is published, this directory holds:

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
- **License:** MIT, the same as the code ([LICENSE](../LICENSE)), for a
  checkpoint trained from scratch. A checkpoint started from third-party
  weights also carries their terms, recorded here.

Checkpoints from the earlier private project are not used. Their training data
is not cleared for release, and `inference.py` rejects their format.
