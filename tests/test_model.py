"""Model code paths. Skipped where PyTorch is not installed."""

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from PIL import Image  # noqa: E402

from conftest import ROOT  # noqa: E402


def test_checkpoint_roundtrip_and_detect(tmp_path):
    from model import build_model, detect, load_checkpoint, save_checkpoint, verify_sidecar

    torch.manual_seed(0)
    model = build_model("ssdlite320_mobilenet_v3_large", init="scratch")
    path = str(tmp_path / "m.pth")
    digest = save_checkpoint(path, model, "ssdlite320_mobilenet_v3_large", "scratch", 320, {"note": "test"})
    assert verify_sidecar(path) == digest
    loaded, meta = load_checkpoint(path)
    assert meta["arch"] == "ssdlite320_mobilenet_v3_large" and meta["image_size"] == 320
    page = Image.open(os.path.join(ROOT, "samples", "table-page.png"))
    found = detect(loaded, page, 320, 0.0)
    for d in found:
        x0, y0, x1, y1 = d["box"]
        assert 0 <= x0 <= x1 <= page.width and 0 <= y0 <= y1 <= page.height


def test_sidecar_mismatch_is_reported(tmp_path):
    from model import CheckpointError, build_model, save_checkpoint, verify_sidecar

    path = str(tmp_path / "m.pth")
    save_checkpoint(path, build_model("ssdlite320_mobilenet_v3_large", init="scratch"),
                    "ssdlite320_mobilenet_v3_large", "scratch", 320)
    with open(path + ".sha256", "w") as f:
        f.write("0" * 64 + "  m.pth\n")
    with pytest.raises(CheckpointError):
        verify_sidecar(path)


def test_vgg_builds_offline():
    from model import build_model

    model = build_model("ssd300_vgg16", init=None).eval()
    with torch.inference_mode():
        out = model([torch.rand(3, 300, 300)])[0]
    assert set(out) == {"boxes", "scores", "labels"}


def test_training_smoke(tmp_path):
    import make_samples
    import train

    train_dir, val_dir = tmp_path / "train", tmp_path / "val"
    assert make_samples.main(["--split", "train", "--count", "4", "--output-dir", str(train_dir), "--render"]) == 0
    assert make_samples.main(["--split", "val", "--count", "2", "--output-dir", str(val_dir), "--render"]) == 0
    out = tmp_path / "w" / "smoke.pth"
    assert train.main(["--train-dir", str(train_dir), "--val-dir", str(val_dir), "--output", str(out),
                       "--epochs", "1", "--batch-size", "2", "--max-steps", "2"]) == 0
    assert out.exists() and (tmp_path / "w" / "smoke.pth.sha256").exists() and (tmp_path / "w" / "smoke.json").exists()
    # The saved checkpoint must load with the safe (weights_only) loader used by inference.py.
    from model import load_checkpoint, verify_sidecar

    verify_sidecar(str(out))
    _, meta = load_checkpoint(str(out))
    assert meta["arch"] == "ssdlite320_mobilenet_v3_large"

    # The viewer's exporter runs end to end on the same checkpoint.
    import json

    import export_demo

    data_dir = tmp_path / "web-data"
    assert export_demo.main(["--checkpoint", str(out), "--output-dir", str(data_dir), "--eval-pages", "3"]) == 0
    demo = json.loads((data_dir / "demo.json").read_text())
    assert demo["evaluation"]["pages"] == 3 and demo["pages"][0]["kind"] == "sample"
    for page in demo["pages"]:
        assert (data_dir / page["image"]).exists()
        assert all(d["score"] >= demo["keep_score"] for d in page["detections"])


def test_training_refuses_demo_pages(tmp_path):
    import make_samples
    import train

    assert make_samples.main(["--split", "demo", "--output-dir", str(tmp_path / "d"), "--render"]) == 0
    assert make_samples.main(["--split", "val", "--count", "1", "--output-dir", str(tmp_path / "v"), "--render"]) == 0
    assert train.main(["--train-dir", str(tmp_path / "d"), "--val-dir", str(tmp_path / "v"),
                       "--output", str(tmp_path / "x.pth"), "--epochs", "1"]) == 2
