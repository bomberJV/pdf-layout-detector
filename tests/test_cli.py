"""Failure paths of inference.py. These run without PyTorch or weights."""

import os
import subprocess
import sys

import pytest

from conftest import ROOT

CANARY = "canary-value-3f9c1e"
MADE_UP = "weights/no-such-checkpoint-5b2e.pth"


def run(*args):
    env = dict(os.environ, RELEASE_TEST_CANARY=CANARY)
    proc = subprocess.run([sys.executable, "inference.py", *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
    return proc.returncode, proc.stdout + proc.stderr


def assert_clean(output):
    assert "Traceback" not in output
    assert CANARY not in output
    assert ROOT not in output
    assert os.path.expanduser("~") not in output
    assert "Shipment" not in output  # page text never appears in errors


def test_missing_checkpoint():
    code, out = run("--input", "samples/table-page.png", "--checkpoint", MADE_UP, "--output-dir", "out-test")
    assert code == 2
    assert f"checkpoint not found: {MADE_UP}" in out and "weights/README.md" in out
    assert_clean(out)
    assert not os.path.exists(os.path.join(ROOT, "out-test"))


def test_missing_input():
    code, out = run("--input", "samples/no-such-page-81ad.png", "--checkpoint", MADE_UP)
    assert code == 2 and "input not found: samples/no-such-page-81ad.png" in out
    assert_clean(out)


def test_pdf_input_points_to_renderer():
    code, out = run("--input", "samples/table-page.pdf", "--checkpoint", MADE_UP)
    assert code == 2 and "render_pdf.py" in out
    assert_clean(out)


def test_unsupported_file_type():
    code, out = run("--input", "samples/table-page.json")
    assert code == 2 and "unsupported input type" in out
    assert_clean(out)


def test_existing_flags_still_parse():
    code, out = run("-i", "samples/table-page.png", "--imgsz", "320", "--threshold", "0.4", "--checkpoint", MADE_UP)
    assert code == 2 and "checkpoint not found" in out


@pytest.mark.parametrize("flag", [["--threshold", "1.5"], ["--imgsz", "8"]])
def test_bad_values_rejected(flag):
    code, out = run("--input", "samples/table-page.png", *flag)
    assert code == 2 and "must be between" in out


def test_without_torch_exit_code(tmp_path):
    try:
        import torch  # noqa: F401
    except ImportError:
        fake = tmp_path / "present.pth"
        fake.write_bytes(b"x")
        code, out = run("--input", "samples/table-page.png", "--checkpoint", str(fake))
        assert code == 3 and "PyTorch is not installed" in out
        assert_clean(out)
    else:
        pytest.skip("torch is installed")


def test_corrupt_checkpoint(tmp_path):
    pytest.importorskip("torch")
    bad = tmp_path / "corrupt.pth"
    bad.write_bytes(b"not a checkpoint " * 64)
    code, out = run("--input", "samples/table-page.png", "--checkpoint", str(bad), "--output-dir", str(tmp_path / "o"))
    assert code == 2 and "cannot read checkpoint" in out
    assert "Traceback" not in out and CANARY not in out
