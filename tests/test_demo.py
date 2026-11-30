"""The documented demo, end to end. Runs only when torch and the checkpoint are present."""

import json
import os
import subprocess
import sys

import pytest

from conftest import ROOT

CHECKPOINT = os.path.join(ROOT, "weights", "table-detector.pth")

pytestmark = [
    pytest.mark.skipif(not os.path.isfile(CHECKPOINT), reason="weights/table-detector.pth not present"),
]


def test_documented_command_finds_the_held_out_table(tmp_path):
    pytest.importorskip("torch")
    out = tmp_path / "out"
    for page in ("samples/table-page.png", "samples/no-table-page.png"):
        proc = subprocess.run([sys.executable, "inference.py", "--input", page, "--checkpoint",
                               "weights/table-detector.pth", "--output-dir", str(out)],
                              cwd=ROOT, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
    report = out / "evaluation.json"
    proc = subprocess.run([sys.executable, "evaluate.py", "--predictions", str(out), "--ground-truth", "samples",
                           "--report", str(report)], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    pages = {p["page"]: p for p in json.loads(report.read_text())["pages"]}
    assert pages["table-page"]["best_iou_per_table"][0] >= 0.5
    assert (out / "table-page.pred.png").exists()
