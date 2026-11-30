import json
import os

import evaluate
from conftest import ROOT


def test_iou():
    assert evaluate.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert evaluate.iou([0, 0, 10, 10], [10, 10, 20, 20]) == 0.0
    assert abs(evaluate.iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-9


def test_match_counts_false_positives():
    preds = [{"box": [0, 0, 10, 10], "score": 0.9}, {"box": [1, 1, 10, 10], "score": 0.8},
             {"box": [50, 50, 60, 60], "score": 0.7}]
    r = evaluate.match(preds, [[0, 0, 10, 10]], 0.5)
    assert (r["true_positives"], r["false_positives"], r["false_negatives"]) == (1, 2, 0)
    assert r["prediction_match_iou"] == [1.0, None, None]


def _write_pred(directory, stem, truth, detections):
    with open(os.path.join(directory, stem + ".predictions.json"), "w") as f:
        json.dump({"image_size": truth["image_size"], "threshold": 0.25, "detections": detections}, f)


def test_cli_pass_and_fail(tmp_path):
    samples = os.path.join(ROOT, "samples")
    with open(os.path.join(samples, "table-page.json")) as f:
        truth = json.load(f)
    x0, y0, x1, y1 = truth["tables_px"][0]
    good = [{"label": "table", "score": 0.9, "box": [x0 + 4, y0 + 4, x1 - 4, y1 - 4]}]
    _write_pred(tmp_path, "table-page", truth, good)
    _write_pred(tmp_path, "no-table-page", truth, [])
    report = tmp_path / "evaluation.json"
    assert evaluate.main(["--predictions", str(tmp_path), "--ground-truth", samples,
                          "--report", str(report), "--overlay"]) == 0
    assert json.loads(report.read_text())["missed_tables"] == 0
    assert (tmp_path / "table-page.compare.png").exists()

    _write_pred(tmp_path, "table-page", truth, [{"label": "table", "score": 0.9, "box": [0, 0, 50, 50]}])
    assert evaluate.main(["--predictions", str(tmp_path), "--ground-truth", samples]) == 1


def test_cli_false_positive_flag(tmp_path):
    samples = os.path.join(ROOT, "samples")
    with open(os.path.join(samples, "no-table-page.json")) as f:
        truth = json.load(f)
    _write_pred(tmp_path, "no-table-page", truth, [{"label": "table", "score": 0.3, "box": [10, 10, 90, 90]}])
    assert evaluate.main(["--predictions", str(tmp_path), "--ground-truth", samples]) == 0
    assert evaluate.main(["--predictions", str(tmp_path), "--ground-truth", samples,
                          "--fail-on-false-positive"]) == 1


def test_cli_nothing_to_compare(tmp_path):
    assert evaluate.main(["--predictions", str(tmp_path), "--ground-truth", os.path.join(ROOT, "samples")]) == 2
