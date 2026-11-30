import hashlib
import json
import os

import numpy as np
from PIL import Image

import make_samples
from conftest import ROOT

SAMPLES = os.path.join(ROOT, "samples")


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_demo_pages_are_reproducible(tmp_path):
    assert make_samples.main(["--split", "demo", "--output-dir", str(tmp_path), "--render"]) == 0
    for name in ("table-page", "no-table-page"):
        for ext in (".pdf", ".png", ".json", ".xml"):
            assert _sha(tmp_path / f"{name}{ext}") == _sha(os.path.join(SAMPLES, name + ext)), name + ext


def test_demo_truth_boxes_sit_on_the_table_rules():
    with open(os.path.join(SAMPLES, "table-page.json")) as f:
        truth = json.load(f)
    assert len(truth["tables_px"]) == 1 and truth["fictional"] is True
    assert truth["table_styles"][0] in ("rules", "booktabs", "grid")
    page = np.asarray(Image.open(os.path.join(SAMPLES, truth["image"])).convert("L")) < 160
    x0, y0, x1, y1 = (int(round(v)) for v in truth["tables_px"][0])
    # Ruled top and bottom: full-width horizontal rules at the top and bottom edges of the box,
    # and no ink beside the box on those rows.
    for y in (y0, y1):
        rows = page[y - 2:y + 3]
        assert rows[:, x0 + 1:x1 - 1].any(axis=0).mean() > 0.98
        assert not rows[:, max(0, x0 - 30):x0 - 2].any() and not rows[:, x1 + 2:x1 + 30].any()
    # No ink in the bands just above and below the box.
    assert not page[y0 - 12:y0 - 3, x0:x1].any()
    assert not page[y1 + 3:y1 + 8, x0:x1].any()


def test_no_table_page_has_no_boxes():
    with open(os.path.join(SAMPLES, "no-table-page.json")) as f:
        truth = json.load(f)
    assert truth["tables_px"] == [] and truth["tables_pt"] == []


def test_training_pages_have_valid_boxes(tmp_path):
    assert make_samples.main(["--split", "train", "--count", "8", "--output-dir", str(tmp_path), "--render"]) == 0
    seen_tables = 0
    for name in sorted(os.listdir(tmp_path)):
        if name.endswith(".json"):
            with open(tmp_path / name) as f:
                t = json.load(f)
            w, h = t["image_size"]
            for x0, y0, x1, y1 in t["tables_px"]:
                assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
                seen_tables += 1
    assert seen_tables > 0


def test_split_seed_ranges_do_not_overlap():
    bases = sorted(make_samples.SPLIT_SEED_BASE.values())
    for a, b in zip(bases, bases[1:]):
        assert b - a >= make_samples.SPLIT_LIMIT
    for seed, _ in make_samples.DEMO_PAGES.values():
        assert seed >= bases[-1] + make_samples.SPLIT_LIMIT
