import os

from PIL import Image

import render_pdf
from conftest import ROOT


def test_render_letter_page_at_100_dpi(tmp_path):
    (path,) = render_pdf.render_to_dir(os.path.join(ROOT, "samples", "table-page.pdf"), str(tmp_path), 100)
    with Image.open(path) as im:
        assert im.size == (850, 1100)
        assert im.mode == "L"
        assert not (set(im.info) - {"dpi", "gamma"})


def test_cli_rejects_non_pdf(tmp_path, capsys):
    assert render_pdf.main([os.path.join(ROOT, "README.md"), "--output-dir", str(tmp_path)]) == 2
    assert "not a PDF" in capsys.readouterr().err
