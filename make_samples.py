"""Generate synthetic PDF pages with fictional content and known table boxes.

    python make_samples.py --split demo --output-dir samples --render
    python make_samples.py --split train --count 600 --output-dir data/train --render
    python make_samples.py --split val --count 120 --output-dir data/val --render

Every page is drawn from a seed, so the same command always writes the same
bytes. Each page gets ``name.pdf`` and ``name.json`` (table boxes in PDF
points, top-left origin). With ``--render`` it also gets ``name.png`` and a
Pascal VOC ``name.xml`` with the boxes in pixels.

Seed ranges never overlap, so the demo pages are held out from training.
All names, codes and figures are invented.
"""

import argparse
import json
import os
import random
import sys

from config import RENDER_DPI

GENERATOR_VERSION = 1
PAGE_W, PAGE_H = 612.0, 792.0  # US Letter, points
MARGIN = 54.0
FOOTER = "Synthetic sample page. All names, codes and figures are fictional."

SPLIT_SEED_BASE = {"train": 0, "val": 100_000, "test": 200_000}
SPLIT_LIMIT = 100_000
# name: (seed, number of tables)
DEMO_PAGES = {"table-page": (300_001, 1), "no-table-page": (300_002, 0)}

WORDS = (
    "account active adjust amber annual archive balance basin batch beacon "
    "border branch bridge budget cabinet canal canvas carbon cedar channel "
    "circuit coastal column compass copper corner cotton crane current delta "
    "depot desk district dock draft east echo engine estimate falcon field "
    "filter flint forest frame freight garden gate glacier granite harbor "
    "hollow index inland island ivory junction kettle lantern ledger level "
    "linen maple margin marker meadow metric mill mineral north oak orbit "
    "orchard outline packet panel parcel pine plain plate pocket quarry "
    "quartz rail range record reef relay ridge river route saddle schedule "
    "season sector signal silver slate south spring station stone summit "
    "supply survey timber total tower trail transit valley vector west willow "
    "window winter yard"
).split()
SYLLABLES = "bra cor del fen gal hal ith jor kel lun mar nev ost pel quin ros sal tor ven wyn zel".split()
ORG_SUFFIXES = ["Logistics", "Supply", "Works", "Analytics", "Freight", "Instruments"]
TITLES = ["Quarterly Summary", "Shipment Report", "Inventory Review", "Field Survey Notes",
          "Route Schedule", "Batch Measurements", "Operations Update"]
REGIONS = ["North", "South", "East", "West", "Central", "Coastal", "Inland"]
STATUSES = ["Open", "Closed", "Pending", "Shipped", "On hold", "Received"]


def _fake_name(rng):
    return "".join(rng.choice(SYLLABLES) for _ in range(rng.randint(2, 3))).capitalize()


def _phrase(rng, lo, hi):
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(lo, hi)))


def _sentence(rng):
    return _phrase(rng, 6, 16).capitalize() + "."


# Column generators: (header, value function, right-aligned)
COLUMNS = [
    ("Item", lambda r: _phrase(r, 1, 2).title(), False),
    ("Code", lambda r: f"{r.choice('ABCDEFGHJKMNPQRSTVWXYZ')}{r.choice('ABCDEFGHJKMNPQRSTVWXYZ')}-{r.randint(1000, 9999)}", False),
    ("Qty", lambda r: str(r.randint(1, 480)), True),
    ("Unit price", lambda r: f"{r.uniform(0.5, 900):,.2f}", True),
    ("Total", lambda r: f"{r.uniform(10, 90000):,.2f}", True),
    ("Date", lambda r: f"2031-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}", False),
    ("Region", lambda r: r.choice(REGIONS), False),
    ("Status", lambda r: r.choice(STATUSES), False),
    ("Rate", lambda r: f"{r.uniform(0, 99):.1f}%", True),
    ("Count", lambda r: str(r.randint(0, 9999)), True),
    ("Width (mm)", lambda r: f"{r.uniform(5, 400):.1f}", True),
    ("Notes", lambda r: _phrase(r, 1, 3), False),
]
STYLES = ["grid", "rules", "booktabs", "zebra", "header-fill"]


class _Page:
    def __init__(self, canvas, rng):
        from reportlab.pdfbase.pdfmetrics import stringWidth

        self.c = canvas
        self.rng = rng
        self.width = stringWidth
        self.y = PAGE_H - MARGIN  # reportlab origin is bottom-left
        self.left = MARGIN
        self.content_w = PAGE_W - 2 * MARGIN
        self.bottom = MARGIN + 18  # keep clear of the footer

    def header(self):
        c, rng = self.c, self.rng
        org = f"{_fake_name(rng)} {rng.choice(ORG_SUFFIXES)}"
        c.setFillGray(0)
        c.setFont("Helvetica-Bold", 15)
        c.drawString(self.left, self.y - 15, rng.choice(TITLES))
        c.setFont("Helvetica", 9)
        c.setFillGray(0.35)
        c.drawString(self.left, self.y - 29, f"{org}  ·  Period {rng.randint(1, 4)}, 2031")
        c.setFillGray(0)
        self.y -= 38
        if rng.random() < 0.5:  # a lone rule: a line that is not a table
            c.setLineWidth(0.8)
            c.line(self.left, self.y, self.left + self.content_w, self.y)
            self.y -= 10

    def paragraph(self, sentences):
        from reportlab.lib.utils import simpleSplit

        size = self.rng.choice([9, 9.5, 10, 10.5])
        leading = size * 1.3
        text = " ".join(_sentence(self.rng) for _ in range(sentences))
        lines = simpleSplit(text, "Helvetica", size, self.content_w)
        room = int((self.y - self.bottom) // leading)
        if room <= 0:
            return False
        self.c.setFont("Helvetica", size)
        for line in lines[:room]:
            self.y -= leading
            self.c.drawString(self.left, self.y, line)
        self.y -= leading * 0.8
        return True

    def table(self, min_rows=3):
        """Draw a table if one fits; return its box in top-left points, or None."""
        c, rng = self.c, self.rng
        size = rng.choice([8, 8.5, 9, 9.5])
        pad = rng.uniform(4, 7)
        row_h = size + rng.uniform(5, 9)
        cols = rng.sample(COLUMNS, rng.randint(2, 6))
        style = rng.choice(STYLES)

        avail = self.y - self.bottom - 6
        rows = min(rng.randint(3, 12), int(avail // row_h) - 1)
        if rows < min_rows:
            return None
        cells = [[fn(rng) for _, fn, _ in cols] for _ in range(rows)]
        headers = [h for h, _, _ in cols]

        natural = []
        for j, h in enumerate(headers):
            w = self.width(h, "Helvetica-Bold", size)
            for row in cells:
                w = max(w, self.width(row[j], "Helvetica", size))
            natural.append(w + 2 * pad)
        if sum(natural) > self.content_w:
            return None
        table_w = min(self.content_w, sum(natural) * rng.uniform(1.0, 1.35))
        if rng.random() < 0.3:
            table_w = self.content_w
        extra = (table_w - sum(natural)) / len(natural)
        widths = [w + extra for w in natural]
        x0 = self.left if rng.random() < 0.6 else self.left + (self.content_w - table_w) / 2
        x1 = x0 + table_w
        top = self.y - 4
        n = rows + 1
        bottom = top - n * row_h
        lw = rng.choice([0.5, 0.75, 1.0])
        thick = lw * 1.8

        c.setLineWidth(lw)
        c.setStrokeGray(0)
        if style == "zebra":
            c.setFillGray(0.9)
            for i in range(1, n, 2):
                c.rect(x0, top - (i + 1) * row_h, table_w, row_h, stroke=0, fill=1)
            c.line(x0, top - row_h, x1, top - row_h)
        elif style == "header-fill":
            c.setFillGray(0.82)
            c.rect(x0, top - row_h, table_w, row_h, stroke=0, fill=1)
            c.setStrokeGray(0.45)
        c.setFillGray(0)

        if style in ("grid", "header-fill"):
            c.rect(x0, bottom, table_w, n * row_h, stroke=1, fill=0)
            for i in range(1, n):
                c.line(x0, top - i * row_h, x1, top - i * row_h)
            x = x0
            for w in widths[:-1]:
                x += w
                c.line(x, top, x, bottom)
        elif style == "rules":
            for i in range(0, n + 1):
                c.line(x0, top - i * row_h, x1, top - i * row_h)
        elif style == "booktabs":
            c.setLineWidth(thick)
            c.line(x0, top, x1, top)
            c.line(x0, bottom, x1, bottom)
            c.setLineWidth(lw)
            c.line(x0, top - row_h, x1, top - row_h)
        c.setStrokeGray(0)

        baseline = (row_h - size) / 2 + size * 0.22
        for i, row in enumerate([headers] + cells):
            font = "Helvetica-Bold" if i == 0 else "Helvetica"
            c.setFont(font, size)
            y = top - (i + 1) * row_h + baseline
            x = x0
            for j, text in enumerate(row):
                if cols[j][2]:
                    c.drawRightString(x + widths[j] - pad, y, text)
                else:
                    c.drawString(x + pad, y, text)
                x += widths[j]

        self.y = bottom - row_h
        e = (thick if style == "booktabs" else lw) / 2
        box = [round(x0 - e, 2), round(PAGE_H - top - e, 2), round(x1 + e, 2), round(PAGE_H - bottom + e, 2)]
        return box, style

    def footer(self):
        self.c.setFont("Helvetica-Oblique", 7)
        self.c.setFillGray(0.4)
        self.c.drawString(self.left, MARGIN - 20, FOOTER)
        self.c.setFillGray(0)


def generate_page(pdf_path, seed, n_tables):
    """Write one PDF page and return its ground truth as a dict."""
    from reportlab.pdfgen import canvas as rl_canvas

    rng = random.Random(seed)
    c = rl_canvas.Canvas(pdf_path, pagesize=(PAGE_W, PAGE_H), invariant=1, pageCompression=1)
    c.setTitle("Synthetic table-detection sample")
    c.setAuthor("pdf-layout-detector")
    c.setCreator("pdf-layout-detector make_samples.py")
    c.setSubject("Fictional content")
    page = _Page(c, rng)
    page.header()
    tables, styles = [], []
    for _ in range(n_tables):
        page.paragraph(rng.randint(1, 4))
        placed = page.table()
        if placed:
            tables.append(placed[0])
            styles.append(placed[1])
    while page.paragraph(rng.randint(2, 5)):
        pass
    page.footer()
    c.showPage()
    c.save()
    if len(tables) != n_tables and n_tables <= 1:
        raise RuntimeError(f"seed {seed}: placed {len(tables)} of {n_tables} tables")
    return {
        "file": os.path.basename(pdf_path),
        "page_size_pt": [PAGE_W, PAGE_H],
        "coordinates": "PDF points, origin at top-left, y increases downward",
        "tables_pt": tables,
        "table_styles": styles,
        "fictional": True,
        "generator": {"name": "make_samples.py", "version": GENERATOR_VERSION, "seed": seed},
    }


def write_truth_overlay(output_dir, name, truth):
    """Write ``name.truth.png``: the page with its known table boxes, labelled as ground truth."""
    from PIL import Image

    from overlay import TRUTH_COLOR, draw_boxes, draw_legend

    with Image.open(os.path.join(output_dir, truth["image"])) as im:
        page = draw_boxes(im, truth["tables_px"], TRUTH_COLOR, ["ground truth"] * len(truth["tables_px"]),
                          dashed=True, label_below=True)
    page = draw_legend(page, [("Ground truth from the generator (not a model prediction)", TRUTH_COLOR, True)])
    page.save(os.path.join(output_dir, f"{name}.truth.png"), format="PNG", optimize=True)


def _train_tables(rng):
    r = rng.random()
    return 0 if r < 0.15 else (1 if r < 0.75 else 2)


def write_sample(output_dir, name, seed, n_tables, render, dpi):
    from xml_tools import write_voc

    pdf_path = os.path.join(output_dir, f"{name}.pdf")
    truth = generate_page(pdf_path, seed, n_tables)
    if render:
        from render_pdf import render_to_dir
        from PIL import Image

        (png_path,) = render_to_dir(pdf_path, output_dir, dpi)
        with Image.open(png_path) as im:
            w, h = im.size
        sx, sy = w / PAGE_W, h / PAGE_H
        boxes = [[round(x0 * sx, 1), round(y0 * sy, 1), round(x1 * sx, 1), round(y1 * sy, 1)]
                 for x0, y0, x1, y1 in truth["tables_pt"]]
        truth.update({"image": os.path.basename(png_path), "image_size": [w, h],
                      "render_dpi": dpi, "tables_px": boxes})
        write_voc(os.path.join(output_dir, f"{name}.xml"), os.path.basename(png_path), w, h, boxes)
    with open(os.path.join(output_dir, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(truth, f, indent=2)
        f.write("\n")
    return truth


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate synthetic PDF pages with known table boxes.")
    parser.add_argument("--split", choices=["demo", *SPLIT_SEED_BASE], required=True)
    parser.add_argument("--count", type=int, default=0, help="pages to generate (not used for demo)")
    parser.add_argument("--start", type=int, default=0, help="first index within the split")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--render", action="store_true", help="also write PNG and VOC XML")
    parser.add_argument("--dpi", type=int, default=RENDER_DPI)
    args = parser.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.split == "demo":
        for name, (seed, n) in DEMO_PAGES.items():
            truth = write_sample(args.output_dir, name, seed, n, args.render, args.dpi)
            print(os.path.join(args.output_dir, f"{name}.pdf"))
            if args.render and truth["tables_px"]:
                write_truth_overlay(args.output_dir, name, truth)
        return 0

    if args.count <= 0 or args.start < 0 or args.start + args.count > SPLIT_LIMIT:
        print(f"error: need 0 < --count and --start + --count <= {SPLIT_LIMIT}", file=sys.stderr)
        return 2
    base = SPLIT_SEED_BASE[args.split]
    for i in range(args.start, args.start + args.count):
        seed = base + i
        n = _train_tables(random.Random(seed * 7919 + 1))
        write_sample(args.output_dir, f"{args.split}-{i:05d}", seed, n, args.render, args.dpi)
    print(f"wrote {args.count} {args.split} pages to {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
