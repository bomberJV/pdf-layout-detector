"""Render PDF pages to grayscale PNG images.

    python render_pdf.py samples/table-page.pdf --output-dir out

A one-page PDF ``name.pdf`` becomes ``name.png``; a longer PDF becomes
``name-p1.png``, ``name-p2.png`` and so on. The PNGs carry no text metadata.
"""

import argparse
import os
import sys

from config import RENDER_DPI


def render_pdf(pdf_path, dpi=RENDER_DPI):
    """Return one grayscale PIL image per page."""
    import pypdfium2 as pdfium

    images = []
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        for index in range(len(pdf)):
            page = pdf[index]
            bitmap = page.render(scale=dpi / 72.0, grayscale=True)
            images.append(bitmap.to_pil().convert("L"))
            page.close()
    finally:
        pdf.close()
    return images


def page_png_names(pdf_path, page_count):
    stem = os.path.splitext(os.path.basename(pdf_path))[0]
    if page_count == 1:
        return [f"{stem}.png"]
    return [f"{stem}-p{n}.png" for n in range(1, page_count + 1)]


def render_to_dir(pdf_path, output_dir, dpi=RENDER_DPI):
    """Render every page of ``pdf_path`` into ``output_dir``; return the paths."""
    os.makedirs(output_dir, exist_ok=True)
    images = render_pdf(pdf_path, dpi)
    paths = []
    for image, name in zip(images, page_png_names(pdf_path, len(images))):
        path = os.path.join(output_dir, name)
        image.save(path, format="PNG", optimize=True)
        paths.append(path)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf", help="PDF file, or a directory of PDF files")
    parser.add_argument("--output-dir", default=".", help="where to write PNGs")
    parser.add_argument("--dpi", type=int, default=RENDER_DPI, help=f"render resolution (default {RENDER_DPI})")
    args = parser.parse_args(argv)

    if os.path.isdir(args.pdf):
        pdfs = sorted(os.path.join(args.pdf, f) for f in os.listdir(args.pdf) if f.lower().endswith(".pdf"))
    elif os.path.isfile(args.pdf) and args.pdf.lower().endswith(".pdf"):
        pdfs = [args.pdf]
    else:
        print(f"error: not a PDF file or directory: {args.pdf}", file=sys.stderr)
        return 2
    if not pdfs:
        print(f"error: no PDF files in {args.pdf}", file=sys.stderr)
        return 2

    for pdf in pdfs:
        for path in render_to_dir(pdf, args.output_dir, args.dpi):
            print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
