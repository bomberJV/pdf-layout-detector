"""Draw labelled boxes on page images (Pillow only)."""

from PIL import Image, ImageDraw, ImageFont

PREDICTION_COLOR = (220, 38, 38)   # red
TRUTH_COLOR = (22, 140, 60)        # green


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _dashed_rectangle(draw, box, color, width, dash=10, gap=6):
    x0, y0, x1, y1 = box
    for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        length = max(abs(bx - ax), abs(by - ay))
        steps = int(length // (dash + gap)) + 1
        for i in range(steps):
            s = i * (dash + gap) / length if length else 0
            e = min(1.0, (i * (dash + gap) + dash) / length) if length else 1
            draw.line((ax + (bx - ax) * s, ay + (by - ay) * s, ax + (bx - ax) * e, ay + (by - ay) * e),
                      fill=color, width=width)


def draw_boxes(image, boxes, color, labels=None, dashed=False, width=3, label_below=False):
    """Return an RGB copy of ``image`` with each box outlined and labelled."""
    out = image.convert("RGB")
    draw = ImageDraw.Draw(out)
    font = _font(15)
    for i, box in enumerate(boxes):
        if dashed:
            _dashed_rectangle(draw, box, color, width)
        else:
            draw.rectangle(box, outline=color, width=width)
        if labels:
            text = labels[i]
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
            tw, th = right - left, bottom - top
            x = box[0]
            y = box[3] + 2 if label_below else box[1] - th - 8
            if y < 0:
                y = box[1] + 2
            draw.rectangle((x, y, x + tw + 8, y + th + 6), fill=color)
            draw.text((x + 4 - left, y + 3 - top), text, fill=(255, 255, 255), font=font)
    return out


def draw_legend(image, entries):
    """Add a legend strip at the top: entries are ``(text, color, dashed)``."""
    font = _font(15)
    strip = 34
    out = Image.new("RGB", (image.width, image.height + strip), (255, 255, 255))
    out.paste(image.convert("RGB"), (0, strip))
    draw = ImageDraw.Draw(out)
    x = 12
    for text, color, dashed in entries:
        if dashed:
            _dashed_rectangle(draw, (x, 9, x + 28, 25), color, 3, dash=6, gap=4)
        else:
            draw.rectangle((x, 9, x + 28, 25), outline=color, width=3)
        draw.text((x + 36, 9), text, fill=(20, 20, 20), font=font)
        left, _, right, _ = draw.textbbox((0, 0), text, font=font)
        x += 36 + (right - left) + 28
    draw.line((0, strip - 1, out.width, strip - 1), fill=(200, 200, 200), width=1)
    return out
