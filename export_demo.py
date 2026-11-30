"""Export the data for the browser viewer in web/: held-out pages, the model's boxes, the truth.

    python export_demo.py --checkpoint weights/table-detector.pth --output-dir web/data

Generates the test split (seeds 200000 and up, never used for training or
validation), runs the checkpoint on every page and scores it at the default
threshold. A small, fixed set of pages is copied for the viewer: the two
sample pages, one test page per table style, a page with two tables, pages
with no table, and every kind of error the model made. All boxes down to a
score of 0.05 are kept so the viewer can move the threshold.
"""

import argparse
import json
import os
import random
import shutil
import sys
import tempfile

from config import CLASSES, DEFAULT_CHECKPOINT, DEFAULT_THRESHOLD, RENDER_DPI

KEEP_SCORE = 0.05
STYLE_ORDER = ["grid", "rules", "booktabs", "zebra", "header-fill"]


def _page_result(truth, found, threshold):
    from evaluate import match

    shown = [d for d in found if d["score"] >= threshold]
    return match(shown, truth["tables_px"], 0.5)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export held-out pages and predictions for web/.")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", default="web/data")
    parser.add_argument("--eval-pages", type=int, default=300, help="test pages to score (seeds 200000 and up)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--max-errors", type=int, default=3, help="error pages to show")
    args = parser.parse_args(argv)
    if not os.path.isfile(args.checkpoint):
        print(f"error: checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 2

    from PIL import Image

    import make_samples
    from model import detect, load_checkpoint, verify_sidecar

    digest = verify_sidecar(args.checkpoint)
    model, meta = load_checkpoint(args.checkpoint)
    work = tempfile.mkdtemp(prefix="demo-")
    try:
        pages = []
        jobs = [("sample", name, seed, n) for name, (seed, n) in make_samples.DEMO_PAGES.items()]
        base = make_samples.SPLIT_SEED_BASE["test"]
        for i in range(args.eval_pages):
            seed = base + i
            n = make_samples._train_tables(random.Random(seed * 7919 + 1))
            jobs.append(("test", f"test-{i:05d}", seed, n))
        for kind, name, seed, n in jobs:
            truth = make_samples.write_sample(work, name, seed, n, True, RENDER_DPI)
            with Image.open(os.path.join(work, truth["image"])) as im:
                page = im.convert("RGB")
            found = [d for d in detect(model, page, meta["image_size"], KEEP_SCORE) if d["label"] == "table"]
            result = _page_result(truth, found, args.threshold)
            pages.append({"kind": kind, "name": name, "truth": truth, "found": found, "result": result})

        test = [p for p in pages if p["kind"] == "test"]
        tp = sum(p["result"]["true_positives"] for p in test)
        fp = sum(p["result"]["false_positives"] for p in test)
        fn = sum(p["result"]["false_negatives"] for p in test)
        ious = [v for p in test for v in p["result"]["best_iou_per_table"]]
        by_style = {}
        for p in test:
            for style, best in zip(p["truth"]["table_styles"], p["result"]["best_iou_per_table"]):
                s = by_style.setdefault(style, {"tables": 0, "found": 0})
                s["tables"] += 1
                s["found"] += int(best >= 0.5)
        evaluation = {
            "pages": len(test), "seeds": [base, base + len(test) - 1],
            "tables": tp + fn, "table_free_pages": sum(1 for p in test if not p["truth"]["tables_px"]),
            "true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
            "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
            "mean_best_iou": round(sum(ious) / len(ious), 4) if ious else 0.0,
            "score_threshold": args.threshold, "iou_threshold": 0.5,
            "by_style": {k: by_style[k] for k in STYLE_ORDER if k in by_style},
        }

        chosen, seen = [], set()

        def take(page, label):
            if page["name"] not in seen:
                seen.add(page["name"])
                chosen.append((page, label))

        for p in pages:
            if p["kind"] == "sample":
                take(p, "Sample page")
        clean = [p for p in test if not p["result"]["false_positives"] and not p["result"]["false_negatives"]]
        for style in STYLE_ORDER:
            for p in clean:
                if p["truth"]["table_styles"] == [style]:
                    take(p, style)
                    break
        for p in clean:
            if len(p["truth"]["tables_px"]) == 2:
                take(p, "two-tables")
                break
        for p in [p for p in clean if not p["truth"]["tables_px"]][:1]:
            take(p, "no-table")
        errors = [p for p in test if p["result"]["false_positives"] or p["result"]["false_negatives"]]
        for p in errors[: args.max_errors]:
            take(p, "missed" if p["result"]["false_negatives"] else "false-alarm")

        os.makedirs(os.path.join(args.output_dir, "pages"), exist_ok=True)
        shown = []
        for page, label in chosen:
            truth = page["truth"]
            shutil.copyfile(os.path.join(work, truth["image"]),
                            os.path.join(args.output_dir, "pages", truth["image"]))
            shown.append({
                "id": page["name"], "kind": page["kind"], "label": label, "seed": truth["generator"]["seed"],
                "image": f"pages/{truth['image']}", "size": truth["image_size"],
                "styles": truth["table_styles"], "truth": truth["tables_px"],
                "detections": [{"box": d["box"], "score": d["score"]} for d in page["found"]],
            })
        out = {
            "model": {"arch": meta["arch"], "image_size": meta["image_size"], "init": meta["init"],
                      "sha256": digest, "classes": CLASSES[1:]},
            "render_dpi": RENDER_DPI, "keep_score": KEEP_SCORE, "default_threshold": args.threshold,
            "evaluation": evaluation, "errors_found": len(errors), "pages": shown,
        }
        with open(os.path.join(args.output_dir, "demo.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
            f.write("\n")
        print(f"test pages {evaluation['pages']}: precision {evaluation['precision']}, recall {evaluation['recall']}, "
              f"mean IoU {evaluation['mean_best_iou']}; {len(errors)} page(s) with errors; "
              f"{len(shown)} pages exported to {args.output_dir}")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
