"""Compare table predictions with the generator's ground truth.

    python evaluate.py --predictions out --ground-truth samples --report out/evaluation.json

For every ``name.json`` ground-truth file in ``--ground-truth`` that has a
``name.predictions.json`` in ``--predictions``, predictions are matched to
true tables greedily by score at the IoU threshold. The command exits 1 if
any true table is unmatched, and 2 if nothing could be compared. False
positives are reported; add ``--fail-on-false-positive`` to make them fail.
With ``--overlay`` it also writes ``name.compare.png`` showing both sets of
boxes, labelled separately.
"""

import argparse
import json
import os
import sys

PRED_SUFFIX = ".predictions.json"


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def match(predictions, truths, iou_threshold=0.5):
    """Greedy one-to-one matching, highest score first.

    ``predictions`` are dicts with ``box`` and ``score``; ``truths`` are boxes.
    Returns tp/fp/fn counts, the best IoU any prediction reaches for each true
    table, and the IoU of each prediction's match (None for a false positive).
    """
    order = sorted(range(len(predictions)), key=lambda i: -predictions[i]["score"])
    taken = set()
    matched_iou = [None] * len(predictions)
    for i in order:
        best, best_j = 0.0, None
        for j, t in enumerate(truths):
            if j in taken:
                continue
            v = iou(predictions[i]["box"], t)
            if v > best:
                best, best_j = v, j
        if best_j is not None and best >= iou_threshold:
            taken.add(best_j)
            matched_iou[i] = round(best, 4)
    best_per_truth = [round(max((iou(p["box"], t) for p in predictions), default=0.0), 4) for t in truths]
    tp = len(taken)
    return {
        "true_positives": tp,
        "false_positives": len(predictions) - tp,
        "false_negatives": len(truths) - tp,
        "best_iou_per_table": best_per_truth,
        "prediction_match_iou": matched_iou,
    }


def evaluate_dir(pred_dir, truth_dir, iou_threshold=0.5, overlay=False):
    pages = []
    for name in sorted(os.listdir(truth_dir)):
        if not name.endswith(".json") or name.endswith(PRED_SUFFIX):
            continue
        stem = name[:-5]
        pred_path = os.path.join(pred_dir, stem + PRED_SUFFIX)
        if not os.path.isfile(pred_path):
            continue
        with open(os.path.join(truth_dir, name), encoding="utf-8") as f:
            truth = json.load(f)
        with open(pred_path, encoding="utf-8") as f:
            pred = json.load(f)
        if "tables_px" not in truth:
            raise ValueError(f"{name}: no pixel boxes; regenerate with make_samples.py --render")
        if list(pred["image_size"]) != list(truth["image_size"]):
            raise ValueError(f"{stem}: prediction image size {pred['image_size']} "
                             f"does not match ground truth {truth['image_size']}")
        tables = [d for d in pred["detections"] if d["label"] == "table"]
        result = match(tables, truth["tables_px"], iou_threshold)
        result.update({"page": stem, "true_tables": len(truth["tables_px"]),
                       "predicted_tables": len(tables), "score_threshold": pred.get("threshold")})
        pages.append(result)
        if overlay:
            _write_compare(pred_dir, truth_dir, truth, tables, stem)
    return pages


def _write_compare(pred_dir, truth_dir, truth, tables, stem):
    from PIL import Image

    from overlay import PREDICTION_COLOR, TRUTH_COLOR, draw_boxes, draw_legend

    with Image.open(os.path.join(truth_dir, truth["image"])) as im:
        page = im.convert("RGB")
    page = draw_boxes(page, truth["tables_px"], TRUTH_COLOR, ["ground truth"] * len(truth["tables_px"]),
                      dashed=True, label_below=True)
    page = draw_boxes(page, [t["box"] for t in tables], PREDICTION_COLOR,
                      [f"predicted table {t['score']:.2f}" for t in tables])
    page = draw_legend(page, [("Ground truth (generator)", TRUTH_COLOR, True),
                              ("Model prediction", PREDICTION_COLOR, False)])
    page.save(os.path.join(pred_dir, f"{stem}.compare.png"), format="PNG", optimize=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare table predictions with ground truth.")
    parser.add_argument("--predictions", required=True, help="directory of *.predictions.json")
    parser.add_argument("--ground-truth", required=True, help="directory of make_samples.py *.json")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU needed to count a match (default 0.5)")
    parser.add_argument("--report", help="write the results to this JSON file")
    parser.add_argument("--overlay", action="store_true", help="write name.compare.png images")
    parser.add_argument("--fail-on-false-positive", action="store_true")
    args = parser.parse_args(argv)

    for label, path in (("predictions", args.predictions), ("ground truth", args.ground_truth)):
        if not os.path.isdir(path):
            print(f"error: {label} directory not found: {path}", file=sys.stderr)
            return 2
    try:
        pages = evaluate_dir(args.predictions, args.ground_truth, args.iou, args.overlay)
    except (ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not pages:
        print("error: no page has both ground truth and predictions", file=sys.stderr)
        return 2

    for p in pages:
        ious = ", ".join(f"{v:.3f}" for v in p["best_iou_per_table"]) or "-"
        print(f"{p['page']}: {p['true_tables']} true, {p['predicted_tables']} predicted; "
              f"matched {p['true_positives']}, false positives {p['false_positives']}, "
              f"missed {p['false_negatives']}; best IoU per true table: {ious}")
    summary = {
        "iou_threshold": args.iou,
        "pages": pages,
        "missed_tables": sum(p["false_negatives"] for p in pages),
        "false_positives": sum(p["false_positives"] for p in pages),
    }
    if args.report:
        os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
    failed = summary["missed_tables"] > 0 or (args.fail_on_false_positive and summary["false_positives"] > 0)
    print(f"{'FAIL' if failed else 'PASS'}: {summary['missed_tables']} missed, "
          f"{summary['false_positives']} false positive(s) at IoU >= {args.iou}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
