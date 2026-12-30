"""Scores the OCR pipeline against samples with known text.

    python evaluate.py data/test            # reading and flagging
    python evaluate.py data/dev --fast      # reading only, no language model

- Character error rate: edits needed to fix the text / its length (lower is better).
- Words read correctly: share of printed words read exactly right.
- Flag recall: share of misread words that were flagged.
- Flag precision: share of flagged words that really were misread.
"""
import argparse
import difflib
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial

os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # one Tesseract thread per worker
sys.path.insert(0, os.environ.get("BACKEND_DIR", os.path.join(os.path.dirname(__file__), "../../backend")))


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def correct_positions(read, printed):
    """Indices of read words that match the printed text, in order."""
    matcher = difflib.SequenceMatcher(None, read, printed, autojunk=False)
    return {i for block in matcher.get_matching_blocks() for i in range(block.a, block.a + block.size)}


def score(directory, fast, item):
    from app.services import field_extraction, fusion, ml_context, ocr_service, pipeline, preprocessing

    name, truth = item
    path = os.path.join(directory, name)
    if fast:
        def no_model(*args, **kwargs):
            raise RuntimeError("skipped")

        ml_context.batch_token_surprisal = no_model
        pipeline.logger.disabled = True
    # Suggestions aren't scored, and are the slowest part.
    ml_context.batch_top_k_predictions = lambda *args, **kwargs: {}
    fields = pipeline.process_document(path)["fields"]
    read = [f["token"] for f in fields]
    printed = " ".join(truth["lines"]).split()
    right = correct_positions(read, printed)
    flagged = {i for i, f in enumerate(fields) if f["fused_error_score"] >= fusion.REVIEW_THRESHOLD}
    wrong = set(range(len(read))) - right
    return truth["kind"], name, {
        "edits": edit_distance(" ".join(read), " ".join(printed)),
        "chars": len(" ".join(printed)),
        "right": len(right),
        "printed": len(printed),
        "flagged": len(flagged),
        "wrong": len(wrong),
        "caught": len(flagged & wrong),
    }, " ".join(read)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--fast", action="store_true", help="skip the language model")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--show", action="store_true", help="print what was read")
    parser.add_argument("--kind", help="score one kind of image, e.g. hard_photo")
    args = parser.parse_args()
    with open(os.path.join(args.directory, "truth.json")) as f:
        truth = json.load(f)
    if args.kind:
        truth = {name: t for name, t in truth.items() if t["kind"] == args.kind}

    totals = defaultdict(lambda: defaultdict(int))
    with ProcessPoolExecutor(args.workers) as pool:
        for kind, name, counts, read in pool.map(partial(score, args.directory, args.fast), truth.items()):
            for group in (kind, "ALL"):
                for key, value in counts.items():
                    totals[group][key] += value
            if args.show:
                print(f"{name} {counts['right']}/{counts['printed']}: {read}")

    print(f"{'':12}{'char errors':>12}{'words right':>12}{'flags/doc':>11}{'recall':>8}{'precision':>10}")
    for group in ("scan", "photo", "hard_photo", "cluttered", "ALL"):
        t = totals[group]
        if not t["printed"]:
            continue
        documents = sum(1 for v in truth.values() if group in (v["kind"], "ALL"))
        recall = f"{t['caught'] / t['wrong']:.0%}" if t["wrong"] else "-"
        precision = f"{t['caught'] / t['flagged']:.0%}" if t["flagged"] else "-"
        print(
            f"{group:12}{t['edits'] / t['chars']:>12.1%}{t['right'] / t['printed']:>12.1%}"
            f"{t['flagged'] / documents:>11.1f}{recall:>8}{precision:>10}"
        )


if __name__ == "__main__":
    main()
