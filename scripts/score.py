"""Check prediction coverage and compute two lexical diagnostics. No model judge."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load(path, field):
    rows = {}
    with path.open(encoding="utf-8-sig") as src:
        for n, line in enumerate(src, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            uid = row.get("id")
            if not isinstance(uid, str) or not uid.strip() or uid in rows:
                raise ValueError(f"{path}, line {n}: expected a unique nonblank string id")
            if not isinstance(row.get(field), str):
                raise ValueError(f"{path}, line {n}: expected a string {field}")
            rows[uid] = row
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows


def summarize(pairs):
    available = blank = blank_predictions = exact = 0
    f1 = 0.0
    for reference, prediction in pairs:
        ref = reference.casefold().split()
        blank += int(not ref)
        if prediction is None:
            continue
        pred = prediction.casefold().split()
        blank_predictions += int(not pred)
        if not ref:
            continue
        available += 1
        exact += int(pred == ref)
        matches = sum((Counter(ref) & Counter(pred)).values())
        f1 += 2 * matches / (len(ref) + len(pred))
    supplied = sum(pred is not None for _, pred in pairs)
    return {
        "references": len(pairs),
        "blank_references": blank,
        "predictions": supplied,
        "missing_predictions": len(pairs) - supplied,
        "blank_predictions": blank_predictions,
        "scored": available,
        "exact_match": exact / available if available else None,
        "token_f1": f1 / available if available else None,
    }


def evaluate(references, predictions, allow_partial=False):
    refs = load(references, "answer")
    preds = load(predictions, "prediction")
    extras = preds.keys() - refs.keys()
    if extras:
        raise ValueError(f"Unknown prediction id: {min(extras)}")
    missing = len(refs) - len(preds)
    if missing and not allow_partial:
        raise ValueError(f"{missing} predictions missing. Use --allow-partial for diagnostics on a subset.")
    groups = defaultdict(list)
    all_pairs = []
    for uid, row in refs.items():
        pair = row["answer"], preds.get(uid, {}).get("prediction")
        groups[row.get("task_type", "unspecified")].append(pair)
        all_pairs.append(pair)
    return {
        "diagnostic_only": True,
        "partial": bool(missing),
        "overall": summarize(all_pairs),
        "by_task": {task: summarize(pairs) for task, pairs in groups.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", required=True, type=Path, help="JSONL with id and answer")
    parser.add_argument("--predictions", required=True, type=Path, help="JSONL with id and prediction")
    parser.add_argument("--allow-partial", action="store_true", help="Allow missing prediction IDs")
    args = parser.parse_args()
    report = evaluate(args.references, args.predictions, args.allow_partial)
    print(json.dumps(report, ensure_ascii=False, indent=2))
