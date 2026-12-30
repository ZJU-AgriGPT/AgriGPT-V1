"""Reference evaluation conventions for English answers. No model calls."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

if __package__:
    from .score import load
else:
    from score import load

DIMENSIONS = ("correctness", "match_ability", "fluency", "coherence", "relevance",
              "logical_consistency", "completeness")
TEMPLATE = Path(__file__).resolve().parents[1] / "prompts" / "judge.txt"


def require_ids(expected, actual, label):
    missing = set(expected) - set(actual)
    unknown = set(actual) - set(expected)
    if missing or unknown:
        raise ValueError(f"{label}: {len(missing)} missing ids and {len(unknown)} unknown ids")


def join(references, predictions):
    refs = load(references, "answer")
    preds = load(predictions, "prediction")
    require_ids(refs, preds, "predictions")
    eligible = {uid: (row, preds[uid]["prediction"]) for uid, row in refs.items()
                if row["answer"].strip()}
    coverage = dict(references=len(refs), predictions=len(preds), eligible=len(eligible),
                    blank_references=len(refs) - len(eligible),
                    blank_predictions=sum(not p["prediction"].strip() for p in preds.values()))
    return eligible, coverage


def lexical(rows):
    from nltk.translate.meteor_score import single_meteor_score
    from rouge_score.rouge_scorer import RougeScorer
    from sacrebleu.metrics import BLEU

    references = [row["answer"].strip() for row, _ in rows.values()]
    hypotheses = [text.strip() for _, text in rows.values()]
    bleu = BLEU(tokenize="13a", lowercase=False, smooth_method="exp", effective_order=False)
    score = bleu.corpus_score(hypotheses, [references]).score
    names = ["rouge1", "rouge2", "rougeL"]
    rouge = RougeScorer(names, use_stemmer=True)
    sums = dict.fromkeys(names, 0.0)
    sums["meteor"] = 0.0
    for ref, hyp in zip(references, hypotheses):
        if hyp:
            sums["meteor"] += single_meteor_score(ref.split(), hyp.split())
            for name, val in rouge.score(ref, hyp).items():
                sums[name] += val.fmeasure
    return {"bleu": score, "bleu_signature": str(bleu.get_signature()),
            **{key: 100 * val / len(rows) for key, val in sums.items()}}


def export_prompts(rows, output):
    template = TEMPLATE.read_text(encoding="utf-8").rstrip()
    for uid, (row, _) in rows.items():
        if not isinstance(row.get("problem"), str) or not row["problem"].strip():
            raise ValueError(f"{uid}: missing question")
    with output.open("x", encoding="utf-8") as dest:
        for uid, (row, text) in rows.items():
            prompt = template.format_map({"question": row["problem"], "standard answer": row["answer"],
                                          "model-generated answer": text})
            print(json.dumps({"id": uid, "prompt": prompt}, ensure_ascii=False), file=dest)
    return {"exported": len(rows)}


def vector(row, field, maximum):
    values = row.get(field)
    if not isinstance(values, list) or len(values) != len(DIMENSIONS):
        raise ValueError(f"{row['id']}: expected seven {field}")
    if any(type(x) not in (int, float) or not (0 <= x <= maximum) or not math.isfinite(x)
           for x in values):
        raise ValueError(f"{row['id']}: {field} must be numbers in [0,{maximum}]")
    return values


def judge(rows, ratings):
    supplied = load(ratings, "id")
    require_ids(rows, supplied, "ratings")
    totals, individual = [], []
    for uid in rows:
        scores = vector(supplied[uid], "scores", 5)
        confidences = vector(supplied[uid], "confidences", 1)
        totals.append(sum(s * c for s, c in zip(scores, confidences)))
        individual.append(scores)
    return {"mean_weighted_sum": mean(totals),
            "mean_raw_scores": dict(zip(DIMENSIONS, map(mean, zip(*individual))))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["lexical", "prompts", "judge"])
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New prompt JSONL file for prompts mode")
    parser.add_argument("--ratings", type=Path, help="Score and confidence JSONL file for judge mode")
    args = parser.parse_args()
    if bool(args.output) != (args.mode == "prompts") or bool(args.ratings) != (args.mode == "judge"):
        parser.error("Use --output only and always for prompts, --ratings only and always for judge")
    rows, coverage = join(args.references, args.predictions)
    if not rows:
        parser.error(f"No eligible pairs. Coverage: {coverage}")
    if args.mode == "lexical":
        result = lexical(rows)
    elif args.mode == "prompts":
        result = export_prompts(rows, args.output)
    else:
        result = judge(rows, args.ratings)
    print(json.dumps(dict(protocol="reference", mode=args.mode, coverage=coverage, result=result), indent=2))


if __name__ == "__main__":
    main()
