"""Create a separate, schema-normalized evaluation copy. Never edits the source."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

BENCH = "ZJU-CCNT/AgriGPT_benchmark"
REV = "85fa3639ceef083140d5c8c6c28c778e97418144"
COUNTS = {
    "Extraction.json": 1005,
    "Classification.json": 1014,
    "Identification.json": 1015,
    "Transformation.json": 627,
    "Judgment.json": 1019,
    "Description.json": 1020,
    "Recommendation.json": 1012,
    "QA.json": 1011,
    "Experiment_Design.json": 1017,
    "Causal & Commonsense Reasoning.json": 1019,
    "Multi-hop QA.json": 1015,
    "Scenario-based Recommendation & Judgment.json": 1003,
    "Commonsense_Reasoning.json": 1003,
}
REPORT = "semantic_leakage_report.json"


def get_bytes(name, local):
    if local:
        return (local / name).read_bytes()
    url = f"https://huggingface.co/datasets/{BENCH}/resolve/{REV}/{quote(name)}"
    with urlopen(url, timeout=120) as response:
        return response.read()


def normalize(row, name, index):
    uid = f"{name}#{index}"
    if not isinstance(row, dict):
        raise ValueError(f"{uid}: expected an object")
    row = row.copy()
    if "probelm" in row:
        misspelled = row.pop("probelm")
        if row.get("problem") and misspelled and row["problem"] != misspelled:
            raise ValueError(f"{uid}: conflicting question fields")
        if not row.get("problem"):
            row["problem"] = misspelled
    if set(row) != {"task_type", "problem", "answer"}:
        raise ValueError(f"{uid}: unexpected fields {sorted(row)}")
    if not all(isinstance(v, str) for v in row.values()):
        raise ValueError(f"{uid}: a field is not a string")
    if not row["problem"].strip() or not row["task_type"].strip():
        raise ValueError(f"{uid}: missing question or task")
    return {"id": uid, "task_type": row["task_type"], "problem": row["problem"], "answer": row["answer"]}


def prepare(out, local=None):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    hashes, data, flagged, counts, empty = {}, {}, set(), {}, []
    typos = 0

    def read(name):
        raw = get_bytes(name, local)
        hashes[name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw.decode("utf-8-sig"))

    for name, count in COUNTS.items():
        rows = read(name)
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError(f"{name}: unexpected row count or format for {REV}")
        counts[name] = len(rows)
        for i, r in enumerate(rows):
            row = normalize(r, name, i)
            typos += int("probelm" in r)
            data[row["id"]] = row
            if not row["answer"].strip():
                empty.append(row["id"])
    report = read(REPORT)
    matches = report["matches"]
    for m in matches:
        uid = f"{m['benchmark_file']}#{m['benchmark_index']}"
        if uid not in data or data[uid]["problem"].strip().casefold() != m["benchmark_problem"].strip().casefold():
            raise ValueError(f"{uid}: overlap report no longer matches question text")
        flagged.add(uid)
    if len(data) != 12780 or len(data) != report["benchmark_count"]:
        raise ValueError("Unexpected number of questions")
    if len(flagged) != 36 or len(matches) != 38 or len({m["train_index"] for m in matches}) != 38:
        raise ValueError("Unexpected match counts for the target benchmark snapshot")
    if len(empty) != 23:
        raise ValueError("Unexpected number of blank answers for this release")
    summary = dict(origin=BENCH if local is None else "local", revision=REV if local is None else None,
                   source_sha256=hashes, counts=counts, items=len(data), fixed_keys=typos,
                   empty_answer_ids=empty, flagged_benchmark_ids=sorted(flagged),
                   flagged_train_rows=len({m["train_index"] for m in matches}))
    (out / "data").mkdir(parents=True, exist_ok=False)
    with (out / "data/test.jsonl").open("x", encoding="utf8") as f:
        for row in data.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"{len(data)} questions, {typos} field fixes, {len(empty)} blank answers, "
          f"{len(flagged)} flagged question IDs. No rows removed.")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, help="Local copy of the 13 task files and report. Default: pinned HF download.")
    ap.add_argument("--out", default=Path("prepared"), type=Path)
    args = ap.parse_args()
    prepare(args.out, args.source)
