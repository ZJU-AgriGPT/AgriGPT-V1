"""Small, in-memory Tri-RAG reference with externally computed embeddings."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re


def rows(filename, *fields):
    result = {}
    with filename.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or any(
                not isinstance(row.get(k), str) or not row[k].strip() for k in ("id", *fields)
            ):
                raise ValueError(f"{filename}:{number}: missing or empty field")
            if row["id"] in result:
                raise ValueError(f"{filename}:{number}: duplicate ID")
            result[row["id"]] = row
    if not result:
        raise ValueError(f"{filename}: no records")
    return result


def tokens(text):
    return re.findall(r"[\u3400-\u9fff]|(?:(?![\u3400-\u9fff])\w)+", text.casefold())


def bm25(question, passages):
    terms = {key: Counter(tokens(text)) for key, text in passages.items()}
    n = len(terms)
    mean = sum(t.total() for t in terms.values()) / n
    df = Counter(term for doc in terms.values() for term in doc)
    scores = Counter()
    for term in sorted(set(tokens(question))):
        idf = math.log1p((n - df[term] + 0.5) / (df[term] + 0.5))
        for key, doc in terms.items():
            if doc[term]:
                norm = 1.5 * (0.25 + 0.75 * doc.total() / mean)
                scores[key] += idf * 2.5 * doc[term] / (doc[term] + norm)
    return scores


def graph_paths(edges, passages):
    """Enumerate directed one- and two-edge paths for a small graph."""
    outgoing = defaultdict(list)
    for key, e in edges.items():
        if ">" in key or not isinstance(e.get("qualifiers"), str):
            raise ValueError(f"{key}: invalid edge ID or qualifiers")
        if e["evidence"] not in passages.get("p:" + e["source_id"], ""):
            raise ValueError(f"{key}: missing supporting quote in source passage")
        outgoing[e["subject"].casefold()].append(key)

    def describe(key):
        edge = edges[key]
        scope = f" ({edge['qualifiers']})" if edge["qualifiers"] else ""
        return (f"{edge['subject']} {edge['relation']} {edge['object']}"
                f"{scope} [{edge['source_id']}]")

    paths = {}
    for key, e in edges.items():
        path_id = "g:" + key
        paths[path_id] = (e["subject"], describe(key))
        for other in outgoing[e["object"].casefold()]:
            if key != other and edges[other]["object"].casefold() != e["subject"].casefold():
                paths[path_id + ">" + other] = (e["subject"], describe(key) + " → " + describe(other))
    return paths


def embeddings(filename, texts):
    vectors = rows(filename, "text")
    result = {}
    size = None
    for key, text in texts.items():
        if key not in vectors or vectors[key]["text"] != text:
            raise ValueError(f"{key}: missing vector or different source text")
        vector = vectors[key].get("embedding")
        if (not isinstance(vector, list) or not vector
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in vector)
                or size is not None and len(vector) != size):
            raise ValueError(f"{key}: invalid vector or dimension")
        norm = math.hypot(*vector)
        if not norm or not math.isfinite(norm):
            raise ValueError(f"{key}: invalid vector norm")
        size = len(vector)
        result[key] = [x / norm for x in vector]
    return result


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def fuse(channels, texts, vectors):
    """Merge identical texts, retaining one rank per channel, then diversify."""
    ranks = defaultdict(dict)
    canonical = {}
    for name, scores in channels.items():
        rank = 0
        for key in sorted(scores, key=lambda k: (-scores[k], k)):
            item = canonical.setdefault(texts[key], key)
            if name not in ranks[item]:
                rank += 1
                ranks[item][name] = rank
                if rank == 20:
                    break
    rrf = {k: sum(1 / (3 * (60 + r)) for r in rs.values()) for k, rs in ranks.items()}
    peak = max(rrf.values(), default=1)
    selected = []
    remaining = set(rrf)
    while remaining and len(selected) < 10:
        def utility(key):
            similarities = [cosine(vectors[key], vectors[s]) for s in selected]
            return 0.7 * rrf[key] / peak - 0.3 * max([0.0, *similarities])
        best = min(remaining, key=lambda k: (-utility(k), k))
        selected.append(best)
        remaining.remove(best)
    return [dict(id=k, text=texts[k], ranks=ranks[k], rrf=rrf[k]) for k in selected]


def run(args):
    questions = rows(args.input, "problem")
    passages = {"p:" + k: r["text"] for k, r in rows(args.passages, "text").items()}
    edges = rows(args.triples, "subject", "relation", "object", "source_id", "evidence")
    paths = graph_paths(edges, passages)
    texts = {"q:" + k: r["problem"] for k, r in questions.items()}
    texts.update(passages)
    texts.update({k: text for k, (_, text) in paths.items()})
    vectors = None if args.export_texts else embeddings(args.vectors, texts)
    with args.output.open("x", encoding="utf-8") as output:
        if args.export_texts:
            for key, text in texts.items():
                print(json.dumps(dict(id=key, text=text), ensure_ascii=False), file=output)
            return
        for uid, row in questions.items():
            question = row["problem"]
            qvec = vectors["q:" + uid]
            phrase = " " + " ".join(tokens(question)) + " "
            channels = {
                "bm25": bm25(question, passages),
                "dense": {k: cosine(qvec, vectors[k]) for k in passages},
                "graph": {k: cosine(qvec, vectors[k]) for k, (subject, _) in paths.items()
                          if " " + " ".join(tokens(subject)) + " " in phrase},
            }
            chosen = fuse(channels, texts, vectors)
            context = "\n".join(f"[{item['id']}] {item['text']}" for item in chosen)
            print(json.dumps(dict(id=uid, context=context, evidence=chosen),
                             ensure_ascii=False), file=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "passages", "triples", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export-texts", action="store_true", help="Export texts to embed")
    mode.add_argument("--vectors", type=Path, help="JSONL with id, text and embedding")
    run(parser.parse_args())
