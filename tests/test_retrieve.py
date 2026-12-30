"""Offline checks for the reference retrieval example."""

from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.retrieve import bm25, embeddings, fuse, graph_paths, run, tokens


DEMO = Path(__file__).resolve().parents[1] / "examples" / "retrieval"


class RetrievalTests(unittest.TestCase):
    def test_demo(self):
        with TemporaryDirectory() as tmp:
            args = Namespace(input=DEMO / "questions.jsonl", passages=DEMO / "passages.jsonl",
                             triples=DEMO / "triples.jsonl", vectors=DEMO / "vectors.jsonl",
                             export_texts=True, output=Path(tmp) / "texts.jsonl")
            run(args)
            rows = [json.loads(s) for s in args.output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 7)
            self.assertEqual(set(rows[0]), {"id", "text"})
            args.output = Path(tmp) / "contexts.jsonl"
            args.export_texts = False
            run(args)
            with self.assertRaises(FileExistsError):
                run(args)
            out = json.loads(args.output.read_text(encoding="utf-8"))
            self.assertEqual(out["id"], "garden-01")
            self.assertIn("spring trial", out["context"])
            self.assertIn("peas", out["context"])
            items = {item["id"]: item for item in out["evidence"]}
            self.assertEqual(items["g:a>b"]["ranks"], {"graph": 1})
            self.assertEqual(items["p:log-1"]["ranks"], {"bm25": 1, "dense": 1})
            self.assertAlmostEqual(items["p:log-1"]["rrf"], 2 / (3 * 61))

    def test_sparse(self):
        self.assertEqual(tokens("Soil-7, 土壤"), ["soil", "7", "土", "壤"])
        docs = {"a": "corn corn", "b": "corn", "c": "oat"}
        scores = bm25("corn", docs)
        self.assertGreater(scores["a"], scores["b"])
        self.assertNotIn("c", scores)

    def test_limits_and_duplicate_text(self):
        docs = {str(i): str(i) for i in range(24)}
        docs["duplicate"] = "0"
        vectors = {k: [1] for k in docs}
        scores = {"duplicate": 1, **{str(i): -i for i in range(24)}}
        result = fuse({"dense": scores, "bm25": {"0": 0.5}}, docs, vectors)
        self.assertEqual(len(result), 10)
        self.assertEqual(result[0]["ranks"], {"dense": 1, "bm25": 1})
        self.assertEqual(result[1]["ranks"], {"dense": 2})
        self.assertEqual(len({x["text"] for x in result}), 10)

    def test_source_checks(self):
        with self.assertRaisesRegex(ValueError, "quote"):
            graph_paths({"x": {"source_id": "a", "qualifiers": "", "evidence": "no"}},
                        {"p:a": "yes"})
        with self.assertRaisesRegex(ValueError, "source text"):
            embeddings(DEMO / "vectors.jsonl", {"p:log-1": "changed text"})


if __name__ == "__main__":
    unittest.main()
