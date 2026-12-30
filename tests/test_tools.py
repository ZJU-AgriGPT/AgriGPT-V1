"""Offline tests on fixtures. No weights, benchmark text, network or GPU required."""
import json
from contextlib import redirect_stdout
from io import StringIO
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from scripts import infer, score
from scripts import prepare_benchmark as prep


class Offline(unittest.TestCase):
    def test_schema(self):
        row = dict(probelm="Q", answer="", task_type="T")
        self.assertEqual(prep.normalize(row, "a", 9),
            dict(id="a#9", task_type="T", problem="Q", answer=""))
        self.assertIn("probelm", row)
        with self.assertRaises(ValueError):
            prep.normalize(dict(row, problem="different"), "a", 9)

    def test_counts(self):
        matches = [dict(train_index=i, benchmark_index=i % 36, benchmark_file="QA.json",
                        benchmark_problem="Question") for i in range(38)]

        def fake(name, local):
            if name == prep.REPORT:
                return json.dumps(dict(matches=matches, benchmark_count=12780)).encode()
            rows = []
            for i in range(prep.COUNTS[name]):
                field = "probelm" if name == "Extraction.json" and i else "problem"
                answer = "" if name == "Identification.json" and i < 23 else "DO_NOT_SEND"
                rows.append({"task_type": name, field: "Question", "answer": answer})
            return json.dumps(rows).encode()

        with tempfile.TemporaryDirectory() as folder, patch.object(prep, "get_bytes", fake):
            target = Path(folder) / "out"
            with redirect_stdout(StringIO()):
                summary = prep.prepare(target)
            self.assertEqual(summary["fixed_keys"], 1004)
            self.assertEqual(len(summary["empty_answer_ids"]), 23)
            self.assertEqual(len(summary["flagged_benchmark_ids"]), 36)
            self.assertTrue(set(summary["empty_answer_ids"]).isdisjoint(summary["flagged_benchmark_ids"]))
            args = SimpleNamespace(question=None, input=target / "data/test.jsonl", limit=0)
            qs = list(infer.questions(args))
            self.assertEqual(len(qs), 12780)
            self.assertTrue(all(q == "Question" for _, q in qs))
            with self.assertRaises(FileExistsError):
                prep.prepare(target)

    def test_token_slicing(self):
        class Inputs(dict):
            def to(self, device):
                return self

        class FakeTokenizer:
            pad_token_id = 0

            def apply_chat_template(self, messages, **kwargs):
                assert messages == [{"role": "user", "content": "Question"}]
                return "Question"

            def __call__(self, *args, **kwargs):
                return Inputs(input_ids=SimpleNamespace(shape=(1, 2)))

            def convert_tokens_to_ids(self, token):
                return 99

            def decode(self, ids, **kwargs):
                return str(ids)

        class FakeModel:
            device = "cpu"

            def generate(self, **kwargs):
                assert kwargs["temperature"] == 0.6 and kwargs["top_p"] == 0.95

                class Seq(list):
                    def __getitem__(self, item):
                        return SimpleNamespace(tolist=lambda: list.__getitem__(self, item))

                return [Seq([31, 32, 44, 99, 27, 28])]

        answer = infer.generate("Question", FakeModel(), FakeTokenizer(), True, 64)
        self.assertEqual(answer, "[27, 28]")

    def test_separate_context(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "questions"
            ctx = Path(folder) / "contexts"
            src.write_text('{"id":"q","problem":"How?","answer":"SECRET"}')
            args = SimpleNamespace(input=src, question=None, limit=0, contexts=ctx)
            row = '{"id":"q","context":"Example evidence.","extra":"SECRET"}\n'
            ctx.write_text(row)
            [(uid, text)] = list(infer.prompts(args))
            self.assertEqual(uid, "q")
            self.assertIn("Example evidence.", text)
            self.assertIn("How?", text)
            self.assertNotIn("SECRET", text)
            for bad in (row + row, row.replace('"q"', '"other"'), row.replace("Example evidence.", "")):
                ctx.write_text(bad)
                with self.assertRaises(ValueError):
                    list(infer.prompts(args))

    def test_diagnostics(self):
        result = score.summarize([("Loam  SOIL", "loam soil"), ("a a", "a b"), ("", "x"), ("d", "")])
        self.assertEqual(result["scored"], 3)
        self.assertEqual(result["blank_references"], 1)
        self.assertEqual(result["blank_predictions"], 1)
        self.assertAlmostEqual(result["exact_match"], 1/3)
        self.assertAlmostEqual(result["token_f1"], 0.5)
        self.assertIsNone(score.summarize([("", "x")])["exact_match"])

    def test_join(self):
        with tempfile.TemporaryDirectory() as folder:
            ref = Path(folder) / "ref"
            pred = Path(folder) / "pred"
            ref.write_text('{"id":"a","answer":"one"}\n{"id":"b","answer":"two"}')
            row = '{"id":"b","prediction":"two"}\n'
            pred.write_text(row)
            with self.assertRaises(ValueError):
                score.evaluate(ref, pred)
            report = score.evaluate(ref, pred, True)
            self.assertTrue(report["partial"])
            self.assertEqual(report["overall"]["missing_predictions"], 1)
            self.assertEqual(report["overall"]["token_f1"], 1)
            for bad in (row + row, row.replace('"b"', '"c"')):
                pred.write_text(bad)
                with self.assertRaises(ValueError):
                    score.evaluate(ref, pred, True)


if __name__ == "__main__":
    unittest.main()
