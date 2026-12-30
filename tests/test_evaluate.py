"""Offline checks with synthetic answers. No external model or metric package required."""
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from pathlib import Path

from scripts import evaluate as ev


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.refs = self.folder / "r"
        self.preds = self.folder / "p"
        self.ratings = self.folder / "ratings"
        self.refs.write_text('{"id":"a","problem":"Q","answer":"Answer a"}\n'
                             '{"id":"b","problem":"Q2","answer":"  "}\n')
        self.preds.write_text('{"id":"b","prediction":"ignore"}\n{"id":"a","prediction":"Guess"}\n')
        self.rows, self.counts = ev.join(self.refs, self.preds)

    def test_prompt(self):
        self.assertEqual(self.counts["blank_references"], 1)
        self.assertEqual(self.counts["eligible"], 1)
        dest = self.folder / "out"
        ev.export_prompts(self.rows, dest)
        prompt = json.loads(dest.read_text(encoding="utf-8"))
        self.assertEqual(prompt["id"], "a")
        self.assertIn("Standard Answer: Answer a", prompt["prompt"])
        self.assertIn("Model-Generated Answer: Guess", prompt["prompt"])
        with self.assertRaises(FileExistsError):
            ev.export_prompts(self.rows, dest)

    def test_coverage(self):
        self.preds.write_text('{"id":"a","prediction":"only one"}')
        with self.assertRaises(ValueError):
            ev.join(self.refs, self.preds)
        self.ratings.write_text('{"id":"b"}')
        with self.assertRaises(ValueError):
            ev.judge(self.rows, self.ratings)

    def test_lexical_aggregation_with_stubs(self):
        bleu, rouge, meteor = MagicMock(), MagicMock(), MagicMock()
        bleu.BLEU.return_value.corpus_score.return_value.score = 39
        bleu.BLEU.return_value.get_signature.return_value = "stub"
        rouge.RougeScorer.return_value.score.return_value = {
            name: SimpleNamespace(fmeasure=0.8) for name in ("rouge1", "rouge2", "rougeL")
        }
        meteor.single_meteor_score.return_value = 0.4
        modules = {"sacrebleu.metrics": bleu, "rouge_score.rouge_scorer": rouge,
                   "nltk.translate.meteor_score": meteor}
        rows = dict(self.rows, c=({"answer": "other"}, ""))
        with patch.dict("sys.modules", modules):
            result = ev.lexical(rows)
        bleu.BLEU.return_value.corpus_score.assert_called_once_with(
            ["Guess", ""], [["Answer a", "other"]])
        self.assertEqual(result["bleu"], 39)
        self.assertEqual(result["meteor"], 20)
        self.assertEqual(result["rougeL"], 40)

    def test_weighting(self):
        record = dict(id="a", scores=[3, 2, 4, 1, 5, 2, 3], confidences=[.7, .8, .6, .9, .5, .7, .8])
        self.ratings.write_text(json.dumps(record))
        result = ev.judge(self.rows, self.ratings)
        self.assertAlmostEqual(result["mean_weighted_sum"], 13.3)
        self.assertEqual(result["mean_raw_scores"]["fluency"], 4)
        for bad in ([1], [1.01]*7, [True]*7, [float("nan")]*7):
            with self.assertRaises(ValueError):
                ev.vector(dict(record, confidences=bad), "confidences", 1)


if __name__ == "__main__":
    unittest.main()
