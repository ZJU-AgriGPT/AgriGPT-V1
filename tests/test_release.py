import csv
import json
from pathlib import Path
import re
import unittest

from scripts import train, infer, prepare_benchmark

ROOT = Path(__file__).resolve().parents[1]


class Tokenizer:
    eos_token_id = 88

    def apply_chat_template(self, messages, **kwargs):
        assert messages == [{"role": "user", "content": "Q\n\nC"}]
        return [20, 21, 22]

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(range(1, 1 + len(text)))


class ReferenceTraining(unittest.TestCase):
    def test_record_examples(self):
        for stage in ("cpt", "sft"):
            records = train.Records(ROOT / "examples" / (stage + ".jsonl"), stage)
            self.assertEqual(len(records), 2)
            self.assertEqual(len(records.sha256), 64)

    def test_mask_and_limits(self):
        row = {"instruction": "Q", "input": "C", "output": "answer"}
        result = train.encode(row, "sft", Tokenizer(), 6)
        self.assertEqual(result["labels"], [-100, -100, -100, 1, 2, 88])
        self.assertEqual(result["input_ids"], [20, 21, 22, 1, 2, 88])
        with self.assertRaises(ValueError):
            train.encode(row, "sft", Tokenizer(), 4)
        cpt = train.encode({"text": "word"}, "cpt", Tokenizer(), 8)
        self.assertEqual(cpt["labels"], [1, 2, 3, 4, 88])
        self.assertEqual(cpt["input_ids"], cpt["labels"])

    def test_invalid_field(self):
        with self.assertRaises(ValueError):
            train.fields({"instruction": "Q", "output": ""}, "sft")

    def test_config(self):
        cfg = json.loads(train.CONFIG.read_text(encoding="utf8"))
        self.assertEqual(cfg["batch_size_per_device"], 1)
        self.assertEqual(cfg["lora"]["r"], 32)
        self.assertEqual((cfg["cpt"]["epochs"], cfg["sft"]["epochs"]), (1, 3))


class Release(unittest.TestCase):
    @unittest.skipUnless((ROOT / "results").exists(), "Results tables are not included")
    def test_csv_files(self):
        def table(name):
            with (ROOT / "results" / name).open(encoding="utf8") as f:
                return list(csv.DictReader(f))
        tasks = table("02-tasks.csv")
        self.assertEqual([int(row["Questions"].replace(",", "")) for row in tasks],
                         list(prepare_benchmark.COUNTS.values()))
        self.assertEqual(len(table("S01-S13-by-task.csv")), 91)
        self.assertEqual(table("06-ablation.csv")[-1]["BLEU"], "16.52")

    def test_links(self):
        for md in [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")]:
            text = md.read_text(encoding="utf8")
            for path in re.findall(r"\]\(([^)]+)\)", text):
                if not path.startswith(("https://", "#")):
                    self.assertTrue((md.parent / path.split("#")[0]).exists(), f"{md}: {path}")
            if md.name == "resources.md":
                for pin in (infer.REV, prepare_benchmark.REV, "178ca55336480c1e34d05fe2a3f9aba527f4c07a"):
                    self.assertIn(pin, text)
