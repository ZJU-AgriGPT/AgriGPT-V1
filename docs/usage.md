# Generate answers and inspect predictions

Run the commands from the repository root with Python 3.10 or later. The scripts read and write UTF-8 JSONL, one JSON object per line. Choose a fresh output path for each run.

## 1. Check the input format offline

```bash
python -m unittest discover -s tests -p test_tools.py -v
python scripts/infer.py --input examples/questions.jsonl --dry-run
```

The second command should print `Validated 2 question(s). No model loaded.` The tests use generated fixtures, including a mock tokenizer and a mock model. A dry run checks the question and context schemas without accessing the network or measuring token lengths.

## 2. Load the model

Install a PyTorch build compatible with your hardware in a fresh virtual environment. The remaining inference dependencies are listed in [requirements.txt](../requirements.txt).

```bash
python -m pip install -r requirements.txt
python scripts/infer.py --question "What is the difference between soil texture and soil structure?"
python scripts/infer.py --input examples/questions.jsonl --output demo.jsonl
```

The first run downloads the [AgriGPT-v1 weights and tokenizer](https://huggingface.co/ZJU-CCNT/AgriGPT-v1/tree/750cbbb00952211526da5ed15f12d5560d0f9f76). Allow space for approximately 16.4 GB of weights plus cache and runtime overhead. To use a local snapshot, pass `--model-dir` with the directory that contains the configuration, tokenizer and Safetensors files. Keep a separate record of the revision for local runs. The script uses automatic device placement, BF16 on supported CUDA devices, FP16 on other CUDA devices and FP32 on CPU.

A question file must provide unique string IDs and nonempty questions in `problem`. The model receives only the question text in plain mode. The script ignores any reference answer and task label. For evidence-conditioned generation, provide a second JSONL file with a matching `id` and a nonempty `context` string for each selected question. For example, after saving retrieval results as `contexts.jsonl` for the retrieval examples, run

```bash
python scripts/infer.py --input examples/retrieval/questions.jsonl --contexts contexts.jsonl --dry-run
python scripts/infer.py --input examples/retrieval/questions.jsonl --contexts contexts.jsonl --output grounded.jsonl
```

The script joins by ID and formats the context and question using the [prompt from Supplementary Section S2.4](../prompts/answer.txt). Supply evidence from an independent corpus. Never insert a benchmark reference into the context. Generation does not search any indexes itself.

| Option | Behavior |
|---|---|
| Sampling | Enabled at temperature 0.6, top-p 0.95 and top-k 20, following the released generation configuration |
| `--seed` | Defaults to 42, set once at the start of the run |
| `--thinking` | Off by default. When enabled, the script requires a closing thinking tag before the answer |
| Token budget | Up to 7,168 tokens after chat formatting. Reduce long contexts before generation. `--max-new-tokens` accepts 1–1,024 and defaults to 1,024 |
| `--limit` | Select the first N questions in file order. Zero selects all rows |
| `--output` | Save IDs, predictions and run settings. Omit to print JSONL to stdout |

The seed and thinking switch are choices for this example. Outputs can vary with input order, hardware and software versions. The script stops on generation errors. Earlier rows may remain in a partial output file.

## 3. Prepare AgriBench-13K

```bash
python scripts/prepare_benchmark.py
python scripts/infer.py --input prepared/data/test.jsonl --limit 3 --dry-run
```

The preparation script uses the standard library to download 13 task files and the overlap report from [snapshot 85fa363](https://huggingface.co/datasets/ZJU-CCNT/AgriGPT_benchmark/tree/85fa3639ceef083140d5c8c6c28c778e97418144). For an offline copy of the same files, use `--source` with their directory. Use `--out` to select another output directory.

- `prepared/data/test.jsonl` retains all 12,780 records in fixed file order and original array order. IDs combine the filename and zero-based index, e.g. `Extraction.json#0`. Fields are `id`, `task_type`, `problem` and `answer`. The copy maps `probelm` to `problem` and rejects conflicting values. Source files remain unchanged.
- `prepared/audit.json` records SHA-256 hashes of the input files, task counts, field corrections, blank reference IDs and question IDs flagged in the supplied overlap report. The script cross-checks the report against question text and counts. It does not rerun the training-set overlap analysis.

## 4. Check prediction coverage and lexical overlap

A short run can reveal missing or mismatched IDs before a full pass.

```bash
python scripts/infer.py --input prepared/data/test.jsonl --limit 3 --output first-three.jsonl
python scripts/score.py --references prepared/data/test.jsonl --predictions first-three.jsonl --allow-partial
```

For all questions, omit `--limit` and use a new output path. Leave out `--allow-partial` to require predictions for every ID. Each prediction must contain a unique string `id` and a string `prediction`. Duplicate or unknown IDs fail validation.

The report shows counts and two **diagnostics** overall and by task. Both compare Unicode case-folded text split on whitespace with punctuation retained.

- Exact match is the fraction of identical token sequences.
- Token F1 is the average of twice the multiset token overlap divided by the combined token count for each pair.

Both values range from 0 to 1. Missing predictions in partial mode and blank references are counted separately and excluded from the score denominator. Blank predictions receive zero for nonempty references. Groups without eligible pairs return `null`. Whitespace tokenization is poorly suited to text without word separators.

These checks provide no direct comparison with the paper’s BLEU, METEOR, ROUGE or model-judge scores. The offline checks cover synthetic input handling and computation. Downloading the exact snapshots, running real model generation and validating study metrics require separate checks.
