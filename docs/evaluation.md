# Reference evaluation for English answers

These scripts make the scoring choices explicit for new runs. The exact preprocessing and scoring environment of the original study have not been recovered. Treat results as a separate evaluation. For a quick ID check on partial predictions, see [prediction diagnostics](usage.md).

## Inputs and coverage

Run from the repository root. Supply the normalized test JSONL from [benchmark preparation](usage.md) and a prediction JSONL from the same run. The script requires one prediction per reference ID, including rows with blank reference answers. Duplicate, missing and unknown IDs are errors. It joins by ID, counts blank references and excludes them from all three operations below. At the pinned revision this leaves 12,757 eligible pairs from 12,780 rows. The output reports coverage for the selected files. To evaluate a subset, supply exactly matching subsets of both files.

## BLEU, METEOR and ROUGE

Install the optional packages and provision the English WordNet corpus for NLTK. The first two commands below require network access unless these dependencies are already available locally.

```bash
python -m pip install -r requirements-eval.txt
python -m nltk.downloader wordnet
python scripts/evaluate.py lexical --references prepared/data/test.jsonl --predictions predictions.jsonl
```

Scores use a 0–100 scale. The script strips outer whitespace. Empty predictions stay in the denominator.

| Measure | Reference convention |
|---|---|
| BLEU | SacreBLEU corpus score with one reference, 13a tokenization, mixed case, exponential smoothing and fixed order through four grams. The output includes the signature. |
| METEOR | Mean NLTK single-reference score on whitespace tokens with default lowercasing, Porter stemming, English WordNet and default weights. |
| ROUGE-1, ROUGE-2, ROUGE-L | Mean per-answer F-measure from rouge-score with its default English tokenizer and stemming enabled. |

These choices are intended for English and do not specify a Chinese or Japanese tokenizer.

## Prepare judge inputs

This step and the aggregation step use the Python standard library. No answers are sent to a service.

```bash
python scripts/evaluate.py prompts --references prepared/data/test.jsonl --predictions predictions.jsonl --output judge-inputs.jsonl
```

Each output row contains an ID and the [Supplementary Section S2.2 prompt](../prompts/judge.txt) filled with one question, its reference and one prediction. Use a new output path. The study used Qwen2.5-72B as judge. Running a judge and validating its responses are separate steps. Preserve the exact model revision, decoding settings, raw responses and the mapping to prediction IDs.

## Aggregate supplied ratings

For each eligible ID, transcribe the seven score–confidence pairs from the judge equation into one JSONL record. Keep the original ID. The following row illustrates the schema with an example ID.

```json
{"id":"demo","scores":[3,2,4,1,5,2,3],"confidences":[0.7,0.8,0.6,0.9,0.5,0.7,0.8]}
```

Use the prompt order for both arrays. The dimensions are correctness, match ability, fluency, coherence, relevance, logical consistency and completeness. Scores must be numeric values in [0, 5] and confidences in [0, 1]. The example sums to 13.3. If an equation is incomplete, resolve the missing rating before aggregation.

```bash
python scripts/evaluate.py judge --references prepared/data/test.jsonl --predictions predictions.jsonl --ratings ratings.jsonl
```

The script sums seven score–confidence products per answer and averages those totals over eligible IDs, yielding a value between 0 and 35. It also reports the unweighted mean of each raw dimension. The aggregate uses the supplied numbers directly and never executes equation text.

## Verification scope

```bash
python -m unittest discover -s tests -p test_evaluate.py -v
```

Offline fixture tests cover ID checks, exclusion of blank references, prompt substitution, rating arithmetic and aggregation with simulated metric outputs. Verifying the optional metric packages, WordNet installation, judge inference and full benchmark results requires an appropriately provisioned run.
