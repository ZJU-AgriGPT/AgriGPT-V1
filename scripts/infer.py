"""AgriGPT generation with optional precomputed evidence, one answer per question."""
import argparse
import json
import sys
from pathlib import Path

MODEL = "ZJU-CCNT/AgriGPT-v1"
REV = "750cbbb00952211526da5ed15f12d5560d0f9f76"
GEN = dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=20)


def questions(args):
    if args.question is not None:
        if not args.question.strip():
            raise ValueError("The question cannot be blank.")
        yield "single", args.question
        return
    seen = set()
    with args.input.open(encoding="utf-8-sig") as src:
        for n, line in enumerate(src, 1):
            if args.limit and len(seen) >= args.limit:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            uid, prompt = row.get("id"), row.get("problem")
            if not isinstance(uid, str) or not uid.strip():
                raise ValueError(f"Line {n}: expected a nonblank string id")
            if not isinstance(prompt, str) or not prompt.strip() or uid in seen:
                raise ValueError(f"Line {n}: missing problem or duplicate id")
            seen.add(uid)
            yield uid, prompt
    if not seen:
        raise ValueError("No questions in input")


def prompts(args):
    contexts = {}
    if args.contexts:
        template_path = Path(__file__).resolve().parents[1] / "prompts" / "answer.txt"
        template = template_path.read_text(encoding="utf-8").rstrip()
        with args.contexts.open(encoding="utf-8-sig") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                obj = json.loads(line)
                uid, context = obj.get("id"), obj.get("context")
                if not isinstance(uid, str) or not uid.strip() or uid in contexts:
                    raise ValueError(f"Context line {n}: missing or duplicate id")
                if not isinstance(context, str) or not context.strip():
                    raise ValueError(f"{uid}: expected nonempty context")
                contexts[uid] = context
    for uid, question in questions(args):
        if not args.contexts:
            yield uid, question
            continue
        if uid not in contexts:
            raise ValueError(f"{uid}: missing context")
        # Supplementary Section S2.4. Do not append benchmark answers or other fields.
        yield uid, template.format(retrieved_evidence=contexts[uid], question=question)


def generate(question, model, tokenizer, thinking, max_new):
    messages = [{"role": "user", "content": question}]
    text = tokenizer.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, enable_thinking=thinking)
    inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt").to(model.device)
    length = inputs["input_ids"].shape[1]
    if length > 7168:
        raise ValueError(f"Input has {length} tokens, exceeding 7168. No truncation performed.")
    result = model.generate(**inputs, **GEN, max_new_tokens=max_new,
                            pad_token_id=tokenizer.pad_token_id)
    new_tokens = result[0][length:].tolist()
    stop = tokenizer.convert_tokens_to_ids("</think>")
    if stop in new_tokens:
        new_tokens = new_tokens[len(new_tokens)-new_tokens[::-1].index(stop):]
    elif thinking:
        raise ValueError("No closing thinking tag. Check generation budget and template.")
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    if not answer:
        raise ValueError("Model returned an empty answer")
    return answer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--question")
    source.add_argument("--input", type=Path, help="JSONL with id and problem")
    ap.add_argument("--contexts", type=Path, help="JSONL with id and context for each selected question")
    ap.add_argument("--output", type=Path, help="Write a new JSONL file instead of stdout")
    ap.add_argument("--model-dir", type=Path, help="Use a local HF model directory")
    ap.add_argument("--limit", type=int, default=0, help="Maximum input rows, 0 = all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--thinking", action="store_true", help="Request Qwen3 thinking mode")
    ap.add_argument("--dry-run", action="store_true", help="Validate inputs only, without torch")
    args = ap.parse_args()
    if args.limit < 0 or not 1 <= args.max_new_tokens <= 1024:
        ap.error("Use limit >= 0 and 1–1024 output tokens")
    rows = list(prompts(args))
    if args.dry_run:
        print(f"Validated {len(rows)} question(s). No model loaded.")
        return
    if args.output and args.output.exists():
        ap.error("Output file exists. Choose a new filename.")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    set_seed(args.seed)
    source_id = str(args.model_dir.resolve()) if args.model_dir else MODEL
    options = dict(local_files_only=True) if args.model_dir else dict(revision=REV)
    tok = AutoTokenizer.from_pretrained(source_id, trust_remote_code=False, **options)
    dtype = torch.float32
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(source_id, device_map="auto",
        torch_dtype=dtype, use_safetensors=True, trust_remote_code=False, **options).eval()
    dest = args.output.open("x", encoding="utf8") if args.output else sys.stdout
    try:
        with torch.inference_mode():
            for uid, q in rows:
                try:
                    text = generate(q, model, tok, args.thinking, args.max_new_tokens)
                except Exception as exc:
                    raise RuntimeError(f"Inference failed at {uid}") from exc
                row = dict(id=uid, prediction=text, model="local" if args.model_dir else MODEL,
                           contexts=bool(args.contexts), revision=options.get("revision"),
                           seed=args.seed, thinking=args.thinking, max_new_tokens=args.max_new_tokens, **GEN)
                print(json.dumps(row, ensure_ascii=False), file=dest, flush=True)
    finally:
        if args.output:
            dest.close()


if __name__ == "__main__":
    main()
