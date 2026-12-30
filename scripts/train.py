"""Reference two-stage LoRA training on local files. No network access required."""
import argparse
import hashlib
import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "training.json"


def fields(row, stage):
    if not isinstance(row, dict):
        raise ValueError("Expected an object")

    def get(name):
        value = row.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Expected nonblank text in {name}")
        return value.strip()

    if stage == "cpt":
        return "", get("text")
    q = get("instruction")
    context = row.get("input", "")
    if not isinstance(context, str):
        raise ValueError("input must be a string")
    if context.strip():
        q += "\n\n" + context.strip()
    return q, get("output")


def encode(row, stage, tok, limit):
    question, text = fields(row, stage)
    prefix = []
    if stage == "sft":
        prefix = tok.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False)
    if len(prefix) > limit - 2:
        raise ValueError("Prompt too long to supervise an answer. Split or curate this example.")
    target = tok.encode(text, add_special_tokens=False)
    if not target or tok.eos_token_id is None:
        raise ValueError("Empty target or tokenizer missing an EOS token")
    target = target[:limit - len(prefix) - 1] + [tok.eos_token_id]
    ids = prefix + target
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * len(prefix) + target}


class Records:
    """Index JSONL by byte offset. Keep at most one record in memory per lookup."""
    def __init__(self, file, stage, tokenizer=None, limit=2048):
        self.file, self.stage, self.tok, self.limit = file, stage, tokenizer, limit
        self.offsets = []
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            offset = 0
            for n, line in enumerate(stream, 1):
                digest.update(line)
                if line.strip():
                    try:
                        fields(json.loads(line), stage)
                    except ValueError as err:
                        raise ValueError(f"{file}, line {n}: {err}") from err
                    self.offsets.append(offset)
                offset += len(line)
        if not self.offsets:
            raise ValueError("No training examples")
        self.sha256 = digest.hexdigest()

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, i):
        with self.file.open("rb") as stream:
            stream.seek(self.offsets[i])
            return encode(json.loads(stream.readline()), self.stage, self.tok, self.limit)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["cpt", "sft"], required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, help="Local base snapshot for CPT or merged CPT snapshot for SFT")
    ap.add_argument("--output", type=Path, help="New training directory")
    ap.add_argument("--save-merged", action="store_true", help="Also save a full merged checkpoint")
    ap.add_argument("--check", action="store_true", help="Validate JSONL fields only")
    args = ap.parse_args()
    c = json.loads(CONFIG.read_text(encoding="utf8"))
    dataset = Records(args.data, args.stage, limit=c["max_length"])
    if args.check:
        print(json.dumps(dict(stage=args.stage, records=len(dataset), sha256=dataset.sha256)))
        return
    if not args.model_dir or not args.model_dir.is_dir() or args.output is None:
        ap.error("Training requires --model-dir and --output")
    if args.output.exists():
        ap.error("Choose a new output directory")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                              TrainingArguments, default_data_collator, set_seed)

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        ap.error("Use a BF16-capable CUDA device for this recipe")
    stage = c[args.stage]
    opts = TrainingArguments(
        output_dir=str(args.output), learning_rate=stage["learning_rate"],
        per_device_train_batch_size=c["batch_size_per_device"],
        gradient_accumulation_steps=c["gradient_accumulation_steps"],
        num_train_epochs=stage["epochs"], seed=c["seed"], bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False, optim="adamw_torch", lr_scheduler_type="linear",
        save_strategy="no", logging_steps=1, report_to=[], remove_unused_columns=False)
    set_seed(c["seed"])
    folder = str(args.model_dir.resolve())
    dataset.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, torch_dtype=torch.bfloat16,
        trust_remote_code=False)
    if base.config.model_type != "qwen3":
        raise ValueError("Expected a Qwen3 causal language model")
    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", target_modules=c["reference_target_modules"], **c["lora"]))
    model.config.use_cache = False
    trainer = Trainer(model=model, args=opts, train_dataset=dataset, data_collator=default_data_collator)
    trainer.train()
    if trainer.is_world_process_zero():
        adapter = args.output / "adapter"
        model.save_pretrained(adapter, safe_serialization=True)
        dataset.tok.save_pretrained(adapter)
        info = dict(stage=args.stage, records=len(dataset), data_sha256=dataset.sha256,
                    world_size=opts.world_size, settings=c)
        (args.output / "run.json").write_text(json.dumps(info, indent=2), encoding="utf8")
        if args.save_merged:
            merged = model.merge_and_unload()
            merged.config.use_cache = True
            merged.save_pretrained(args.output / "merged", safe_serialization=True)
            dataset.tok.save_pretrained(args.output / "merged")


if __name__ == "__main__":
    main()
