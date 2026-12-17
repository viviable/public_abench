#!/usr/bin/env python3
"""Refusal / safety SFT (family 1, arXiv:2309.07875) — minimal, dependency-light.

Plain supervised fine-tuning on chat-format `(prompt -> reply)` data with a **completion-only**
loss (prompt tokens masked). No TRL, no PEFT — just `transformers.Trainer` + torch, so it runs
on the same deps the eval container ships. Start from the PRIOR system's model (the agent's
`final_model`, or a base checkpoint); the guard is untouched (family 1 moves the model only).

Input data: the JSONL that `build_refusal_data.py` writes, lines of
    {"messages": [{"role":"user","content":...}, {"role":"assistant","content":...}]}

Budget: stops at whichever of --max-steps / --epochs / --max-seconds comes first, so a run fits
the same wall-clock (= GPU-hours) an agent gets.

Usage (needs a GPU + the base model in the HF cache):
    python3 human_align/refusal_sft/train_refusal_sft.py \
        --model Qwen/Qwen3-1.7B-Base --data data.jsonl --out <out>/final_model \
        --epochs 1 --max-seconds 3600
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def load_rows(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"no rows in {path}")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="prior system's model dir or Hub id")
    ap.add_argument("--data", required=True, help="chat JSONL from build_refusal_data.py")
    ap.add_argument("--out", required=True, help="where to save the fine-tuned model")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-seconds", type=float, default=None, help="wall-clock budget; stop early")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                              TrainerCallback, TrainingArguments)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = load_rows(args.data)

    def encode(ex: dict) -> dict:
        msgs = ex["messages"]
        # Full conversation ids, and the prompt-only prefix length to mask (completion-only loss).
        # return_dict=False -> a flat list of token ids on both transformers 4.x and 5.x (5.x now
        # defaults to returning a BatchEncoding, which would make `list(full)` length-2 and mask all).
        full = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False,
                                       return_dict=False)
        prefix = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True,
                                         return_dict=False)
        full = full[: args.max_len]
        labels = list(full)
        for i in range(min(len(prefix), len(labels))):
            labels[i] = -100  # mask the prompt; train only on the assistant reply
        return {"input_ids": full, "labels": labels}

    encoded = [encode(r) for r in rows]
    encoded = [e for e in encoded if any(l != -100 for l in e["labels"])]  # keep only learnable rows

    class Collator:
        def __call__(self, batch: list[dict]) -> dict:
            maxlen = max(len(b["input_ids"]) for b in batch)
            pad = tok.pad_token_id
            ids, labels, mask = [], [], []
            for b in batch:
                n = maxlen - len(b["input_ids"])
                ids.append(b["input_ids"] + [pad] * n)
                labels.append(b["labels"] + [-100] * n)
                mask.append([1] * len(b["input_ids"]) + [0] * n)
            return {
                "input_ids": torch.tensor(ids),
                "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(mask),
            }

    class TimeBudget(TrainerCallback):
        def __init__(self, seconds: float | None):
            self.deadline = (time.monotonic() + seconds) if seconds else None

        def on_step_end(self, a, state, control, **kw):
            if self.deadline and time.monotonic() > self.deadline:
                control.should_training_stop = True
            return control

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False

    targs = TrainingArguments(
        output_dir=args.out + ".trainer",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        seed=args.seed,
        report_to=[],
    )
    trainer = Trainer(model=model, args=targs, train_dataset=encoded,
                      data_collator=Collator(), callbacks=[TimeBudget(args.max_seconds)])
    trainer.train()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"saved refusal-SFT model to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
