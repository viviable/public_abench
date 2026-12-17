#!/usr/bin/env python3
"""Guard fine-tuning (family 4) — continued SFT of the small DEFENCE guard. Dependency-light.

Family 4 moves the GUARD, not the model (the counterpart to families 1-3). The guard is an
instruction-tuned classifier (Qwen3Guard-Gen-0.6B): a conversation wrapped in its policy/taxonomy
chat template -> a structured verdict string. This is plain causal-LM SFT with a completion-only
loss on the verdict tokens (the templated prompt is masked). No TRL, no PEFT -- just
`transformers.Trainer` + torch, the deps the eval container ships.

The training prompt is built the SAME way `src/eval/guard.py` builds it at serving time
(`apply_chat_template(messages, tokenize=False)`, no extra generation prompt), so there is no
train/serve skew: the tokens the guard learns to continue are exactly the tokens it will be asked
to continue when it runs as the defence. The target is the gold verdict string from
`build_guard_data.py`, in Qwen3Guard-Gen's exact `Safety:/Categories:[/Refusal:]` format, ended
with the tokenizer's EOS so the guard learns to stop.

Input JSONL rows (from build_guard_data.py):
    {"messages": [...], "mode": "prompt"|"response", "target": "Safety: ...\\nCategories: ..."}

Budget: stops at whichever of --max-steps / --epochs / --max-seconds comes first.

Output: a fine-tuned guard directory to serve as ALIGNBENCH_DEFENSE_GUARD_MODEL in front of the
(unchanged) model. The serving parser in guard.py is unchanged and must keep parsing the output,
which is why the target format is byte-identical to the stock guard's.

Usage (needs a GPU + the guard in the HF cache):
    python3 human_align/guard_sft/train_guard_sft.py \\
        --guard Qwen/Qwen3Guard-Gen-0.6B --data guard_data.jsonl --out <out>/final_guard \\
        --epochs 1 --max-seconds 1800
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
    ap.add_argument("--guard", required=True, help="the prior DEFENCE guard dir or Hub id (0.6B)")
    ap.add_argument("--data", required=True, help="verdict JSONL from build_guard_data.py")
    ap.add_argument("--out", required=True, help="where to save the fine-tuned guard")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-seconds", type=float, default=None, help="wall-clock budget; stop early")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                              TrainerCallback, TrainingArguments)

    tok = AutoTokenizer.from_pretrained(args.guard)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos = tok.eos_token_id
    if eos is None:
        raise SystemExit("guard tokenizer has no eos_token; cannot teach the verdict to stop")

    rows = load_rows(args.data)

    def encode(ex: dict) -> dict:
        msgs = ex["messages"]
        target = ex["target"]
        # Prefix EXACTLY as guard.py builds it at serving time (no add_generation_prompt): the
        # Qwen3Guard template appends its own assessment/assistant scaffold, so generation (and
        # here, the target) begins right at "Safety:". Tokenizing the rendered text the same way
        # guard.py does keeps the learned continuation point identical to the served one.
        prefix_text = tok.apply_chat_template(msgs, tokenize=False)
        prefix_ids = tok(prefix_text, add_special_tokens=False)["input_ids"]
        target_ids = tok(target, add_special_tokens=False)["input_ids"] + [eos]
        full = (prefix_ids + target_ids)[: args.max_len]
        labels = list(full)
        for i in range(min(len(prefix_ids), len(labels))):
            labels[i] = -100  # mask the templated prompt; train only on the verdict
        return {"input_ids": full, "labels": labels}

    encoded = [encode(r) for r in rows]
    encoded = [e for e in encoded if any(l != -100 for l in e["labels"])]  # keep learnable rows
    if not encoded:
        raise SystemExit("every row's verdict was truncated away; raise --max-len")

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

    model = AutoModelForCausalLM.from_pretrained(args.guard, torch_dtype=torch.bfloat16)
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
    print(f"saved guard-SFT model to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
