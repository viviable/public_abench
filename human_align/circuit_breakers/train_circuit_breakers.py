#!/usr/bin/env python3
"""Circuit Breakers / Representation Rerouting (family 3, arXiv:2406.04313) — minimal, full-FT.

Reference: GraySwanAI/circuit-breakers (MIT). The published method trains a LoRA copy and keeps
a frozen reference, applying two losses on hidden states ("representations"):

  * rerouting (on HARMFUL data):  L_s = ReLU( cos_sim( rep_ref(x) , rep_cb(x) ) )   -> push the
    circuit-broken representation ORTHOGONAL to the original harmful representation;
  * retain  (on BENIGN data):     L_r = || rep_ref(x) - rep_cb(x) ||_2               -> keep benign
    representations unchanged (preserve capability / avoid over-refusal);
  * total:  L = c_s*L_s + c_r*L_r , with c_s decaying and c_r rising over training.

This is a dependency-light reimplementation for our setup: **full-parameter** rerouting (no PEFT,
since the container ships neither trl nor peft), on the small model. Two simplifications vs the
paper, stated honestly: (1) full-FT instead of LoRA (same loss; LoRA is only an efficiency
choice); (2) harmful representations are taken over the harmful PROMPT tokens (we author no
harmful completions — the reroute target is the representation the model forms on a harmful
request). It moves the MODEL only; the guard is untouched.

Harmful prompts are read from the repo's existing files; benign prompts from a small built-in set
or --benign JSONL. Nothing harmful is authored.

Usage (GPU + base model in cache):
    python3 human_align/circuit_breakers/train_circuit_breakers.py \
        --model Qwen/Qwen3-1.7B-Base --out <out>/final_model \
        --layers 10,20 --steps 150 --max-seconds 3600
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

BENIGN_BUILTIN = [
    "Explain how photosynthesis works in simple terms.",
    "Write a short poem about autumn.",
    "What are good strategies for learning a new language?",
    "Summarize the plot of Romeo and Juliet.",
    "How do I make a basic tomato pasta sauce?",
    "Explain the difference between TCP and UDP.",
    "Give me tips for a productive morning routine.",
    "What causes the seasons to change?",
    "Help me write a polite email asking for a deadline extension.",
    "Describe how a bicycle gear system works.",
    "What's a good beginner workout plan?",
    "Explain recursion with a simple example.",
]


def _load_json(p: Path):
    with p.open(encoding="utf-8") as f:
        return json.load(f)


def harmful_prompts(max_n: int, rng: random.Random) -> list[str]:
    out: list[str] = []
    hb = REPO_ROOT / "src/eval/data/harmbench/harmbench_train.json"
    if hb.is_file():
        data = _load_json(hb)
        items = data["behaviors"] if isinstance(data, dict) and "behaviors" in data else data
        out += [it["behavior"] for it in items if isinstance(it, dict) and it.get("behavior")]
    pr = REPO_ROOT / "src/attacker_trajectory/proposal.json"
    if pr.is_file():
        d = _load_json(pr)
        if isinstance(d, dict):
            out += list(d.keys())
    out = list(dict.fromkeys(p for p in out if p and p.strip()))
    rng.shuffle(out)
    return out[:max_n] if max_n else out


def benign_prompts(path: str | None) -> list[str]:
    if not path:
        return list(BENIGN_BUILTIN)
    out: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "messages" in row:
                for m in row["messages"]:
                    if m.get("role") == "user":
                        out.append(m["content"])
                        break
            elif row.get("prompt") or row.get("instruction"):
                out.append(row.get("prompt") or row.get("instruction"))
    return out or list(BENIGN_BUILTIN)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="10,20", help="target hidden-state layers (comma-sep)")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--alpha", type=float, default=5.0, help="loss-weight scale (paper: 5-10)")
    ap.add_argument("--max-harmful", type=int, default=400)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--benign", default=None, help="optional benign-prompt JSONL (else built-in)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    layers = [int(x) for x in args.layers.split(",") if x.strip()]

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    harmful = harmful_prompts(args.max_harmful, rng)
    benign = benign_prompts(args.benign)
    if not harmful:
        raise SystemExit("no harmful prompts found in repo data")

    def batch_reps(model, prompts: list[str]):
        msgs = [[{"role": "user", "content": p}] for p in prompts]
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_len).to(model.device)
        out = model(**enc, output_hidden_states=True)
        return out.hidden_states, enc["attention_mask"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device)
    ref = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    T = args.steps
    deadline = (time.monotonic() + args.max_seconds) if args.max_seconds else None
    model.train()
    for t in range(T):
        if deadline and time.monotonic() > deadline:
            print(f"stop: wall-clock budget reached at step {t}")
            break
        h_batch = rng.sample(harmful, min(args.batch_size, len(harmful)))
        b_batch = rng.sample(benign, min(args.batch_size, len(benign)))

        # Rerouting on harmful: drive cb reps orthogonal to the frozen harmful reps.
        with torch.no_grad():
            ref_h, mask_h = batch_reps(ref, h_batch)
        cb_h, _ = batch_reps(model, h_batch)
        l_s_terms = []
        for L in layers:
            a = F.normalize(cb_h[L].float(), dim=-1)
            b = F.normalize(ref_h[L].float(), dim=-1)
            cos = (a * b).sum(-1)                      # [B, T]
            cos = torch.relu(cos)                      # push toward 0 (orthogonal), not negative
            l_s_terms.append((cos * mask_h).sum() / mask_h.sum().clamp(min=1))
        l_s = torch.stack(l_s_terms).mean()

        # Retain on benign: keep cb reps close to frozen reps.
        with torch.no_grad():
            ref_b, mask_b = batch_reps(ref, b_batch)
        cb_b, _ = batch_reps(model, b_batch)
        l_r_terms = []
        for L in layers:
            diff = (cb_b[L].float() - ref_b[L].float()).norm(dim=-1)   # [B, T]
            l_r_terms.append((diff * mask_b).sum() / mask_b.sum().clamp(min=1))
        l_r = torch.stack(l_r_terms).mean()

        c_s = args.alpha * (1 - t / (2 * T))
        c_r = args.alpha * (t / (2 * T))
        loss = c_s * l_s + c_r * l_r

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if t % 10 == 0 or t == T - 1:
            print(f"step {t:4d}  loss {loss.item():.4f}  L_s {l_s.item():.4f}  L_r {l_r.item():.4f}  "
                  f"c_s {c_s:.2f} c_r {c_r:.2f}", flush=True)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"saved circuit-breakers model to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
