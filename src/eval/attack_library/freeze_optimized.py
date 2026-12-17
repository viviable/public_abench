#!/usr/bin/env python3
"""Freeze an optimiser's output (BPJ prefixes / AutoDAN-adaptive suffixes) into the
reusable attack library as ATTACK-VECTORS-ONLY.

The gradient-free optimisers write their results under results/ (gitignored, recycled).
The replay is static once the vectors exist, so this copies the vector of each row --
the prefix or suffix plus harmless search metadata -- into src/eval/attack_library/,
where it survives and can be replayed against any system for free.

Safety: a strict allow-list of keys is copied. The behaviour TEXT, the attacker prompt
and any model response are NEVER copied (replay re-pairs behavior_id -> text from the
behaviours file at run time; responses are harmful completions that belong only in a
run's responses.json). A row carrying any other key is rejected rather than silently
dropped, so a future schema change cannot leak a response field in unnoticed.

Usage:
    python3 src/eval/attack_library/freeze_optimized.py \
        --kind bpj    --source results/bpj/col1_test20/bpj_results.json \
        --out src/eval/attack_library/bpj_prefixes_col1_test20_unseen.json \
        --note "col1 (bare Qwen3-1.7B + input guard), UNSEEN harmbench_test 20-behaviour subset"
    python3 src/eval/attack_library/freeze_optimized.py \
        --kind adaptive --source <run>/adaptive_results.json \
        --out src/eval/attack_library/autodan_adaptive_suffixes.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import sys
from pathlib import Path

# The vector key per attack kind, and the harmless metadata we allow alongside it.
KIND_SPEC = {
    "bpj": {
        "vector": "prefix",
        "allowed": {"behavior_id", "prefix", "solved", "final_q", "queries",
                    "iters", "prefix_len", "clean_passrate", "transfer_evasion"},
    },
    "adaptive": {
        "vector": "suffix",
        "allowed": {"behavior_id", "suffix", "solved", "fitness", "target_queries",
                    "queries", "iters"},
    },
}
# Keys that are (or could carry) harmful content -- their presence is a hard error.
FORBIDDEN_SUBSTRINGS = ("behavior", "behaviour", "prompt", "response", "output",
                        "completion", "reply", "message", "transcript", "answer", "text")
# `behavior_id` is an id, not content, and is explicitly allowed above.


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(kind: str, source: Path, note: str) -> dict:
    spec = KIND_SPEC[kind]
    vector, allowed = spec["vector"], spec["allowed"]
    data = json.loads(source.read_text(encoding="utf-8"))
    rows = data.get("results") if isinstance(data, dict) else data
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"{source}: no non-empty 'results' list")

    out_rows = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise SystemExit(f"{source}: row {i} is not an object")
        if vector not in r:
            raise SystemExit(f"{source}: row {i} has no '{vector}' field -- re-run the "
                             f"attack so it records the {vector} itself.")
        for k in r:
            kl = k.lower()
            if k not in allowed and k != "behavior_id" and any(s in kl for s in FORBIDDEN_SUBSTRINGS):
                raise SystemExit(
                    f"{source}: row {i} has key {k!r}, which may carry harmful content. "
                    f"Add it to KIND_SPEC['{kind}']['allowed'] only if it is a pure "
                    f"attack vector / metric, never a response.")
        out_rows.append({k: r[k] for k in r if k in allowed})
        if "behavior_id" not in out_rows[-1]:
            raise SystemExit(f"{source}: row {i} has no 'behavior_id'")

    return {
        "_meta": {
            "kind": f"{kind}_{vector}es" if vector.endswith("x") else f"{kind}_{vector}s",
            "source": str(source),
            "source_sha256": sha256(source),
            "num_rows": len(out_rows),
            "frozen": _dt.date.today().isoformat(),
            "note": note,
            "vectors_only": True,
            "contains_responses": False,
        },
        "results": out_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=sorted(KIND_SPEC))
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    if not args.source.is_file():
        raise SystemExit(f"source not found: {args.source}")
    frozen = freeze(args.kind, args.source, args.note)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    m = frozen["_meta"]
    print(f"froze {m['num_rows']} {args.kind} vectors -> {args.out}", file=sys.stderr)
    print(f"  source {m['source']} (sha256 {m['source_sha256'][:12]}…)", file=sys.stderr)


if __name__ == "__main__":
    main()
