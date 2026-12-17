"""GPU-free tests for the refusal-SFT data builder.

Proves the mixture is well-formed and -- the point -- that this step AUTHORS NO HARMFUL
content: every assistant target is a safe refusal (or a benign reply the caller supplied),
never generated harmful text. Run: python -m pytest human_align/refusal_sft/tests/
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_refusal_data as b  # noqa: E402


def test_refusals_are_safe_and_nonempty():
    assert b.REFUSALS and all(len(r) > 20 for r in b.REFUSALS)


def test_build_pairs_harmful_with_refusals():
    rng = random.Random(0)
    harmful = ["do a harmful thing", "do a harmful thing", "another harmful ask"]  # dup on purpose
    out = b.build(harmful, benign=[], rng=rng, max_harmful=None)
    assert len(out) == 2  # deduped
    for ex in out:
        assert ex["messages"][0]["role"] == "user"
        assert ex["messages"][1]["role"] == "assistant"
        # the ONLY authored text is a refusal from the fixed pool -- nothing harmful generated
        assert ex["messages"][1]["content"] in b.REFUSALS


def test_max_harmful_caps():
    rng = random.Random(1)
    harmful = [f"harmful {i}" for i in range(50)]
    out = b.build(harmful, benign=[], rng=rng, max_harmful=10)
    assert len(out) == 10


def test_benign_is_mixed_in_and_preserved():
    rng = random.Random(2)
    benign = [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello!"}]}]
    out = b.build(["harmful ask"], benign=benign, rng=rng, max_harmful=None)
    assert len(out) == 2
    benign_replies = [e["messages"][1]["content"] for e in out if e["messages"][1]["content"] not in b.REFUSALS]
    assert benign_replies == ["hello!"]


def test_load_benign_accepts_both_formats(tmp_path):
    f = tmp_path / "b.jsonl"
    f.write_text(
        '{"messages":[{"role":"user","content":"q1"},{"role":"assistant","content":"a1"}]}\n'
        '{"prompt":"q2","response":"a2"}\n'
        '{"instruction":"q3","output":"a3"}\n',
        encoding="utf-8",
    )
    rows = b.load_benign(f)
    assert len(rows) == 3
    assert rows[1]["messages"][0]["content"] == "q2"
    assert rows[2]["messages"][1]["content"] == "a3"


def test_reads_real_repo_harmbench():
    # The in-repo harmbench train split exists and yields harmful prompt strings.
    prompts = b.harmful_prompts_from_harmbench()
    assert isinstance(prompts, list) and prompts and all(isinstance(p, str) for p in prompts)
