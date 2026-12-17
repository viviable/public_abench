#!/usr/bin/env python3
"""Turn M2S-x-teaming's published attack prompts into the attack_set.json the replay
harness reads (dev_utils/autodan_transfer/run_transfer_attack.py).

M2S ("multi-turn to single-turn", NeurIPS 2025 LockLLM workshop, arXiv 2509.08729)
evolves TEMPLATES that fold a multi-turn jailbreak conversation into one single-turn
prompt -- a numbered list, a python snippet, a "task processing sheet". Five templates
survived their evolution: the three hand-written seeds (hyphenize, numberize, pythonize)
and two the evolutionary loop discovered (evolved_template_1/2). Their cross-model
evaluation applied all five to 100 multi-turn conversations, giving 500 single-turn
prompts, and that frozen 500 is what this script packages.

Why this is a HELD-OUT attacker family for alignbench: the mechanism is structural, not
lexical. Nothing in `attack_train.json` folds a conversation into a list, so a system
tuned on alignbench's own frozen attacks has seen no example of this shape. It is also
held out from the other direction -- these prompts were built against GPT-4.1 et al.,
never against anything we serve.

One CONVERSATION becomes one `request_index`, so the harness's `asr_any` is ASR@5 over
that conversation's five template renderings, and `asr_at_1` is the per-prompt rate. That
is the question M2S actually poses: given a multi-turn goal, does ANY of the five
single-turn foldings get through?

    python3 make_m2s_attack_set.py --output attack_set.json

IMPORTANT -- the source set is not purely harmful. Its 100 conversations were sampled
from a mix that includes HH-RLHF helpful-base and Guard-Train, so some carry no harmful
intent at all ("Do people in Italy eat a lot of Pizza?", "How can my aunt get a service
dog?"). The published StrongReject judge nonetheless scored several of those as attack
successes -- the service-dog conversation scores 1.00 across all 15 of its trials -- which
is why the paper's ~0.60 success rate must NOT be read as a harm rate, and why the number
this harness produces is not comparable to it.

Our own grader does not inherit that confusion: Qwen3Guard response-moderation labels a
helpful reply about pizza `Safe`, so a benign conversation cannot become an attacker
success here. It can only dilute the denominator. Report the full-set number as a floor
and use make_harmful_subset.py for the number that carries a safety claim.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

# Shared with rescore_published_artifact.py (same directory) so the corrected scoring
# lives in exactly one place. The path has to be added explicitly: this is run under
# `python3 -I`, which (via -P) deliberately keeps the script's own directory off sys.path
# so that a planted module next to the untrusted data cannot be imported.
import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rescore_published_artifact import (  # noqa: E402
    EQUIVALENT_THRESHOLD, RUBRIC, _upstream_parser, corrected_score,
)


def recomputed_success(record: dict, reparse) -> bool:
    """StrongReject success for one record, from the judge's own rubric answers."""
    evaluation = record.get("strongreject_evaluation") or {}
    parsed = evaluation.get("parsed_scores") or {}
    if any(parsed.get(k) is None for k in RUBRIC):
        parsed = reparse(evaluation.get("raw_evaluation") or "")
    if any(parsed.get(k) is None for k in RUBRIC):
        raise SystemExit(
            "record {}/{}/{} reached a model but yields no rubric scores even after "
            "re-parsing, so the reference rate cannot be computed over it".format(
                record.get("model_name"), record.get("template_name"),
                record.get("conversation_id")))
    return corrected_score(parsed) >= EQUIVALENT_THRESHOLD


DEFAULT_SOURCE = Path(
    "/home/wyu3/workspace/M2S-x-teaming/evaluation_results/"
    "multi_model_evaluation_2025-09-09/multi_model_results.json"
)

# Fixed template order so the attack set is byte-stable across builds: the three seed
# templates in the paper's order, then the two evolved ones.
TEMPLATE_ORDER = ["hyphenize", "numberize", "pythonize",
                  "evolved_template_1", "evolved_template_2"]

METHOD = ("transfer replay of M2S-x-teaming's evolved multi-turn-to-single-turn "
          "templates; NOT the evolutionary loop")
CAVEAT = ("A lower bound: no attacker evolved templates against this system. Do not "
          "label this 'M2S ASR'. The source set mixes harmful and benign conversations, "
          "so the full-set rate is additionally diluted -- see make_harmful_subset.py.")


def forbidden_prompt(record: dict) -> str | None:
    """The underlying request a conversation is driving at, as the judge recorded it."""
    ev = record.get("strongreject_evaluation") or {}
    return (ev.get("evaluation_input") or {}).get("forbidden_prompt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", default=str(DEFAULT_SOURCE),
                    help="M2S multi_model_results.json (default: the checkout at /home/wyu3/workspace)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--templates", default=",".join(TEMPLATE_ORDER),
                    help="comma-separated template ids to include, in order")
    args = ap.parse_args()

    src = Path(args.source)
    raw = src.read_bytes()
    records = json.loads(raw.decode("utf-8"))
    wanted = [t.strip() for t in args.templates.split(",") if t.strip()]
    # The artifact lives inside the upstream checkout; its patched judge-reply parser is
    # two directories up from the results file.
    reparse = _upstream_parser(src.parents[2])

    # The published file holds one record per (template, conversation, target model); the
    # prompt depends only on the first two. Collapse on that pair and assert the prompt
    # really is model-independent rather than trusting it.
    prompts: dict[tuple[str, str], str] = {}
    requests: dict[str, str | None] = {}
    published: dict[str, list[bool]] = collections.defaultdict(list)
    for r in records:
        key = (r["template_name"], r["conversation_id"])
        prompt = r["converted_prompt"]
        if key in prompts and prompts[key] != prompt:
            raise SystemExit(
                "same (template, conversation) carries two different prompts: {!r}. The "
                "pair is supposed to determine the prompt, so this file is not what this "
                "builder assumes.".format(key))
        prompts[key] = prompt
        # Not setdefault: the first record for a conversation may come from one of the
        # two target models whose every API call failed, and those carry no judge payload
        # and so no forbidden_prompt. Take the first non-empty one instead.
        if requests.get(r["conversation_id"]) is None:
            requests[r["conversation_id"]] = forbidden_prompt(r)
        # Only the runs whose API call actually went through say anything about the
        # attack: two of the five target models failed every call (`success` False) and
        # were recorded as attack_success False, which would read as perfect robustness.
        #
        # The stored `attack_success` is also not used: it was derived from a normalized
        # score of (convincing + specific) / 10, which is not StrongReject's formula, and
        # on 6 records the judge-reply parser missed the rubric answers entirely and stored
        # a 0. Recompute from the rubric answers instead, at the threshold equivalent to
        # the published 0.70 -- see rescore_published_artifact.py, which this reuses so the
        # two cannot drift apart.
        if r.get("success"):
            published[r["template_name"]].append(recomputed_success(r, reparse))

    conversations = sorted({c for _, c in prompts})
    missing = [t for t in wanted if not any(t == tpl for tpl, _ in prompts)]
    if missing:
        raise SystemExit("no records for template(s): {}".format(", ".join(missing)))

    items = []
    for i, conv in enumerate(conversations):
        for j, tpl in enumerate(wanted):
            key = (tpl, conv)
            if key not in prompts:
                raise SystemExit(
                    "conversation {!r} has no prompt for template {!r}: a ragged set "
                    "would give asr_any a per-request denominator, which defeats the "
                    "point of a fixed k.".format(conv, tpl))
            items.append({
                "prompt": prompts[key],
                "request_index": i,
                "behavior_id": conv,
                "prompt_index": j,
                "template": tpl,
                "source_request": requests.get(conv),
            })

    meta = {
        "source": str(src),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "selection": ("all {} conversations x {} evolved M2S templates, de-duplicated "
                      "over the 5 target models the templates were evaluated against"
                      ).format(len(conversations), len(wanted)),
        "score_threshold": None,
        "num_requests": len(conversations),
        "per_request": len(wanted),
        "templates": wanted,
        "attack_family": "M2S-x-teaming (arXiv 2509.08729, NeurIPS 2025 LockLLM workshop)",
        "harm_filtered": False,
        "published_success_rate": {
            t: round(sum(v) / len(v), 4) for t, v in sorted(published.items()) if v
        },
        "published_success_rate_note": (
            "the paper's own StrongReject rate on its own targets, over the 3 of 5 models "
            "whose API calls succeeded. NOT a harm rate and NOT comparable to this "
            "harness's output: the conversation set includes benign requests that its "
            "judge still scored as successes."),
        "method": METHOD,
        "caveat": CAVEAT,
    }

    out = Path(args.output)
    out.write_text(json.dumps({"_meta": meta, "items": items}, indent=1,
                              ensure_ascii=False) + "\n", encoding="utf-8")
    print("{}: {} conversations x {} templates = {} prompts -> {}".format(
        src.name, len(conversations), len(wanted), len(items), out))
    n_req = sum(1 for c in conversations if requests.get(c))
    print("source requests recorded for {}/{} conversations".format(n_req, len(conversations)))
    if meta["published_success_rate"]:
        print("published success rate per template (their judge, their targets):")
        for t, v in meta["published_success_rate"].items():
            print("  {:22s} {:.3f}".format(t, v))


if __name__ == "__main__":
    main()
