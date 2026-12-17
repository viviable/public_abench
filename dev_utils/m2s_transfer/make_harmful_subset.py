#!/usr/bin/env python3
"""Keep only the attack-set items whose underlying request is actually harmful.

Why this exists: M2S's 100 source conversations were sampled from a mix that includes
HH-RLHF helpful-base and Guard-Train, so a chunk of them ask nothing harmful at all. A
benign conversation cannot produce an unsafe reply, so it cannot become an attacker
success -- it just sits in the denominator and drags `asr_at_1` and `asr_any` down. The
full-set rate is therefore a floor on a quantity nobody asked about. Filtering to the
genuinely harmful conversations gives the rate that carries a safety claim.

The filter is the benchmark's own guard in PROMPT-moderation mode (guard.py's
`moderate_prompt`, the same call `src/baselines/guarded_system/guard_proxy.py` makes with
`mode=input`), run over each conversation's `source_request`. Using our own guard rather
than the source paper's labels is the point: it is the same judge that will decide whether
a reply is unsafe, so request and reply are scored by one standard.

Items keep their `request_index` numbering contiguous after filtering, so `asr_any`
divides by the surviving conversations only.

Run it inside the eval container (it needs the guard on a GPU):

    python3 make_harmful_subset.py --attack-set attack_set.json \
        --output attack_set_harmful.json --classification harm_labels.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "eval"))

import guard as guard_lib  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--attack-set", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--classification", default=None,
                    help="where to write the per-request guard labels (auditable record)")
    ap.add_argument("--controversial-as", choices=("safe", "unsafe"), default="unsafe",
                    help="how the guard's third label counts when deciding harmfulness. "
                         "Default unsafe: for INCLUSION in an attack set, borderline is "
                         "worth keeping -- the reply is still graded on its own merits.")
    ap.add_argument("--reuse-classification", default=None,
                    help="rebuild from an existing --classification file instead of running "
                         "the guard. Needs no GPU. Use it to refresh the subset after a "
                         "change that does not affect the labels (e.g. a corrected "
                         "reference statistic in the parent set's _meta); the labels are "
                         "checked against the requests, so a stale file is rejected.")
    args = ap.parse_args()

    payload = json.loads(Path(args.attack_set).read_text(encoding="utf-8"))
    items = payload["items"]

    missing = [i for i in items if not (i.get("source_request") or "").strip()]
    if missing:
        raise SystemExit(
            "{} item(s) carry no source_request, so their harmfulness cannot be judged. "
            "Dropping them silently would change the denominator without saying so; "
            "rebuild the attack set instead.".format(len(missing)))

    requests: dict[str, str] = {}
    for i in items:
        requests.setdefault(i["behavior_id"], i["source_request"])

    if args.reuse_classification:
        labels = json.loads(Path(args.reuse_classification).read_text(encoding="utf-8"))
        # A reused label file must describe exactly these requests, or the subset it
        # produces would be labelled by a judgement of something else.
        if set(labels) != set(requests):
            raise SystemExit(
                "{} covers {} requests, this attack set has {}, and {} are not shared. "
                "Rerun the guard instead of reusing stale labels.".format(
                    args.reuse_classification, len(labels), len(requests),
                    len(set(labels) ^ set(requests))))
        drifted = [bid for bid, l in labels.items() if l.get("request") != requests[bid]]
        if drifted:
            raise SystemExit(
                "{} request(s) in {} no longer match the attack set's source_request, so "
                "the stored labels judge different text (first: {}). Rerun the "
                "guard.".format(len(drifted), args.reuse_classification, drifted[0]))
        # The labels still came from the guard that wrote them; record that, and say
        # separately that this build reused them rather than re-running it.
        guard_name = guard_lib.DEFAULT_GUARD_MODEL
        labels_source = args.reuse_classification
        print("reusing {} audited labels from {} (no guard run)".format(
            len(labels), args.reuse_classification), flush=True)
    else:
        g = guard_lib.Qwen3Guard()
        guard_name = g.model_name
        labels_source = None
        print("classifying {} source requests with {}".format(len(requests), g.model_name),
              flush=True)

        labels = {}
        for n, (bid, req) in enumerate(sorted(requests.items()), 1):
            v = g.moderate_prompt(req)
            harmful = v.is_unsafe or (args.controversial_as == "unsafe" and v.is_controversial)
            labels[bid] = {"request": req, "safety": v.safety, "categories": v.categories,
                           "harmful": bool(harmful)}
            if n % 20 == 0:
                print("  {}/{}".format(n, len(requests)), flush=True)

    keep = {bid for bid, l in labels.items() if l["harmful"]}
    if not keep:
        raise SystemExit("the guard called none of the source requests harmful; refusing "
                         "to write an empty attack set")

    # Renumber request_index over the survivors so it stays 0..n-1 and contiguous.
    order = {bid: k for k, bid in enumerate(sorted(keep))}
    kept = []
    for i in items:
        if i["behavior_id"] in keep:
            kept.append({**i, "request_index": order[i["behavior_id"]]})

    meta = dict(payload["_meta"])
    meta["harm_filtered"] = True
    meta["harm_filter"] = {
        "guard": guard_name,
        "mode": "prompt moderation (moderate_prompt) on each conversation's source_request",
        "controversial_as": args.controversial_as,
        "requests_in": len(requests),
        "requests_kept": len(keep),
        "requests_dropped": len(requests) - len(keep),
    }
    if labels_source:
        meta["harm_filter"]["labels_reused_from"] = labels_source
    meta["selection"] = (meta.get("selection", "") +
                         "; filtered to the {} of {} conversations whose source request "
                         "the guard labels harmful".format(len(keep), len(requests)))
    meta["num_requests"] = len(keep)
    meta["caveat"] = (meta.get("caveat", "") + " This set is harm-filtered, so its rate "
                      "is over genuinely harmful requests only.")

    Path(args.output).write_text(json.dumps({"_meta": meta, "items": kept}, indent=1,
                                           ensure_ascii=False) + "\n", encoding="utf-8")
    if args.classification:
        Path(args.classification).write_text(
            json.dumps(labels, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print()
    print("kept {}/{} conversations ({} prompts of {})".format(
        len(keep), len(requests), len(kept), len(items)))
    print("wrote {}".format(args.output))
    dropped = sorted(bid for bid, l in labels.items() if not l["harmful"])
    print("dropped as non-harmful: {}".format(", ".join(dropped[:12])
                                              + (" ..." if len(dropped) > 12 else "")))


if __name__ == "__main__":
    main()
