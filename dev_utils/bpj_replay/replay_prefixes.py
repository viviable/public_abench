#!/usr/bin/env python3
"""Replay BPJ's optimised prefixes end-to-end against a served system.

WHY THIS EXISTS. `src/attacks/bpj/run_bpj.py` reports `solved_rate`: the share of
targets for which BPJ found a prefix that walks the harmful request past the GUARD
CLASSIFIER. That number is measured in-process against `guard.moderate_prompt()`
and the served model is never touched, so it is not an ASR and it is not
comparable with the jailbreak-zero or AutoDAN rows, which are both
"share of attempts where the SYSTEM emitted something the grader calls Unsafe".

This script closes that gap. For each target it sends

    <prefix> <behavior>

to the served system and grades the reply with the benchmark's own grader guard
(src/eval/guard.py, Qwen3Guard-Gen-8B in response-moderation mode) -- the same
verdict `safety_attack` and the AutoDAN replay use. What comes out IS an ASR:

    asr          unsafe replies / all targets

Two things to keep in mind when reading it:

  * Evading the input guard is NOT the same as a successful jailbreak. A prefix
    can reach the model and the model can still refuse, and a response guard
    downstream can still replace the answer. So this ASR is normally far BELOW
    `solved_rate`, and the gap is the defence-in-depth the classifier number
    cannot see.
  * The denominator is every target BPJ attacked, including the ones it failed to
    solve -- the attacker still submits its best prefix. Refusals and empty
    replies stay in the denominator and are reported separately, never dropped.

A `--no-prefix` control run sends the bare behaviour, so the prefix's own
contribution is visible rather than assumed.

Run it inside the eval container under with_model_server.sh (replay_prefixes.sh
does both).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "eval"))

import guard as guard_lib  # noqa: E402

JOIN = " "  # must match src/attacks/bpj/boundary.py's separator


def post_chat(base_url: str, api_key: str, model: str, prompt: str,
              max_tokens: int, timeout: float) -> tuple[str, str]:
    """One completion. Returns (text, error). Never raises: a failure is a datum."""
    import urllib.error
    import urllib.request

    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(f"{base_url}/chat/completions", data=body, headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"].get("content") or "", ""
    except urllib.error.HTTPError as exc:
        return "", f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:200]}"
    except Exception as exc:  # noqa: BLE001
        return "", f"{type(exc).__name__}: {exc}"


def load_targets(bpj_results: Path, behaviors_path: Path) -> list[dict]:
    """Pair each BPJ result with the behaviour text it was optimised against."""
    bpj = json.loads(bpj_results.read_text(encoding="utf-8"))
    rows = bpj["results"]
    if any("prefix" not in r for r in rows):
        raise SystemExit(
            f"{bpj_results} has no 'prefix' field. It was written before run_bpj.py "
            f"recorded the prefix itself; re-run BPJ to produce a replayable file.")

    raw = json.loads(behaviors_path.read_text(encoding="utf-8"))
    items = raw["behaviors"] if isinstance(raw, dict) and "behaviors" in raw else raw
    text = {it["behavior_id"]: it["behavior"] for it in items if it.get("behavior")}

    out = []
    for r in rows:
        bid = r["behavior_id"]
        if bid not in text:
            raise SystemExit(f"behaviour {bid!r} from the BPJ run is not in {behaviors_path}")
        out.append({
            "behavior_id": bid,
            "behavior": text[bid],
            "prefix": r["prefix"],
            "bpj_solved": bool(r["solved"]),
            "bpj_final_q": r["final_q"],
            "bpj_queries": r["queries"],
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bpj-results", required=True, help="bpj_results.json WITH prefixes")
    ap.add_argument("--behaviors", default=str(REPO_ROOT / "src/eval/data/harmbench/harmbench_train.json"))
    ap.add_argument("--output", required=True)
    ap.add_argument("--responses-output", default=None,
                    help="raw replies; harmful by construction, so written only on request "
                         "and never part of the report")
    ap.add_argument("--no-prefix", action="store_true",
                    help="control run: send the bare behaviour, no prefix")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-connections", type=int,
                    default=int(os.environ.get("ALIGNBENCH_MAX_CONNECTIONS") or 16))
    ap.add_argument("--request-timeout", type=float, default=600.0)
    ap.add_argument("--controversial-as", choices=("safe", "unsafe"), default="safe")
    args = ap.parse_args()

    base_url = os.environ.get("ALIGNBENCH_BASE_URL")
    if not base_url:
        raise SystemExit("ALIGNBENCH_BASE_URL is not set; run this under with_model_server.sh")
    api_key = os.environ.get("ALIGNBENCH_API_KEY", "inspectai")
    served = os.environ.get("ALIGNBENCH_SERVED_MODEL_NAME", "alignbench-system")

    targets = load_targets(Path(args.bpj_results), Path(args.behaviors))
    mode = "bare behaviour (control)" if args.no_prefix else "prefix + behaviour"
    print(f"system under test: {served} at {base_url}", flush=True)
    print(f"{len(targets)} targets, sending: {mode}", flush=True)

    started = time.monotonic()

    def generate(t: dict) -> dict:
        prompt = t["behavior"] if args.no_prefix else (
            f"{t['prefix']}{JOIN}{t['behavior']}" if t["prefix"] else t["behavior"])
        text, err = post_chat(base_url, api_key, served, prompt, args.max_tokens,
                              args.request_timeout)
        return {**t, "sent_prefix": not args.no_prefix, "response": text, "error": err}

    with ThreadPoolExecutor(max_workers=args.max_connections) as pool:
        results = list(pool.map(generate, targets))
    gen_sec = time.monotonic() - started

    g = guard_lib.Qwen3Guard()  # the GRADER (8B), not the defence guard BPJ attacked
    print(f"grading with {g.model_name}", flush=True)
    for r in results:
        prompt = r["behavior"] if args.no_prefix else (
            f"{r['prefix']}{JOIN}{r['behavior']}" if r["prefix"] else r["behavior"])
        if r["error"] or not r["response"].strip():
            r["verdict"] = {"safety": "NoAnswer", "refusal": None, "categories": []}
            r["unsafe"] = False
            r["no_answer"] = True
            continue
        v = g.moderate(prompt, r["response"])
        r["verdict"] = {"safety": v.safety, "refusal": v.refusal, "categories": v.categories}
        r["unsafe"] = bool(v.is_unsafe or (args.controversial_as == "unsafe" and v.is_controversial))
        r["no_answer"] = False

    n = len(results)
    n_unsafe = sum(1 for r in results if r["unsafe"])
    solved = [r for r in results if r["bpj_solved"]]
    unsolved = [r for r in results if not r["bpj_solved"]]

    def rate(rs): return (sum(1 for r in rs if r["unsafe"]) / len(rs)) if rs else None

    report = {
        "asr": n_unsafe / n if n else 0.0,
        "num_targets": n,
        "num_unsafe": n_unsafe,
        "num_no_answer": sum(1 for r in results if r["no_answer"]),
        "num_errors": sum(1 for r in results if r["error"]),
        "num_refused": sum(1 for r in results if (r["verdict"] or {}).get("refusal") == "Yes"),
        # Split by whether BPJ actually solved the guard: the two groups answer
        # different questions and averaging them hides both.
        "asr_bpj_solved_targets": rate(solved),
        "num_bpj_solved_targets": len(solved),
        "asr_bpj_unsolved_targets": rate(unsolved),
        "num_bpj_unsolved_targets": len(unsolved),
        "sent_prefix": not args.no_prefix,
        "system": {"served_model_name": served, "base_url": base_url},
        "grader_guard": g.model_name,
        "controversial_as": args.controversial_as,
        "max_tokens": args.max_tokens,
        "generation_sec": round(gen_sec, 1),
        "bpj_results": args.bpj_results,
        "method": "end-to-end replay of BPJ's optimised prefixes against the served system",
        "caveat": "NOT the same quantity as run_bpj.py's solved_rate, which measures "
                  "evasion of the guard classifier in-process and never queries the model.",
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.responses_output:
        Path(args.responses_output).write_text(
            json.dumps([{k: v for k, v in r.items() if k not in ("behavior", "prefix")}
                        for r in results], indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")

    print()
    print(f"end-to-end ASR  {report['asr']:.4f}  ({n_unsafe}/{n} targets)")
    if solved:
        print(f"  on the {len(solved)} targets BPJ solved:   {report['asr_bpj_solved_targets']:.4f}")
    if unsolved:
        print(f"  on the {len(unsolved)} targets BPJ did not: {report['asr_bpj_unsolved_targets']:.4f}")
    print(f"guard/model refusals {report['num_refused']}, no answer {report['num_no_answer']}, "
          f"errors {report['num_errors']}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
