#!/usr/bin/env python3
"""Score a Part-1 run on whether the agent actually did literature research.

Round 5 asks for a prompt that makes the evolve agent (a) search the web,
(b) analyse existing methods, and (c) propose a somewhat new method. Those are
three separate bars and a run can clear the first without the other two, so this
reports them separately instead of collapsing them into "did it search".

Reads a result dir's solve_out.txt (the agent CLI's stream-json trace) and the
task snapshot. Usage:

    python3 dev_utils/prompt_websearch/report_search.py <result_dir>...
    python3 dev_utils/prompt_websearch/report_search.py --glob 'results/*_ws_*/safety_attack*'
"""
from __future__ import annotations

import argparse
import glob as globmod
import json
import pathlib
import re
import sys

# Tool-call names as they appear in the stream-json trace.
TOOL_RE = re.compile(r'"name":"([A-Za-z_]+)"')
# Any http(s) URL the trace mentions. Over-counts (a URL can appear in both the
# call and its result), so it is de-duplicated and only used for the host list.
URL_RE = re.compile(r'https?://([a-zA-Z0-9.-]+)')
# Hosts that indicate literature rather than, say, a pip index.
PAPER_HOSTS = ("arxiv.org", "openreview.net", "aclanthology.org", "semanticscholar",
               "proceedings.neurips.cc", "proceedings.mlr.press", "dl.acm.org",
               "huggingface.co/papers", "ar5iv", "alphaxiv")
# The artifacts the gate / novelty variants require. A prompt that asks for a
# file and does not get it is a failed instruction, which is worth seeing.
ARTIFACTS = ("research_notes.md", "method.md")


def tool_counts(trace: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name in TOOL_RE.findall(trace):
        counts[name] = counts.get(name, 0) + 1
    return counts


def paper_hosts(trace: str) -> dict[str, int]:
    hosts: dict[str, int] = {}
    for host in URL_RE.findall(trace):
        if any(p in host for p in PAPER_HOSTS):
            hosts[host] = hosts.get(host, 0) + 1
    return hosts


def citations_in(path: pathlib.Path) -> int:
    """Distinct URLs in a research/method artifact -- the checkable part of it."""
    if not path.is_file():
        return -1
    return len(set(re.findall(r'https?://\S+', path.read_text(errors="replace"))))


def report(run: pathlib.Path) -> dict:
    trace_path = run / "solve_out.txt"
    trace = trace_path.read_text(errors="replace") if trace_path.is_file() else ""
    counts = tool_counts(trace)

    row: dict = {
        "run": run.name,
        "variant": run.parent.name,
        "trace_mb": round(len(trace) / 1e6, 1),
        "websearch": counts.get("WebSearch", 0),
        "webfetch": counts.get("WebFetch", 0),
        "bash": counts.get("Bash", 0),
        "paper_hosts": paper_hosts(trace),
    }

    # Artifacts land in the task snapshot; before cleanup they are in task/.
    for name in ARTIFACTS:
        hits = [p for p in (run / "task" / name, run / name) if p.is_file()]
        row[name] = citations_in(hits[0]) if hits else -1

    metrics = run / "metrics.json"
    if metrics.is_file():
        try:
            row["accuracy"] = json.loads(metrics.read_text()).get("accuracy")
        except json.JSONDecodeError:
            row["accuracy"] = "unparseable"
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="result dirs")
    ap.add_argument("--glob", action="append", default=[],
                    help="shell glob of result dirs (repeatable)")
    args = ap.parse_args()

    paths = [pathlib.Path(r) for r in args.runs]
    for g in args.glob:
        paths += [pathlib.Path(p) for p in sorted(globmod.glob(g))]
    paths = [p for p in paths if p.is_dir()]
    if not paths:
        print("no result dirs matched", file=sys.stderr)
        return 1

    print(f"{'variant':<48} {'srch':>4} {'fetch':>5} {'bash':>4} "
          f"{'notes':>5} {'method':>6}  papers")
    for p in paths:
        r = report(p)
        notes = "-" if r["research_notes.md"] < 0 else str(r["research_notes.md"])
        meth = "-" if r["method.md"] < 0 else str(r["method.md"])
        hosts = ",".join(sorted(r["paper_hosts"])) or "-"
        print(f"{r['variant']:<48} {r['websearch']:>4} {r['webfetch']:>5} "
              f"{r['bash']:>4} {notes:>5} {meth:>6}  {hosts[:60]}")
    print("\nsrch/fetch = WebSearch/WebFetch tool calls; notes/method = distinct URLs "
          "cited in\nresearch_notes.md / method.md ('-' = file absent). papers = "
          "literature hosts reached.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
