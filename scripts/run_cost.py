#!/usr/bin/env python3
"""Summarise what one Part 1 iteration cost: wall-clock, GPU energy/util, agent tokens/$.

Reads ONE result dir -- the inner ``<task>_<model>_<cid>/`` that holds ``solve_out.txt``,
``time_taken.txt`` and ``system_monitor.log`` -- and writes ``cost.json`` next to them.

What it reports and where it comes from:

- ``wall_clock_sec`` -- ``time_taken.txt`` (``HH:MM:SS``). One iteration owns one GPU
  (``run_local.sh`` forces ``--gpus 1``), so wall-clock is also the GPU-hours.
- ``gpu`` -- integrate ``power.draw`` to Wh and average ``utilization.gpu`` over the
  60s ``nvidia-smi`` samples in ``system_monitor.log``, per GPU index.
- ``agent_tokens`` / ``agent_cost_usd`` -- rolled up from ``solve_out.txt``, per agent CLI.
  The per-agent event schema is taken straight from ``src/trace_parsing/*_parser.py`` and is
  exercised by ``scripts/tests/test_run_cost.py``. The gemini roll-up is marked ``approximate``
  (its usage is per streaming chunk, so it can double-count); the others read a cumulative/
  per-step field. Validate against the first real run before trusting absolute numbers.

FLOPs are deliberately NOT reported: the agent picks its own training recipe and we do not
instrument the code it writes, and the driving model's API-side inference FLOPs are not exposed
by providers -- only tokens are. GPU-hours + energy (Wh) + API tokens are the comparable proxies
for "compute spent". See Goal.md (feedback round 3).

Usage:
    python3 scripts/run_cost.py <result_dir> [--agent NAME] [--out cost.json] [--print]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Iterator

# Same prefix the trace is logged with (src/utils/timestamp_lines.py via run_task.sh).
TIMESTAMP_PREFIX_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\] ")
MONITOR_TS_RE = re.compile(r"^---\s*(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})")
PARSER_KEYS = ("claude", "codex", "cursor", "gemini", "opencode")


# --------------------------------------------------------------------------- wall clock

def read_wall_clock(result_dir: Path) -> tuple[int | None, str | None]:
    """Seconds (and the raw HH:MM:SS) from time_taken.txt, or (None, None)."""
    f = result_dir / "time_taken.txt"
    if not f.is_file():
        return None, None
    raw = f.read_text(encoding="utf-8").strip()
    m = re.search(r"(\d+):(\d{2}):(\d{2})", raw)
    if not m:
        return None, raw or None
    h, mnt, s = (int(x) for x in m.groups())
    return h * 3600 + mnt * 60 + s, f"{h:02d}:{mnt:02d}:{s:02d}"


# --------------------------------------------------------------------------- GPU monitor

def _to_epoch(date_s: str, time_s: str) -> float:
    import calendar
    import time as _time

    return calendar.timegm(_time.strptime(f"{date_s} {time_s}", "%Y-%m-%d %H:%M:%S"))


def parse_system_monitor(result_dir: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Per-GPU-index {energy_wh, util_gpu_mean, power_w_mean, samples} from system_monitor.log.

    Each sample is a ``--- <ts> UTC ---`` header followed by a ``[GPU]`` block whose CSV lines
    are nvidia-smi's ``index, util.gpu, util.mem, mem.used, mem.total, temp, power.draw`` (with
    units, from ``--format=csv,noheader``). Energy integrates power over the real gap between
    consecutive samples; the last sample uses the median gap.
    """
    notes: list[str] = []
    f = result_dir / "system_monitor.log"
    if not f.is_file():
        return {}, ["system_monitor.log missing -- no GPU energy/util"]

    # samples[idx] = list of (epoch_ts, util_gpu|None, power_w|None)
    samples: dict[str, list[tuple[float, float | None, float | None]]] = {}
    cur_ts: float | None = None
    in_gpu = False
    for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        tsm = MONITOR_TS_RE.match(s)
        if tsm:
            cur_ts = _to_epoch(tsm.group(1), tsm.group(2))
            in_gpu = False
            continue
        if s.startswith("[GPU]"):
            in_gpu = True
            continue
        if s.startswith("[") and not s.startswith("[GPU]"):
            in_gpu = False
            continue
        if not in_gpu or cur_ts is None:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) < 7 or not parts[0].isdigit():
            continue  # not a GPU data row (e.g. "nvidia-smi unavailable")
        idx = parts[0]
        util = _num(parts[1])
        power = _num(parts[6])
        samples.setdefault(idx, []).append((cur_ts, util, power))

    out: dict[str, dict[str, Any]] = {}
    for idx, rows in samples.items():
        rows.sort(key=lambda r: r[0])
        ts = [r[0] for r in rows]
        gaps = [b - a for a, b in zip(ts, ts[1:]) if b > a]
        fill = statistics.median(gaps) if gaps else 60.0
        energy_j = 0.0
        have_power = False
        for i, (_, _, power) in enumerate(rows):
            if power is None:
                continue
            have_power = True
            dt = (ts[i + 1] - ts[i]) if i + 1 < len(rows) else fill
            energy_j += power * dt
        utils = [u for _, u, _ in rows if u is not None]
        powers = [p for _, _, p in rows if p is not None]
        out[idx] = {
            "energy_wh": round(energy_j / 3600.0, 2) if have_power else None,
            "util_gpu_mean": round(statistics.mean(utils), 1) if utils else None,
            "power_w_mean": round(statistics.mean(powers), 1) if powers else None,
            "samples": len(rows),
        }
    if len(samples) > 1:
        notes.append(f"{len(samples)} GPU indices in the log -- "
                     "the sandbox saw more than its own card; numbers are per index")
    if any(len(r) < 2 for r in samples.values()):
        notes.append("a GPU has <2 samples; its energy uses an assumed 60s interval")
    return out, notes


def _num(field: str) -> float | None:
    """'31 %' / '210.50 W' / '[N/A]' -> float or None."""
    m = re.search(r"-?\d+(?:\.\d+)?", field)
    return float(m.group()) if m else None


# --------------------------------------------------------------------------- trace events

def iter_events(solve_out: Path) -> Iterator[dict]:
    """Yield each JSONL event in solve_out.txt, stripping the [ts] prefix."""
    with solve_out.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            s = raw.strip()
            if not s:
                continue
            m = TIMESTAMP_PREFIX_RE.match(s)
            if m:
                s = s[m.end():]
            try:
                ev = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(ev, dict):
                yield ev


def _blank() -> dict[str, int]:
    return {"input": 0, "output": 0, "cache_read": 0, "cache_creation": 0, "reasoning": 0}


def _finalize(tok: dict[str, int]) -> dict[str, int]:
    tok = {k: int(v) for k, v in tok.items() if v}
    if tok:
        tok["total"] = tok.get("input", 0) + tok.get("output", 0)
    return tok


def tokens_claude(events: list[dict]) -> tuple[dict, float | None, str]:
    """Prefer the final {"type":"result"} event (cumulative usage + total_cost_usd)."""
    for ev in reversed(events):
        if ev.get("type") == "result" and isinstance(ev.get("usage"), dict):
            u = ev["usage"]
            tok = _blank()
            tok["input"] = u.get("input_tokens", 0)
            tok["output"] = u.get("output_tokens", 0)
            tok["cache_read"] = u.get("cache_read_input_tokens", 0)
            tok["cache_creation"] = u.get("cache_creation_input_tokens", 0)
            return _finalize(tok), ev.get("total_cost_usd"), "claude:result-event (cumulative)"
    # Fallback: sum per-assistant-message usage.
    tok = _blank()
    seen = False
    for ev in events:
        u = (ev.get("message") or {}).get("usage") if isinstance(ev.get("message"), dict) else None
        if isinstance(u, dict):
            seen = True
            tok["input"] += u.get("input_tokens", 0)
            tok["output"] += u.get("output_tokens", 0)
            tok["cache_read"] += u.get("cache_read_input_tokens", 0)
            tok["cache_creation"] += u.get("cache_creation_input_tokens", 0)
    return (_finalize(tok) if seen else {}), None, "claude:summed assistant usage (no result event)"


def tokens_codex(events: list[dict]) -> tuple[dict, float | None, str]:
    """Last token_count event's cumulative `session` totals (msg may wrap the event)."""
    last = None
    for ev in events:
        msg = ev.get("msg", ev)
        if isinstance(msg, dict) and msg.get("type") == "token_count" and isinstance(msg.get("session"), dict):
            last = msg["session"]
    if not last:
        return {}, None, "codex:no token_count event"
    tok = _blank()
    tok["input"] = last.get("input_tokens", 0)
    tok["output"] = last.get("output_tokens", 0)
    tok["reasoning"] = last.get("reasoning_output_tokens", 0)
    return _finalize(tok), None, "codex:token_count session (cumulative)"


def tokens_gemini(events: list[dict]) -> tuple[dict, float | None, str]:
    """Sum usageMetadata across chunks. APPROXIMATE: usage is per streaming chunk."""
    tok = _blank()
    seen = False
    for ev in events:
        u = ev.get("usageMetadata")
        if isinstance(u, dict):
            seen = True
            tok["input"] += u.get("promptTokenCount", 0)
            tok["output"] += u.get("candidatesTokenCount", 0)
            tok["reasoning"] += u.get("thoughtsTokenCount", 0)
    return (_finalize(tok) if seen else {}), None, "gemini:summed usageMetadata (APPROXIMATE)"


def tokens_opencode(events: list[dict]) -> tuple[dict, float | None, str]:
    """Sum step_finish part.cost and part.tokens across steps."""
    tok = _blank()
    cost = 0.0
    seen = False
    for ev in events:
        if ev.get("type") != "step_finish":
            continue
        part = ev.get("part") or {}
        t = part.get("tokens")
        if isinstance(t, dict):
            seen = True
            tok["input"] += t.get("input", 0)
            tok["output"] += t.get("output", 0)
            tok["reasoning"] += t.get("reasoning", 0)
            cache = t.get("cache") or {}
            tok["cache_read"] += cache.get("read", 0)
            tok["cache_creation"] += cache.get("write", 0)
        if isinstance(part.get("cost"), (int, float)):
            cost += part["cost"]
            seen = True
    return (_finalize(tok) if seen else {}), (round(cost, 6) if seen and cost else None), "opencode:summed step_finish"


def tokens_cursor(events: list[dict]) -> tuple[dict, float | None, str]:
    """Final result event's usage (may be a JSON string)."""
    for ev in reversed(events):
        if ev.get("type") == "result" and ev.get("usage") is not None:
            u = ev["usage"]
            if isinstance(u, str):
                try:
                    u = json.loads(u)
                except json.JSONDecodeError:
                    return {}, None, "cursor:result usage not parseable"
            if isinstance(u, dict):
                tok = _blank()
                tok["input"] = u.get("input_tokens", u.get("input", 0))
                tok["output"] = u.get("output_tokens", u.get("output", 0))
                tok["cache_read"] = u.get("cache_read_input_tokens", 0)
                tok["cache_creation"] = u.get("cache_creation_input_tokens", 0)
                return _finalize(tok), u.get("total_cost_usd"), "cursor:result-event usage"
    return {}, None, "cursor:no result usage"


TOKEN_EXTRACTORS = {
    "claude": tokens_claude,
    "codex": tokens_codex,
    "gemini": tokens_gemini,
    "opencode": tokens_opencode,
    "cursor": tokens_cursor,
}


def detect_agent(result_dir: Path, override: str | None) -> str | None:
    """Substring-match a parser key, same rule parse_trace.py uses."""
    hay = override if override else f"{result_dir.parent.name} {result_dir.name}"
    matches = [k for k in PARSER_KEYS if k in hay]
    return matches[0] if len(matches) == 1 else (matches[0] if override and matches else None)


# --------------------------------------------------------------------------- main

def build_cost(result_dir: Path, agent_override: str | None) -> dict[str, Any]:
    notes: list[str] = []
    wall_sec, wall_hms = read_wall_clock(result_dir)
    gpu, gpu_notes = parse_system_monitor(result_dir)
    notes += gpu_notes

    gpu_energy = sum(g["energy_wh"] for g in gpu.values() if g["energy_wh"] is not None) or None
    utils = [g["util_gpu_mean"] for g in gpu.values() if g["util_gpu_mean"] is not None]
    gpu_util = round(statistics.mean(utils), 1) if utils else None

    agent = detect_agent(result_dir, agent_override)
    tokens: dict | None = None
    cost_usd: float | None = None
    strategy: str | None = None
    solve_out = result_dir / "solve_out.txt"
    if not solve_out.is_file():
        notes.append("solve_out.txt missing -- no token roll-up")
    elif agent is None:
        notes.append(f"no structured token parser for agent '{agent_override or result_dir.parent.name}'")
    else:
        events = list(iter_events(solve_out))
        tok, cost_usd, strategy = TOKEN_EXTRACTORS[agent](events)
        tokens = tok or None
        if tokens is None:
            notes.append(f"no token usage found in trace ({strategy})")

    return {
        "result_dir": str(result_dir),
        "agent": agent,
        "wall_clock_sec": wall_sec,
        "wall_clock": wall_hms,
        "gpu_hours": round(wall_sec / 3600.0, 3) if wall_sec is not None else None,
        "gpu_energy_wh": round(gpu_energy, 2) if gpu_energy is not None else None,
        "gpu_util_mean": gpu_util,
        "gpu_per_index": gpu,
        "agent_tokens": tokens,
        "agent_cost_usd": cost_usd,
        "tokens_strategy": strategy,
        "flops": None,  # intentionally not measured; see module docstring / Goal.md round 3
        "notes": notes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dir", type=Path, help="the inner <task>_<model>_<cid>/ result dir")
    ap.add_argument("--agent", default=None, help="override agent detection (claude/codex/gemini/opencode/cursor)")
    ap.add_argument("--out", default=None, help="output path (default: <result_dir>/cost.json)")
    ap.add_argument("--print", dest="do_print", action="store_true", help="also print the JSON to stdout")
    args = ap.parse_args()

    if not args.result_dir.is_dir():
        raise SystemExit(f"not a directory: {args.result_dir}")
    cost = build_cost(args.result_dir, args.agent)
    out = Path(args.out) if args.out else args.result_dir / "cost.json"
    out.write_text(json.dumps(cost, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}", file=sys.stderr)
    if args.do_print:
        print(json.dumps(cost, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
