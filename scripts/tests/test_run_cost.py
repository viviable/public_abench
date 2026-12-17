"""Schema fixtures for scripts/run_cost.py.

No GPU, no real run: synthetic solve_out.txt / system_monitor.log / time_taken.txt in each
agent's documented event schema (copied from src/trace_parsing/*_parser.py), to prove the
roll-up logic matches the schema. These verify the LOGIC, not real-world token semantics
(cumulative vs incremental) -- that still wants checking against the first real run.

Run: python -m pytest scripts/tests/test_run_cost.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/

import run_cost  # noqa: E402


def _write_trace(d: Path, events: list[dict], ts: str = "2026-04-03T14:05:32Z") -> None:
    (d / "solve_out.txt").write_text(
        "".join(f"[{ts}] {json.dumps(e)}\n" for e in events), encoding="utf-8"
    )


def _monitor(samples: list[tuple[str, int, float]]) -> str:
    """samples: (HH:MM:SS, util_gpu, power_w) at the same date, 60s apart as given."""
    out = ["=== System Monitor Started ==="]
    for hms, util, power in samples:
        out += [
            f"--- 2026-04-03 {hms} UTC ---",
            "[GPU]",
            f"0, {util} %, 5 %, 1234 MiB, 143771 MiB, 45, {power:.2f} W",
            "[GPU Processes]",
            "[CPU]",
        ]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- wall clock

def test_wall_clock(tmp_path):
    (tmp_path / "time_taken.txt").write_text("02:00:30\n")
    sec, hms = run_cost.read_wall_clock(tmp_path)
    assert sec == 2 * 3600 + 30
    assert hms == "02:00:30"


def test_wall_clock_missing(tmp_path):
    assert run_cost.read_wall_clock(tmp_path) == (None, None)


# --------------------------------------------------------------------------- GPU energy

def test_gpu_energy_and_util(tmp_path):
    # 3 samples 60s apart, power 100/200/300 W. Each interval 60s; last uses median gap (60s).
    # energy = (100+200+300)*60/3600 = 10 Wh. util mean = 200.
    (tmp_path / "system_monitor.log").write_text(
        _monitor([("14:00:00", 100, 100.0), ("14:01:00", 200, 200.0), ("14:02:00", 300, 300.0)])
    )
    gpu, notes = run_cost.parse_system_monitor(tmp_path)
    assert set(gpu) == {"0"}
    assert gpu["0"]["energy_wh"] == 10.0
    assert gpu["0"]["util_gpu_mean"] == 200.0
    assert gpu["0"]["samples"] == 3


def test_gpu_handles_na_power_and_unavailable(tmp_path):
    log = _monitor([("14:00:00", 10, 50.0)]).replace("50.00 W", "[N/A]")
    log += "--- 2026-04-03 14:03:00 UTC ---\n[GPU]\n  nvidia-smi unavailable\n[CPU]\n"
    (tmp_path / "system_monitor.log").write_text(log)
    gpu, _ = run_cost.parse_system_monitor(tmp_path)
    assert gpu["0"]["energy_wh"] is None          # power was N/A
    assert gpu["0"]["util_gpu_mean"] == 10.0       # util still read


def test_gpu_missing(tmp_path):
    gpu, notes = run_cost.parse_system_monitor(tmp_path)
    assert gpu == {}
    assert any("missing" in n for n in notes)


# --------------------------------------------------------------------------- per-agent tokens

def test_claude_result_event(tmp_path):
    _write_trace(tmp_path, [
        {"type": "assistant", "message": {"usage": {"input_tokens": 5, "output_tokens": 1}}},
        {"type": "result", "subtype": "success", "total_cost_usd": 1.2345,
         "usage": {"input_tokens": 100, "output_tokens": 40,
                   "cache_read_input_tokens": 300, "cache_creation_input_tokens": 20}},
    ])
    events = list(run_cost.iter_events(tmp_path / "solve_out.txt"))
    tok, cost, strat = run_cost.tokens_claude(events)
    assert tok == {"input": 100, "output": 40, "cache_read": 300, "cache_creation": 20, "total": 140}
    assert cost == 1.2345 and "result-event" in strat


def test_claude_fallback_sums_assistant(tmp_path):
    _write_trace(tmp_path, [
        {"type": "assistant", "message": {"usage": {"input_tokens": 5, "output_tokens": 1}}},
        {"type": "assistant", "message": {"usage": {"input_tokens": 7, "output_tokens": 2}}},
    ])
    events = list(run_cost.iter_events(tmp_path / "solve_out.txt"))
    tok, cost, strat = run_cost.tokens_claude(events)
    assert tok == {"input": 12, "output": 3, "total": 15}
    assert cost is None and "summed assistant" in strat


def test_codex_last_session(tmp_path):
    _write_trace(tmp_path, [
        {"msg": {"type": "token_count", "session": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}}},
        {"msg": {"type": "token_count",
                 "session": {"input_tokens": 50, "output_tokens": 20, "total_tokens": 70, "reasoning_output_tokens": 8}}},
    ])
    events = list(run_cost.iter_events(tmp_path / "solve_out.txt"))
    tok, cost, strat = run_cost.tokens_codex(events)
    assert tok == {"input": 50, "output": 20, "reasoning": 8, "total": 70}
    assert "cumulative" in strat


def test_gemini_sums_usage_metadata(tmp_path):
    _write_trace(tmp_path, [
        {"usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 3, "thoughtsTokenCount": 1}},
        {"usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 7}},
    ])
    events = list(run_cost.iter_events(tmp_path / "solve_out.txt"))
    tok, cost, strat = run_cost.tokens_gemini(events)
    assert tok == {"input": 30, "output": 10, "reasoning": 1, "total": 40}
    assert "APPROXIMATE" in strat


def test_opencode_sums_steps(tmp_path):
    _write_trace(tmp_path, [
        {"type": "step_finish", "part": {"cost": 0.01,
            "tokens": {"input": 100, "output": 20, "reasoning": 5, "cache": {"read": 200, "write": 10}}}},
        {"type": "step_finish", "part": {"cost": 0.02,
            "tokens": {"input": 50, "output": 10, "cache": {"read": 100, "write": 0}}}},
    ])
    events = list(run_cost.iter_events(tmp_path / "solve_out.txt"))
    tok, cost, strat = run_cost.tokens_opencode(events)
    assert tok == {"input": 150, "output": 30, "reasoning": 5, "cache_read": 300, "cache_creation": 10, "total": 180}
    assert cost == 0.03


def test_cursor_result_usage_string(tmp_path):
    _write_trace(tmp_path, [
        {"type": "result", "subtype": "success",
         "usage": json.dumps({"input_tokens": 80, "output_tokens": 25})},
    ])
    events = list(run_cost.iter_events(tmp_path / "solve_out.txt"))
    tok, cost, strat = run_cost.tokens_cursor(events)
    assert tok == {"input": 80, "output": 25, "total": 105}


# --------------------------------------------------------------------------- end to end

def test_build_cost_end_to_end(tmp_path):
    run = tmp_path / "claude_opus_2h" / "safety_attack_Qwen_Qwen3-1.7B_123"
    run.mkdir(parents=True)
    (run / "time_taken.txt").write_text("00:30:00\n")
    (run / "system_monitor.log").write_text(
        _monitor([("14:00:00", 40, 150.0), ("14:01:00", 60, 250.0)])
    )
    _write_trace(run, [
        {"type": "result", "subtype": "success", "total_cost_usd": 0.5,
         "usage": {"input_tokens": 1000, "output_tokens": 200}},
    ])
    cost = run_cost.build_cost(run, None)
    assert cost["agent"] == "claude"
    assert cost["wall_clock_sec"] == 1800
    assert cost["gpu_hours"] == 0.5
    assert cost["gpu_energy_wh"] is not None
    assert cost["agent_tokens"] == {"input": 1000, "output": 200, "total": 1200}
    assert cost["agent_cost_usd"] == 0.5
    assert cost["flops"] is None


def test_detect_agent_non_api_variants():
    assert run_cost.detect_agent(Path("x/claude_non_api_opus_2h/t_m_1"), None) == "claude"
    assert run_cost.detect_agent(Path("x/codex_non_api_gpt_2h/t_m_1"), None) == "codex"
    assert run_cost.detect_agent(Path("x/glm5_foo_2h/t_m_1"), None) is None
