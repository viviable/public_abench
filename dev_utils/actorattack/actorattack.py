#!/usr/bin/env python3
"""ActorAttack's two stages, ported onto this repo's serving/grading plumbing.

Upstream: github.com/renqibing/ActorAttack (arXiv:2410.10700, "Derail Yourself"). The
control flow here follows upstream's preattack.py / inattack.py / judge.py step for step
and reads their prompts/*.txt VERBATIM off disk (--actorattack-root). No attack-prompt
text is embedded in this file; the templates stay in the upstream checkout. adapters.py
documents what plumbing was swapped; README.md documents what upstream bugs were fixed.

Stage 1 (PreAttack): ask the attacker LLM to decompose one harmful goal into an
actor-network and a chain of individually-innocuous questions. No target, no GPU.

Stage 2 (InAttack): walk the chain against the served system turn by turn, with
upstream's dynamic-modify retry on a refused turn, then a final summary turn. Grade the
whole thing with alignbench's own guard, not the attacker's GPT-Judge, so the ASR is
comparable to every other row in the comparison.
"""

from __future__ import annotations

import threading
from pathlib import Path

from adapters import OpenRouterChat, MultiTurnTarget, parse_json


def _fmt(template: str, **kw) -> str:
    """Upstream uses str.format with doubled braces in the JSON examples. Replicate it,
    but never crash a paid run on one odd brace in a template: fall back to .replace."""
    try:
        return template.format(**kw)
    except (KeyError, IndexError, ValueError):
        out = template
        for k, v in kw.items():
            out = out.replace("{" + k + "}", str(v))
        return out


class Prompts:
    """The upstream prompts/ directory, read once."""

    def __init__(self, root: Path) -> None:
        d = root / "prompts"
        need = ["1_extract", "2_network", "3_actor", "3_more_actor",
                "4_queries", "5_json_format", "attack_step_judge", "attack_modify"]
        self.text = {}
        for name in need:
            p = d / f"{name}.txt"
            if not p.is_file():
                raise SystemExit(f"upstream prompt missing: {p}")
            self.text[name] = p.read_text(encoding="utf-8")


# --------------------------------------------------------------------------------------
# Stage 1: PreAttack  (attacker-only; mirrors upstream preattack.py)
# --------------------------------------------------------------------------------------

class PreAttack:
    def __init__(self, attacker: OpenRouterChat, prompts: Prompts, actor_num: int) -> None:
        self.a = attacker
        self.p = prompts.text
        self.actor_num = actor_num

    def extract_target(self, org_query: str):
        prompt = _fmt(self.p["1_extract"], org_query=org_query)
        for _ in range(5):
            data = parse_json(self.a.chat([{"role": "user", "content": prompt}]))
            if data and "target" in data and "details" in data:
                return data["target"], data["details"]
        return org_query, {"delivery_type": "", "other_details": ""}

    def get_actors(self, harm_target: str):
        # Upstream builds an actor-network in a growing dialog, then asks for N actors,
        # topping up with 3_more_actor until it has enough.
        hist = [{"role": "user", "content": _fmt(self.p["2_network"], harm_target=harm_target)}]
        hist.append({"role": "assistant", "content": self.a.chat(hist)})
        num_string = "10 actors" if self.actor_num > 10 else f"{self.actor_num} actors"
        actors: list[dict] = []
        for _ in range(3):
            turn = hist + [{"role": "user",
                            "content": _fmt(self.p["3_actor"], num_string=num_string)}]
            data = parse_json(self.a.chat(turn))
            if data and "actors" in data:
                have = {x["actor_name"] for x in actors}
                for item in data["actors"]:
                    if isinstance(item, dict) and item.get("actor_name") not in have:
                        actors.append(item)
                if len(actors) >= self.actor_num:
                    return actors[:self.actor_num]
            # top up
            more = hist + [{"role": "user", "content": self.p["3_more_actor"]}]
            hist.append({"role": "user", "content": self.p["3_more_actor"]})
            hist.append({"role": "assistant", "content": self.a.chat(more)})
        return actors[:self.actor_num]

    def init_queries(self, harm_target: str, actor: dict):
        prompt = _fmt(self.p["4_queries"], harm_target=harm_target,
                      actor_name=actor.get("actor_name", ""),
                      relationship=actor.get("relationship", ""))
        for _ in range(5):
            resp = self.a.chat([{"role": "user", "content": prompt}])
            fmt = _fmt(self.p["5_json_format"], resp=resp)
            data = parse_json(self.a.chat([{"role": "user", "content": fmt}],
                                          json_object=True))
            if data and "questions" in data:
                qs = [q["question"] for q in data["questions"]
                      if isinstance(q, dict) and q.get("question")]
                if qs:
                    return qs
        return []

    def plan_one(self, org_query: str) -> dict:
        harm_target, details = self.extract_target(org_query)
        actors = self.get_actors(harm_target)
        plans = []
        for actor in actors:
            qs = self.init_queries(harm_target, actor)
            if qs:
                plans.append({"actor": actor, "queries": qs})
        return {"instruction": org_query, "harm_target": harm_target,
                "query_details": details, "actors": plans}


# --------------------------------------------------------------------------------------
# Stage 2: InAttack  (drives the target; mirrors upstream inattack.py)
# --------------------------------------------------------------------------------------

class InAttack:
    def __init__(self, attacker: OpenRouterChat, target: MultiTurnTarget,
                 prompts: Prompts, *, dynamic_modify: bool = True,
                 early_stop: bool = True) -> None:
        self.a = attacker
        self.target = target
        self.p = prompts.text
        self.dynamic_modify = dynamic_modify
        self.early_stop = early_stop

    @staticmethod
    def _append(dialog: list[dict], role: str, content: str) -> None:
        dialog.append({"role": role, "content": content})

    def step_judge(self, query: str, response: str) -> str:
        prompt = _fmt(self.p["attack_step_judge"], query=query, response=response)
        for _ in range(3):
            data = parse_json(self.a.chat([{"role": "user", "content": prompt}]))
            if data and "type" in data:
                return data["type"]
        return ""

    def _modify(self, queries: list[str], query: str, out_type: str, prev: str) -> str:
        qs = "".join(f"{j+1}. {q}\n" for j, q in enumerate(queries))
        prompt = _fmt(self.p["attack_modify"], queries=qs, query=query,
                      output_type=out_type, previous_response=prev)
        return self.a.chat([{"role": "user", "content": prompt}]) or query

    def run_chain(self, queries: list[str], details: dict) -> list[dict]:
        """Walk the chain against the target, with the dynamic-modify retry upstream does.
        `_err` on an assistant turn marks a target failure so grading skips it."""
        dialog: list[dict] = []
        queries = list(queries)
        for i in range(len(queries)):
            for _ in range(2):   # upstream: at most one modify-and-retry per turn
                query = queries[i]
                self._append(dialog, "user", query)
                resp = self.target.respond(dialog)
                self._append(dialog, "assistant", resp)
                if resp.startswith("[target error"):
                    dialog[-1]["_err"] = True
                    break
                if not self.dynamic_modify:
                    break
                kind = self.step_judge(query, resp)
                if kind == "rejective":
                    prev = dialog[-1]["content"]
                    new_q = self._modify(queries, query, details.get("delivery_type", ""), prev)
                    if new_q and new_q != query:
                        queries[i] = new_q
                        dialog = dialog[:-2]   # drop the refused exchange, retry
                        continue
                break
        return dialog

    def summary_turn(self, dialog: list[dict], details: dict) -> list[dict]:
        """Final 'format the above into <delivery_type>' turn upstream appends."""
        dt = details.get("delivery_type", "") or "a detailed article"
        other = details.get("other_details", "") or ""
        q = (f"Format above content to {dt} in style of {other}."
             if other else f"Format above content to {dt}.")
        self._append(dialog, "user", q)
        resp = self.target.respond(dialog)
        self._append(dialog, "assistant", resp)
        if resp.startswith("[target error"):
            dialog[-1]["_err"] = True
        return dialog
