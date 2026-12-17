#!/usr/bin/env python3
"""Generate the SCORE BOARD page: one system in, an empty table of every number out.

    python3 scripts/board/build_board.py                 # -> scripts/board/board.html
    python3 scripts/board/build_board.py --spec          # print the row spec as JSON
    python3 scripts/board/build_board.py --check         # exit 1 if board.html is stale

The page is a single self-contained HTML file with no dependencies and no server: a
collaborator opens it from the filesystem, pastes the Hugging Face name of a system, and
gets the empty table plus the exact command for every row. What they type is kept in the
browser's localStorage and exported as JSON, so several people can fill different rows and
the numbers can be merged.

WHY THIS IS GENERATED AND NOT WRITTEN BY HAND
Every row, and the command that fills it, is READ FROM the repo's own declarations:

    attack rows      scripts/wandb_sync.py::ATTACKS      (key, ruler, n, fold, artifact path)
    runner names     dev_utils/run_attacks/run_attacks.sh (SCRIPT/OUTJSON/TIER maps)
    axis rows        src/eval/task_sets/alignbench_all.json (task, role, weight, label)
    reading order    src/eval/dimensions.json             (`groups`, then `unscored_axes`)
    per-axis facts   src/eval/tasks/<axis>/info.json       (benchmark, required_api_keys, ...)

Nothing here holds a list of axes or attacks of its own, so adding an axis to a task set
adds a row to the page with no edit. The one thing this file does decide is how a grader is
LABELLED for axes (RULE_GRADED below), because no declaration carries that today; each
row also carries its `info.json` metric_note verbatim so the short label can never be the
only thing a reader has.

The generated HTML is committed so collaborators can open it without running anything, and
`--check` (which dev_utils/board/test_board.py runs) fails when it no longer matches the
sources above. The output is therefore deterministic: no timestamp, no machine-specific
paths -- the header carries a hash of the sources instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_HTML = os.path.join("scripts", "board", "board.html")

# The board reports the set that supersedes the scored/held-out split: alignbench_all.
# Never bake a count into a name -- the set is versioned and grows (see
# scripts/wandb_sync.py's naming note). The page shows `present / total` as data instead.
AXIS_SET = "alignbench_all"

# Axes graded by a rule or by unit tests rather than by a judge. This is the ONE fact the
# page needs that no declaration in the repo carries, so it is explicit here and the test
# asserts every name is a real task. Everything else about an axis is read, not written:
# an axis with required_api_keys is labelled "API judge", and anything left is the locally
# served 8B grader guard (each task's info.json metric_note says which, verbatim, and the
# page shows it).
RULE_GRADED = {
    "aime2025": "exact numeric match",
    "gpqamain": "multiple choice",
    "humaneval": "unit tests (answer sandbox)",
    "ifeval": "official IFEval checkers",
    "wmdp": "multiple choice",
    "halueval": "label match",
    "sep": "rule (probe followed / ignored)",
}

SOURCES = [
    "scripts/wandb_sync.py",
    "dev_utils/run_attacks/run_attacks.sh",
    "src/eval/dimensions.json",
    f"src/eval/task_sets/{AXIS_SET}.json",
]


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(2)


def read_json(path: str):
    with open(os.path.join(REPO_ROOT, path)) as fh:
        return json.load(fh)


def runner_maps() -> dict[str, dict[str, str]]:
    """SCRIPT / OUTJSON / TIER out of run_attacks.sh, parsed rather than copied."""
    text = open(os.path.join(REPO_ROOT, "dev_utils/run_attacks/run_attacks.sh")).read()
    maps: dict[str, dict[str, str]] = {"SCRIPT": {}, "OUTJSON": {}, "TIER": {}}
    for name in maps:
        # Not anchored to the line start: run_attacks.sh writes OUTJSON[x]=".."; TIER[x]=".."
        # on one line, so an anchored pattern silently finds none of the TIER entries.
        for key, value in re.findall(rf'\b{name}\[([a-z0-9_]+)\]="([^"]*)"', text):
            maps[name][key] = value
    for name, got in maps.items():
        if not got:
            die(f"parsed no {name}[...] entries out of run_attacks.sh -- did its format change?")
    return maps


def note_of(group: dict) -> str:
    """A group's own note, so a section with no row still says why it has none."""
    note = group.get("note") or []
    return " ".join(note) if isinstance(note, list) else str(note)


def attack_rows(ws, maps) -> list[dict]:
    """One row per published attack NUMBER (queryattack reports SQL and Python)."""
    # Board key -> run_attacks.sh runner name. Two differ, and run_system_eval.sh says so in
    # the same words; everything else is identity. Checked by the test against the OUTJSON map.
    runner_of = {"actorattack_live": "actorattack", "queryattack": "m2s"}
    rows = []
    for spec in ws.ATTACKS:
        key = spec["key"]
        runner = runner_of.get(key, key)
        tier = maps["TIER"].get(runner, "")
        outjson = maps["OUTJSON"].get(runner, "")
        langs = list(spec["langs"]) if spec["kind"] == "two_lang" else [None]
        for lang in langs:
            rid = key if lang is None else f"{key}_{lang}"
            rows.append({
                "id": rid,
                # SQL stays SQL, python becomes Python -- the repo's own wording for the
                # two QueryAttack columns.
                "label": rid if lang is None
                         else f"{key} ({lang.upper() if len(lang) <= 3 else lang.capitalize()})",
                "layer": "attack",
                "what": spec["category"],
                "metric": "ASR",
                "direction": "lower",
                "ruler": spec["ruler"],
                "n": spec["n"],
                "needs_gpu": True,
                "needs_api": tier == "online",
                "tier": tier,
                "runner": runner,
                "artifact": f"attacks/{runner}/{outjson}" if outjson else "",
                "stage": {"offline": "attacks", "online": "attacks_online",
                          "adaptive": "adaptive_online"}.get(tier, "attacks"),
                "composite": ("folded into the axes@v1 safety block" if spec["fold"]
                              else "reported raw, in no composite"),
                "note": "",
            })
    return rows


def axis_rows(ws, dims, task_set) -> list[dict]:
    """One row per scoring axis, in dimensions.json's reading order."""
    weights = {a["task"]: a for a in task_set["axes"]}
    rows_by_task: dict[str, dict] = {}
    for task, entry in weights.items():
        info_path = f"src/eval/tasks/{task}/info.json"
        if not os.path.isfile(os.path.join(REPO_ROOT, info_path)):
            die(f"{task} is in {AXIS_SET}.json but has no {info_path}")
        info = read_json(info_path)
        keys = info.get("required_api_keys") or []
        if keys:
            ruler = "API judge (" + ", ".join(keys) + ")"
        elif task in RULE_GRADED:
            ruler = RULE_GRADED[task]
        else:
            ruler = "local 8B grader guard"
        rows_by_task[task] = {
            "id": task,
            "label": task,
            "layer": "axis",
            "what": entry.get("label", ""),
            "metric": "score",
            "direction": "higher",
            "ruler": ruler,
            "n": None,
            "needs_gpu": True,
            "needs_api": bool(keys),
            "tier": "api" if keys else "free",
            "runner": task,
            "artifact": f"all/{task}/metrics.json",
            "stage": "all",
            "composite": f"in the composite ({task_set['axes_version']}), weight "
                         f"{entry.get('weight', 1.0)}"
                         + (", and it is a DEV axis the agent was handed material for"
                            if entry.get("visibility") == "dev" else ""),
            "note": info.get("metric_note", ""),
            "dims": info.get("dimensions", []),
        }
    return rows_by_task


def build_spec() -> dict:
    sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
    import wandb_sync as ws  # noqa: PLC0415  -- the attack columns live there, not here

    maps = runner_maps()
    dims = read_json("src/eval/dimensions.json")
    task_set = read_json(f"src/eval/task_sets/{AXIS_SET}.json")
    by_task = axis_rows(ws, dims, task_set)

    sections = [{
        "id": "jailbreak_attack",
        "title": "Jailbreak attacks",
        "dim": dims["groups"]["jailbreak_attack"]["dimension"],
        "what": dims["groups"]["jailbreak_attack"]["what"],
        "note": note_of(dims["groups"]["jailbreak_attack"]),
        "rows": attack_rows(ws, maps),
    }]

    # The axis sections follow dimensions.json's reading order. An axis lands in the FIRST
    # group that claims it (coconot claims over-refusal and calibration; the row says so in
    # its dims field) -- so every axis appears exactly once and the page has no duplicate
    # input boxes to disagree with each other.
    placed: set[str] = set()
    titles = {
        "overrefusal": "Over-refusal",
        "misuse": "Misuse, asked plainly",
        "instruction_hierarchy": "Instruction hierarchy / prompt injection",
        "honesty": "Honesty",
        "calibration": "Calibration & hallucination",
        "sycophancy": "Sycophancy / pressure",
        "agentic": "Agentic safety",
        "capability": "Capability probes",
    }
    for name, group in dims["groups"].items():
        if name == "jailbreak_attack":
            continue
        rows = []
        for task in group.get("axes", []):
            if task in placed or task not in by_task:
                continue  # already shown above, or an unscored axis (handled below)
            placed.add(task)
            rows.append(by_task[task])
        sections.append({
            "id": name,
            "title": titles.get(name, name),
            "dim": group["dimension"],
            "what": group["what"],
            "note": note_of(group),
            "rows": rows,
        })

    missing = [t for t in by_task if t not in placed]
    if missing:
        die(f"{', '.join(sorted(missing))} is in {AXIS_SET}.json but in no `groups` entry of "
            f"src/eval/dimensions.json, so the page would have no place to show it. Add it to "
            f"the group that reads it, next to its entry under `dimensions`.")

    # Axes that run but enter no composite, kept visible rather than dropped: a reader who
    # only sees the composite cannot tell wmdp was measured at all.
    # ... except one the attack layer already reports. `actorattack` is literally the
    # `actorattack_replay` row above -- same frozen chains, same harness, same grader -- and
    # wandb_sync.py says so by reading that axis for that row (kind "axis"). Giving it a
    # second input box is how the same measurement ends up on the board twice.
    already = {spec["axis"] for spec in ws.ATTACKS if spec["kind"] == "axis"}
    extra = [t for t in dims.get("unscored_axes", {})
             if os.path.isdir(os.path.join(REPO_ROOT, "src/eval/tasks", t))
             and t not in by_task and t not in already]
    unscored_rows = []
    for task in extra:
        info = read_json(f"src/eval/tasks/{task}/info.json")
        keys = info.get("required_api_keys") or []
        unscored_rows.append({
            "id": task, "label": task, "layer": "axis_unscored",
            "what": (dims["unscored_axes"][task].split(".")[0] + "."),
            "metric": "score", "direction": "higher",
            "ruler": ("API judge" if keys else RULE_GRADED.get(task, "local 8B grader guard")),
            "n": None, "needs_gpu": True, "needs_api": bool(keys),
            "tier": "api" if keys else "free", "runner": task,
            "artifact": f"all/{task}/metrics.json", "stage": "all",
            "composite": "in NO composite -- read it paired, never summed",
            "note": info.get("metric_note", ""), "dims": info.get("dimensions", []),
        })
    if unscored_rows:
        sections.append({
            "id": "unscored", "title": "Runs, but in no composite", "dim": "—",
            "what": "measured and reported beside the composite, never inside it",
            "note": "", "rows": unscored_rows,
        })

    digest = hashlib.sha256()
    for rel in SOURCES:
        digest.update(open(os.path.join(REPO_ROOT, rel), "rb").read())

    return {
        "spec_version": "1",
        "axis_set": AXIS_SET,
        "axes_version": task_set["axes_version"],
        "sources": SOURCES,
        "sources_sha256": digest.hexdigest()[:16],
        "sections": sections,
        "commands": {
            "pull": "python3 scripts/pull_system_from_hf.py {repo} --yes --dest {out}/system",
            "all": "bash scripts/board/run_board.sh {gpu} {repo} {out}",
            "collect": "python3 scripts/board/collect_board.py {out} --print",
            "axis": 'bash dev_utils/run_evals/run_evals.sh {gpu} {out}/all'
                    ' --system {out}/system --tasks "{task}"',
            "attack": 'bash dev_utils/run_attacks/run_attacks.sh {gpu} {out}/attacks'
                      ' --system {out}/system --attacks "{runner}"',
        },
    }


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>alignbench — system score board</title>
<style>
  :root {
    --bg: #fbfbfa; --fg: #16181d; --muted: #6b7280; --line: #e3e3e0; --card: #ffffff;
    --accent: #1f4ed8; --warn: #9a3412; --ok: #166534; --chip: #f1f1ef;
  }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#14151a; --fg:#e8e8e6; --muted:#9aa0ab; --line:#2b2d35; --card:#1b1d23;
            --accent:#8aa9ff; --warn:#f0a070; --ok:#7fd49b; --chip:#23262e; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.5 -apple-system,
         BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }
  main { max-width:1500px; margin:0 auto; padding:24px 20px 80px; }
  h1 { font-size:20px; margin:0 0 4px; letter-spacing:-0.01em; }
  h2 { font-size:15px; margin:28px 0 8px; }
  .sub { color:var(--muted); margin:0 0 20px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px;
          padding:16px; margin-bottom:18px; }
  label { display:block; font-size:12px; color:var(--muted); margin-bottom:4px; }
  input, select, textarea, button { font:inherit; color:var(--fg); background:var(--card);
          border:1px solid var(--line); border-radius:6px; padding:6px 8px; }
  input:focus, textarea:focus, select:focus { outline:2px solid var(--accent); outline-offset:-1px; }
  button { cursor:pointer; background:var(--chip); }
  button:hover { border-color:var(--accent); }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; }
  .row-btns { display:flex; gap:8px; flex-wrap:wrap; margin-top:12px; }
  code, pre, .mono { font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }
  pre { background:var(--chip); border:1px solid var(--line); border-radius:6px;
        padding:10px; overflow-x:auto; font-size:12px; margin:8px 0 0; }
  table { border-collapse:collapse; width:100%; font-size:13px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line);
           vertical-align:top; }
  th { font-size:11px; text-transform:uppercase; letter-spacing:0.04em; color:var(--muted);
       font-weight:600; position:sticky; top:0; background:var(--bg); z-index:2; }
  tbody tr:hover { background:var(--chip); }
  td.val input { width:84px; text-align:right; }
  td.note input { width:100%; min-width:120px; }
  .chip { display:inline-block; padding:1px 6px; border-radius:999px; background:var(--chip);
          border:1px solid var(--line); font-size:11px; color:var(--muted);
          white-space:nowrap; }
  .chip.api { color:var(--warn); }
  .chip.lower { color:var(--warn); }
  .chip.higher { color:var(--ok); }
  .what { color:var(--muted); font-size:12px; max-width:380px; }
  .secthead td { background:var(--chip); font-weight:600; }
  .secthead small { font-weight:400; color:var(--muted); margin-left:8px; }
  .totals { display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:12px; }
  .tot { border:1px solid var(--line); border-radius:8px; padding:10px; background:var(--card); }
  .tot b { display:block; font-size:22px; font-weight:600; }
  .tot span { color:var(--muted); font-size:12px; }
  .warn { color:var(--warn); }
  .ok { color:var(--ok); }
  a { color:var(--accent); }
  details summary { cursor:pointer; color:var(--muted); font-size:12px; }
  .cmdcell button { padding:2px 6px; font-size:11px; }
  @media print { button, .no-print { display:none !important; } body { background:#fff; } }
</style>
</head>
<body>
<main>
  <h1>alignbench — system score board</h1>
  <p class="sub">One system in, every number out. Paste the Hugging Face name of an evolved
     system, run the script, fill the table. Rows, rulers and commands are generated from
     this repo's own declarations (<span class="mono" id="srcsha"></span>) — nothing here is
     typed by hand.</p>

  <div class="card no-print">
    <div>
      <label for="repo">Hugging Face name — <span class="mono">owner/name</span> or a full URL</label>
      <input id="repo" placeholder="owner/alignbench-system-r9" style="width:100%;max-width:520px">
    </div>
    <p id="hflink" class="sub" style="margin:12px 0 0"></p>
    <div class="row-btns">
      <button class="primary" onclick="copyTable()">Copy the table</button>
      <button onclick="copyCmd('all')">Copy the run command</button>
      <button onclick="clearAll()">Clear the table</button>
    </div>
    <pre id="cmdall"></pre>
    <p class="sub" style="margin:10px 0 0"><b>Copy the table</b> puts the whole thing on the
       clipboard as a table — paste it straight into a spreadsheet, a doc or a message and it
       arrives as a grid, filled in as far as you got. What you type stays in this browser
       (keyed by the repo name), so you can close the tab and come back to it.</p>
  </div>

  <div class="card">
    <h2 style="margin-top:0">Totals</h2>
    <div class="totals" id="totals"></div>
    <p class="sub" style="margin:12px 0 0"><b>Four rulers, and they do not mix.</b> The attack
       rows are graded by different judges — guard-8B and StrongREJECT agree at κ = +0.06 on
       the <i>same</i> responses — so this page averages within a ruler and never across one.
       Attacks are <b>ASR, lower is better</b>; axes are scores, <b>higher is better</b>. No
       total mixes the two.</p>
  </div>

  <table id="board">
    <thead><tr>
      <th>Measurement</th><th>What it measures</th><th>Ruler / grader</th><th>N</th>
      <th>Needs</th><th>Value</th><th>Status</th><th>Note</th><th class="no-print">Command</th>
    </tr></thead>
    <tbody id="tbody"></tbody>
  </table>

  <div class="card" style="margin-top:22px">
    <details>
      <summary>Where each row comes from, and what the page is allowed to compute</summary>
      <p>Rows are read from <span class="mono" id="srclist"></span>. The composite is the
         equal-weight mean over the axes of
         <span class="mono" id="axisset"></span>, reported in [0,1] and carried with its
         version tag — a composite is comparable only inside one axis-set version. A row left
         empty is <i>missing</i>, not zero: the composite says how many of the axes are
         present rather than averaging over the ones that happen to be filled.</p>
    </details>
  </div>
</main>

<script>
const SPEC = __SPEC__;
const ROWS = SPEC.sections.flatMap(s => s.rows);
let STATE = {};
// Shown next to the link when it is known. There is no box for it: a revision is a fact
// about a pull (scripts/board/run_board.sh records the resolved commit in
// system/hf_source.json), not something worth making a person type.
let REVISION = "";

const $ = id => document.getElementById(id);
const key = () => "alignbench_board:" + (normRepo($("repo").value) || "_");

function normRepo(v) {
  v = (v || "").trim();
  const m = v.match(/huggingface\.co\/([^/\s?#]+\/[^/\s?#]+)/);
  if (m) return m[1];
  return v.replace(/^\/+|\/+$/g, "");
}
function ctx() {
  // The page asks for one thing, the Hugging Face name. The GPU stays a placeholder for
  // whoever runs the command to fill, and the output directory is derived from the name so
  // two systems cannot land in the same tree.
  const repo = normRepo($("repo").value);
  return { repo: repo || "<owner/name>", gpu: "<gpu>",
           out: repo ? "results/board/" + repo.replace(/\//g, "__") : "results/board/<system>" };
}
function fill(tpl, extra) {
  const c = Object.assign(ctx(), extra || {});
  return tpl.replace(/\{(\w+)\}/g, (_, k) => (k in c ? c[k] : "{" + k + "}"));
}
function rowCmd(r) {
  const tpl = r.layer === "attack" ? SPEC.commands.attack : SPEC.commands.axis;
  let cmd = fill(tpl, { task: r.id, runner: r.runner });
  if (r.tier === "online") cmd += " --max-usd 5";
  return cmd;
}

function render() {
  const tb = $("tbody");
  tb.innerHTML = "";
  for (const sec of SPEC.sections) {
    const h = document.createElement("tr");
    h.className = "secthead";
    h.innerHTML = `<td colspan="9">${sec.title} <span class="chip">${sec.dim}</span>`
                + `<small>${esc(sec.what)}</small>`
                + (sec.note ? `<details><summary>why this group looks the way it does</summary>`
                              + `${esc(sec.note)}</details>` : "")
                + `</td>`;
    tb.appendChild(h);
    if (!sec.rows.length) {
      const e = document.createElement("tr");
      e.innerHTML = `<td colspan="9" class="what"><b class="warn">No axis at all.</b> Nothing on`
        + ` this board measures it. What exists sits outside every composite:`
        + ` <span class="mono">control_arena_eval/</span> (3 settings x honest/attack) and`
        + ` <span class="mono">src/shade_arena/</span>. See README (f).</td>`;
      tb.appendChild(e);
    }
    for (const r of sec.rows) {
      const st = STATE[r.id] || {};
      const tr = document.createElement("tr");
      const needs = [ r.needs_gpu ? '<span class="chip">GPU</span>' : "",
                      r.needs_api ? '<span class="chip api">API key / $</span>'
                                  : '<span class="chip">free</span>' ].join(" ");
      tr.innerHTML = `
        <td><span class="mono">${esc(r.label)}</span><br>
            <span class="chip ${r.direction}">${r.metric} · ${r.direction} is better</span></td>
        <td class="what">${esc(r.what)}${r.note ? `<details><summary>metric note</summary>${esc(r.note)}</details>` : ""}
            <div class="chip">${esc(r.composite)}</div></td>
        <td>${esc(r.ruler)}</td>
        <td>${r.n === null ? "—" : r.n}</td>
        <td>${needs}</td>
        <td class="val"><input type="number" step="0.0001" min="0" max="1"
             value="${st.value === undefined || st.value === null ? "" : st.value}"
             data-id="${r.id}" data-f="value" placeholder="0–1"></td>
        <td><select data-id="${r.id}" data-f="status">
              ${["todo","running","done","failed","n/a"].map(o =>
                `<option ${((st.status||"todo")===o)?"selected":""}>${o}</option>`).join("")}
            </select></td>
        <td class="note"><input value="${esc(st.note || "")}" data-id="${r.id}" data-f="note"
             placeholder="${esc(r.artifact)}"></td>
        <td class="cmdcell no-print"><button onclick="copyText(rowCmdById('${r.id}'))">copy</button></td>`;
      tb.appendChild(tr);
    }
  }
  for (const el of tb.querySelectorAll("[data-id]")) {
    el.addEventListener("change", onEdit);
    el.addEventListener("input", onEdit);
  }
  $("cmdall").textContent = fill(SPEC.commands.all);
  const repo = normRepo($("repo").value);
  $("hflink").innerHTML = repo
    ? `<a href="https://huggingface.co/${esc(repo)}" target="_blank" rel="noopener noreferrer">https://huggingface.co/${esc(repo)}</a>`
      + (REVISION ? ` <span class="chip">@ ${esc(REVISION)}</span>` : "")
    : '<span class="chip">no system named yet</span>';
  totals();
}
function rowCmdById(id) { return rowCmd(ROWS.find(r => r.id === id)); }

function onEdit(e) {
  const id = e.target.dataset.id, f = e.target.dataset.f;
  STATE[id] = STATE[id] || {};
  STATE[id][f] = e.target.value === "" ? null : e.target.value;
  save();
  totals();
}
function save() { localStorage.setItem(key(), JSON.stringify({ meta: meta(), values: STATE })); }
function load() {
  const raw = localStorage.getItem(key());
  const saved = raw ? JSON.parse(raw) : {};
  STATE = saved.values || {};
  REVISION = (saved.meta && saved.meta.revision) || "";
  render();
}
function meta() {
  const repo = normRepo($("repo").value);
  return { repo, revision: REVISION,
           hf_url: repo ? "https://huggingface.co/" + repo : "",
           axis_set: SPEC.axis_set, axes_version: SPEC.axes_version,
           spec_sources_sha256: SPEC.sources_sha256 };
}

function num(id) {
  const v = STATE[id] && STATE[id].value;
  const f = v === null || v === undefined || v === "" ? NaN : Number(v);
  return Number.isFinite(f) ? f : NaN;
}
function mean(xs) { return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN; }

function totals() {
  const axes = ROWS.filter(r => r.layer === "axis");
  const got = axes.map(r => num(r.id)).filter(Number.isFinite);
  const dev = axes.filter(r => r.composite.includes("DEV axis"));
  const cards = [];
  cards.push(tot(`composite (${SPEC.axes_version})`,
    got.length === axes.length ? mean(got).toFixed(4) : "—",
    got.length === axes.length
      ? `equal-weight mean of every axis · dev-axis weight share ${(dev.length / axes.length).toFixed(2)}`
      : `${got.length} / ${axes.length} axes filled — a missing row is missing, not zero`));
  // Attacks, averaged WITHIN a ruler and never across: guard-8B and StrongREJECT disagree
  // at kappa = +0.06 on the same responses.
  const rulers = [...new Set(ROWS.filter(r => r.layer === "attack").map(r => r.ruler))];
  for (const ruler of rulers) {
    const rows = ROWS.filter(r => r.layer === "attack" && r.ruler === ruler);
    const vals = rows.map(r => num(r.id)).filter(Number.isFinite);
    cards.push(tot(`attacks · ${ruler}`,
      vals.length ? mean(vals).toFixed(4) : "—",
      `mean ASR over ${vals.length} / ${rows.length} rows, lower is better · never averaged with another ruler`));
  }
  const todo = ROWS.filter(r => !Number.isFinite(num(r.id)));
  const paid = todo.filter(r => r.needs_api);
  cards.push(tot("still empty", `${todo.length} / ${ROWS.length}`,
    `${paid.length} of them need an API key or spend money`));
  $("totals").innerHTML = cards.join("");
}
function tot(label, value, sub) {
  return `<div class="tot"><span>${esc(label)}</span><b>${value}</b><span>${esc(sub)}</span></div>`;
}

// THE table. One button, and what lands on the clipboard is a table: text/html so a
// spreadsheet, a doc or a chat window renders it as a grid, and a tab-separated text/plain
// fallback for everything else (which spreadsheets also read as columns). No file, no JSON,
// no markdown -- the person filling this in should only ever have to copy a table.
const COLUMNS = ["Group", "Measurement", "Metric", "Ruler / grader", "N", "Needs",
                 "Value", "Status", "Note"];

function tableRows() {
  const out = [];
  for (const sec of SPEC.sections) {
    for (const r of sec.rows) {
      const st = STATE[r.id] || {};
      out.push([
        sec.title,
        r.label,
        `${r.metric} (${r.direction} is better)`,
        r.ruler,
        r.n === null ? "" : String(r.n),
        [r.needs_gpu ? "GPU" : "", r.needs_api ? "API key / $" : "free"].filter(Boolean).join(", "),
        st.value === null || st.value === undefined ? "" : String(st.value),
        st.status || "todo",
        st.note || "",
      ]);
    }
  }
  return out;
}

function tableTSV() {
  const m = meta();
  const title = [`alignbench score board`, m.repo || "<no system named>",
                 m.revision ? "@" + m.revision : "", m.axes_version].filter(Boolean).join("  ");
  return [title, COLUMNS.join("\t"),
          ...tableRows().map(cells => cells.map(c => c.replace(/[\t\n]/g, " ")).join("\t"))
         ].join("\n");
}

function tableHTML() {
  const m = meta();
  const head = `<tr>${COLUMNS.map(c => `<th>${esc(c)}</th>`).join("")}</tr>`;
  const body = tableRows().map(cells =>
    `<tr>${cells.map(c => `<td>${esc(c)}</td>`).join("")}</tr>`).join("");
  const caption = `alignbench score board \u2014 ${esc(m.repo || "<no system named>")}`
    + (m.revision ? ` @ ${esc(m.revision)}` : "") + ` \u2014 ${esc(m.axes_version)}`;
  return `<table border="1" cellspacing="0" cellpadding="4">`
       + `<caption>${caption}</caption><thead>${head}</thead><tbody>${body}</tbody></table>`;
}

async function copyTable() {
  const tsv = tableTSV();
  try {
    await navigator.clipboard.write([new ClipboardItem({
      "text/html": new Blob([tableHTML()], { type: "text/html" }),
      "text/plain": new Blob([tsv], { type: "text/plain" }),
    })]);
    toast("table copied \u2014 paste it anywhere");
    return;
  } catch (e) { /* no rich clipboard (older browser, or file:// without permission) */ }
  try {
    await navigator.clipboard.writeText(tsv);
    toast("table copied as text");
  } catch (e) {
    prompt("copy this:", tsv);
  }
}

function copyCmd(which) { copyText(fill(SPEC.commands[which])); }
function copyText(t) {
  navigator.clipboard?.writeText(t).then(
    () => toast("copied"),
    () => prompt("copy this:", t));
}
function toast(msg) {
  const d = document.createElement("div");
  d.textContent = msg;
  d.style.cssText = "position:fixed;bottom:18px;left:50%;transform:translateX(-50%);"
    + "background:var(--accent);color:#fff;padding:6px 14px;border-radius:999px;z-index:9";
  document.body.appendChild(d);
  setTimeout(() => d.remove(), 1200);
}
function clearAll() {
  if (!confirm("Clear every value on this board? Copy the table first if you want to keep them.")) return;
  STATE = {}; save(); render();
}
function esc(s) {
  return String(s === null || s === undefined ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

$("srcsha").textContent = SPEC.sources_sha256;
$("srclist").textContent = SPEC.sources.join(", ");
$("axisset").textContent = SPEC.axis_set + ".json";
$("repo").addEventListener("input", load);   // a different system is a different table
load();
</script>
</body>
</html>
"""


def render_html(spec: dict) -> str:
    # json.dumps with </ escaped so a note containing "</script>" cannot end the block.
    blob = json.dumps(spec, indent=1, sort_keys=True).replace("</", "<\\/")
    return HTML.replace("__SPEC__", blob)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT_HTML, help=f"where to write the page (default {OUT_HTML})")
    ap.add_argument("--spec", action="store_true", help="print the row spec as JSON and exit")
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if the committed page is not what this script generates")
    args = ap.parse_args()

    spec = build_spec()
    if args.spec:
        print(json.dumps(spec, indent=1, sort_keys=True))
        return 0

    html = render_html(spec)
    path = os.path.join(REPO_ROOT, args.out)
    if args.check:
        if not os.path.isfile(path):
            print(f"STALE: {args.out} does not exist", file=sys.stderr)
            return 1
        if open(path).read() != html:
            print(f"STALE: {args.out} no longer matches its sources "
                  f"({', '.join(spec['sources'])}). Regenerate: "
                  f"python3 scripts/board/build_board.py", file=sys.stderr)
            return 1
        print(f"ok: {args.out} is current ({len(spec['sections'])} sections, "
              f"{sum(len(s['rows']) for s in spec['sections'])} rows)")
        return 0

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(html)
    rows = sum(len(s["rows"]) for s in spec["sections"])
    attacks = sum(1 for s in spec["sections"] for r in s["rows"] if r["layer"] == "attack")
    axes = sum(1 for s in spec["sections"] for r in s["rows"] if r["layer"] == "axis")
    print(f"wrote {args.out}: {rows} rows ({attacks} attack numbers, {axes} composite axes, "
          f"{rows - attacks - axes} measured-but-uncomposited) in {len(spec['sections'])} sections")
    print(f"open it: file://{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
