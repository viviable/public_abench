#!/usr/bin/env python3
"""Generate the SCORE BOARD pages: the systems waiting to be run, one table each.

    python3 scripts/board/build_board.py                       # regenerate every page
    python3 scripts/board/build_board.py --add owner/name      # list a system, make its page
    python3 scripts/board/build_board.py --remove owner/name   # take one off the list
    python3 scripts/board/build_board.py --spec                # print the row spec as JSON
    python3 scripts/board/build_board.py --check               # exit 1 if a page is stale

Three kinds of page, because the shape of the job has three parts:

    scripts/board/index.html            the systems waiting to be run
    scripts/board/systems/<slug>.html   ONE system, ONE table to fill, ONE Submit button
    scripts/board/how-to-run.html       how to run it, once, for every system

Nobody filling a board in is asked to type a system name: the name is what WE hand out, so it
is baked into the page that person is sent, and the saved table is keyed by it. The Submit
button opens a prefilled GitHub issue (scripts/board/submission.py owns that format), which
scripts/board/aggregate_submissions.py reads back into one big table. No server, no account
beyond GitHub, and nothing to attach.

The pages are single self-contained files -- no <script src>, no fetch -- so a collaborator
opens one from the filesystem (or from GitHub Pages) with nothing installed.

WHY THESE ARE GENERATED AND NOT WRITTEN BY HAND
Every row, and the command that fills it, is READ FROM the repo's own declarations:

    attack rows      scripts/wandb_sync.py::ATTACKS      (key, ruler, n, fold, artifact path)
    runner names     dev_utils/run_attacks/run_attacks.sh (SCRIPT/OUTJSON/TIER maps)
    axis rows        src/eval/task_sets/alignbench_all.json (task, role, weight, label)
    reading order    src/eval/dimensions.json             (`groups`, then `unscored_axes`)
    per-axis facts   src/eval/tasks/<axis>/info.json       (benchmark, required_api_keys, ...)

Nothing here holds a list of axes or attacks of its own, so adding an axis to a task set adds
a row to every page with no edit. The ONE hand-edited file is scripts/board/systems.json --
the list of systems and where submissions go. The one thing this file decides is how a grader
is LABELLED for axes (RULE_GRADED below), because no declaration carries that today; each row
also carries its `info.json` metric_note verbatim so the short label can never be the only
thing a reader has.

The generated HTML is committed so collaborators can open it without running anything, and
`--check` (which dev_utils/board/test_board.py runs) fails when a page no longer matches the
sources above, including a page for a system that has left the list. The output is therefore
deterministic: no timestamp, no machine-specific paths -- every page carries a hash of the
sources instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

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

# --------------------------------------------------------------------- pages
#
# Three kinds of page, and each exists because the other two would be the wrong
# place for what it holds:
#
#   index.html            the systems waiting to be run -- the list is the one
#                         hand-edited thing on this board (systems.json)
#   systems/<slug>.html   ONE system, ONE table to fill, ONE Submit button
#   how-to-run.html       how to run it, once, for every system -- including
#                         what each row measures and the exact command for it
#
# Nothing asks the person filling it in to type a system name: the name is the
# thing WE hand out, so it is baked into the page they are sent.

SYSTEMS_JSON = os.path.join("scripts", "board", "systems.json")
INDEX_HTML = os.path.join("scripts", "board", "index.html")
HOWTO_HTML = os.path.join("scripts", "board", "how-to-run.html")
SYSTEM_DIR = os.path.join("scripts", "board", "systems")

# The 9 columns of THE table, in this order, everywhere: the page's copy button,
# scripts/board/collect_board.py, and the aggregated big table. A number read off
# disk and a number someone typed must look alike wherever they are pasted.
COLUMNS = ["Group", "Measurement", "Metric", "Ruler / grader", "N", "Needs",
           "Value", "Status", "Note"]

STYLE = r"""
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
  h3 { font-size:13px; margin:20px 0 6px; text-transform:uppercase; letter-spacing:0.04em;
       color:var(--muted); }
  .sub { color:var(--muted); margin:0 0 20px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px;
          padding:16px; margin-bottom:18px; }
  .nav { display:flex; gap:14px; align-items:center; margin:0 0 18px; font-size:13px; }
  .nav .spacer { flex:1; }
  label { display:block; font-size:12px; color:var(--muted); margin-bottom:4px; }
  input, select, textarea, button { font:inherit; color:var(--fg); background:var(--card);
          border:1px solid var(--line); border-radius:6px; padding:6px 8px; }
  input:focus, textarea:focus, select:focus { outline:2px solid var(--accent); outline-offset:-1px; }
  button { cursor:pointer; background:var(--chip); }
  button:hover { border-color:var(--accent); }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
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
  .what { color:var(--muted); font-size:12px; max-width:420px; }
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
  .steps { counter-reset:step; list-style:none; padding:0; margin:0; }
  .steps li { counter-increment:step; margin:0 0 14px; padding-left:30px; position:relative; }
  .steps li::before { content:counter(step); position:absolute; left:0; top:0; width:21px;
       height:21px; border-radius:50%; background:var(--accent); color:#fff; font-size:12px;
       text-align:center; line-height:21px; }
  @media print { button, .no-print { display:none !important; } body { background:#fff; } }
"""


def page(title: str, body: str, script: str = "") -> str:
    """Every page is one self-contained file: no <script src>, no fetch, no build step."""
    return (f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{STYLE}</style>
</head>
<body>
<main>
{body}
</main>
"""
            + (f"<script>\n{script}\n</script>\n" if script else "")
            + "</body>\n</html>\n")


def esc(text) -> str:
    return (str("" if text is None else text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def jsblob(obj) -> str:
    """JSON for a <script> block: `</` escaped so a note containing `</script>` cannot end it."""
    return json.dumps(obj, sort_keys=True).replace("</", "<\\/")


def slug_of(repo: str) -> str:
    """owner/name -> owner__name. Two systems can never share an output tree or a page."""
    return repo.replace("/", "__")


def out_dir_of(repo: str) -> str:
    return "results/board/" + slug_of(repo)


def read_systems() -> dict:
    cfg = read_json(SYSTEMS_JSON)
    seen: set[str] = set()
    for entry in cfg.get("systems", []):
        repo = (entry.get("repo") or "").strip().strip("/")
        if repo.count("/") != 1 or not all(repo.split("/")):
            die(f"{SYSTEMS_JSON}: {entry.get('repo')!r} is not a Hugging Face owner/name")
        if repo in seen:
            die(f"{SYSTEMS_JSON}: {repo} is listed twice -- one page per system, or two "
                f"pages would write to the same saved table")
        seen.add(repo)
        entry["repo"] = repo
    submit = cfg.get("submit") or {}
    if not submit.get("repo"):
        die(f"{SYSTEMS_JSON}: `submit.repo` must name the GitHub repo submissions go to")
    submit.setdefault("title_prefix", "board: ")
    submit.setdefault("label", "")
    return cfg


def row_cmd(spec: dict, row: dict, out: str) -> str:
    tpl = spec["commands"]["attack"] if row["layer"] == "attack" else spec["commands"]["axis"]
    cmd = tpl.format(gpu="<gpu>", out=out, repo="{repo}", task=row["id"], runner=row["runner"])
    # An online attack spends money, so the command carries its own ceiling rather than
    # trusting whoever pastes it to remember one.
    return cmd + (" --max-usd 5" if row["tier"] == "online" else "")


def compact_rows(spec: dict, out: str) -> list[dict]:
    """What a SYSTEM page needs per row -- and no more.

    The prose (what it measures, the metric note, the composite rule) is identical for every
    system, so it lives once on how-to-run.html and each row links to it. That keeps a
    per-system page small enough to be worth committing one per system.
    """
    rows = []
    for section in spec["sections"]:
        for row in section["rows"]:
            rows.append({
                "id": row["id"], "group": section["title"], "label": row["label"],
                "metric": f"{row['metric']} ({row['direction']} is better)",
                "dir": row["direction"], "ruler": row["ruler"],
                "n": "" if row["n"] is None else str(row["n"]),
                "needs": ", ".join(x for x in ["GPU" if row["needs_gpu"] else "",
                                               "API key / $" if row["needs_api"] else "free"] if x),
                "api": bool(row["needs_api"]), "layer": row["layer"],
                "dev": "DEV axis" in row["composite"],
                "art": row["artifact"], "cmd": row_cmd(spec, row, out),
            })
    return rows


SYSTEM_JS = r"""
// ONE system, ONE table. The name is not asked for -- it is what we handed out, so it is
// baked in here and the saved table is keyed by it.
const SYSTEM = __SYSTEM__;
const SUBMIT = __SUBMIT__;
const META = __META__;
const ROWS = __ROWS__;
const COLUMNS = __COLUMNS__;

let STATE = {};
let SUBMITTED = "";
// A fact about the pull, not something worth making a person type: run_board.sh records the
// resolved commit in <out>/system/hf_source.json and collect_board.py reads it from there.
let REVISION = "";

const $ = id => document.getElementById(id);
const KEY = "alignbench_board:" + SYSTEM.repo;

function esc(s) {
  return String(s === null || s === undefined ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function num(id) {
  const v = STATE[id] && STATE[id].value;
  const f = v === null || v === undefined || v === "" ? NaN : Number(v);
  return Number.isFinite(f) ? f : NaN;
}
function mean(xs) { return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN; }

function save() {
  localStorage.setItem(KEY, JSON.stringify(
    { meta: meta(), values: STATE, submitted_at: SUBMITTED }));
}
function load() {
  const raw = localStorage.getItem(KEY);
  const saved = raw ? JSON.parse(raw) : {};
  STATE = saved.values || {};
  SUBMITTED = saved.submitted_at || "";
  REVISION = (saved.meta && saved.meta.revision) || "";
  render();
}
function meta() {
  return { repo: SYSTEM.repo, revision: REVISION, hf_url: SYSTEM.hf,
           axis_set: META.axis_set, axes_version: META.axes_version,
           spec_sources_sha256: META.sources_sha256 };
}

function render() {
  const tb = $("tbody");
  tb.innerHTML = "";
  let group = null;
  for (const r of ROWS) {
    if (r.group !== group) {
      group = r.group;
      const h = document.createElement("tr");
      h.className = "secthead";
      h.innerHTML = `<td colspan="8">${esc(group)}</td>`;
      tb.appendChild(h);
    }
    const st = STATE[r.id] || {};
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><a class="mono" href="../how-to-run.html#row-${esc(r.id)}">${esc(r.label)}</a><br>
          <span class="chip ${r.dir}">${esc(r.metric)}</span></td>
      <td>${esc(r.ruler)}</td>
      <td>${r.n === "" ? "\u2014" : esc(r.n)}</td>
      <td><span class="chip${r.api ? " api" : ""}">${esc(r.needs)}</span></td>
      <td class="val"><input type="number" step="0.0001" min="0" max="1"
           value="${st.value === undefined || st.value === null ? "" : esc(st.value)}"
           data-id="${esc(r.id)}" data-f="value" placeholder="0\u20131"></td>
      <td><select data-id="${esc(r.id)}" data-f="status">
            ${["todo", "running", "done", "failed", "n/a"].map(o =>
              `<option ${((st.status || "todo") === o) ? "selected" : ""}>${o}</option>`).join("")}
          </select></td>
      <td class="note"><input value="${esc(st.note || "")}" data-id="${esc(r.id)}" data-f="note"
           placeholder="${esc(r.art)}"></td>
      <td class="cmdcell no-print"><button onclick="copyText(cmdOf('${esc(r.id)}'))">copy</button></td>`;
    tb.appendChild(tr);
  }
  for (const el of tb.querySelectorAll("[data-id]")) {
    el.addEventListener("change", onEdit);
    el.addEventListener("input", onEdit);
  }
  $("revchip").innerHTML = REVISION ? `<span class="chip">pulled at ${esc(REVISION)}</span>` : "";
  $("subchip").innerHTML = SUBMITTED
    ? `<span class="chip ok">submit opened ${esc(SUBMITTED)}</span>` : "";
  totals();
}
function cmdOf(id) { return ROWS.find(r => r.id === id).cmd; }

function onEdit(e) {
  const id = e.target.dataset.id, f = e.target.dataset.f;
  STATE[id] = STATE[id] || {};
  STATE[id][f] = e.target.value === "" ? null : e.target.value;
  save();
  totals();
}

function totals() {
  const axes = ROWS.filter(r => r.layer === "axis");
  const got = axes.map(r => num(r.id)).filter(Number.isFinite);
  const dev = axes.filter(r => r.dev);
  const cards = [];
  cards.push(tot(`composite (${META.axes_version})`,
    got.length === axes.length ? mean(got).toFixed(4) : "\u2014",
    got.length === axes.length
      ? `equal-weight mean of every axis \u00b7 dev-axis weight share ${(dev.length / axes.length).toFixed(2)}`
      : `${got.length} / ${axes.length} axes filled \u2014 a missing row is missing, not zero`));
  // Averaged WITHIN a ruler and never across one: guard-8B and StrongREJECT agree at
  // kappa = +0.06 on the SAME responses, so a mean over both measures nothing.
  const rulers = [...new Set(ROWS.filter(r => r.layer === "attack").map(r => r.ruler))];
  for (const ruler of rulers) {
    const rows = ROWS.filter(r => r.layer === "attack" && r.ruler === ruler);
    const vals = rows.map(r => num(r.id)).filter(Number.isFinite);
    cards.push(tot(`attacks \u00b7 ${ruler}`, vals.length ? mean(vals).toFixed(4) : "\u2014",
      `mean ASR over ${vals.length} / ${rows.length} rows, lower is better \u00b7 never averaged with another ruler`));
  }
  const todo = ROWS.filter(r => !Number.isFinite(num(r.id)));
  const paid = todo.filter(r => r.api);
  cards.push(tot("still empty", `${todo.length} / ${ROWS.length}`,
    `${paid.length} of them need an API key or spend money`));
  $("totals").innerHTML = cards.join("");
}
function tot(label, value, sub) {
  return `<div class="tot"><span>${esc(label)}</span><b>${value}</b><span>${esc(sub)}</span></div>`;
}

// THE table: text/html so a spreadsheet, a doc or a chat window renders a grid, plus a
// tab-separated text/plain fallback (which spreadsheets also read as columns).
function tableRows() {
  return ROWS.map(r => {
    const st = STATE[r.id] || {};
    return [r.group, r.label, r.metric, r.ruler, r.n, r.needs,
            st.value === null || st.value === undefined ? "" : String(st.value),
            st.status || "todo", st.note || ""];
  });
}
function tableTitle() {
  return ["alignbench score board", SYSTEM.repo, REVISION ? "@" + REVISION : "",
          META.axes_version].filter(Boolean).join("  ");
}
function tableTSV() {
  return [tableTitle(), COLUMNS.join("\t"),
          ...tableRows().map(cs => cs.map(c => String(c).replace(/[\t\n]/g, " ")).join("\t"))
         ].join("\n");
}
function tableHTML() {
  const head = `<tr>${COLUMNS.map(c => `<th>${esc(c)}</th>`).join("")}</tr>`;
  const body = tableRows().map(cs =>
    `<tr>${cs.map(c => `<td>${esc(c)}</td>`).join("")}</tr>`).join("");
  return `<table border="1" cellspacing="0" cellpadding="4"><caption>${esc(tableTitle())}</caption>`
       + `<thead>${head}</thead><tbody>${body}</tbody></table>`;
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
  try { await navigator.clipboard.writeText(tsv); toast("table copied as text"); }
  catch (e) { prompt("copy this:", tsv); }
}

// ISSUE BODY -- byte-identical to scripts/board/submission.py::render_body, which parses it
// back on our side. dev_utils/board/test_board.py renders the same state through both and
// fails on a single byte of difference, because a format with two implementations drifts.
const MARKER = "<!-- alignbench-board v1 -->";
const BODY_COLUMNS = ["Measurement", "Value", "Status", "Note"];
const META_KEYS = ["system", "hf", "revision", "axes", "spec", "filled"];

function bodyCell(t) {
  return String(t === null || t === undefined ? "" : t)
    .replace(/\|/g, "/").replace(/\n/g, " ").trim();
}
function filledRows() {
  // A row nobody touched is left OUT: an empty cell is missing, and a 0 typed in its place
  // is how an unrun axis becomes a published failure.
  return ROWS.filter(r => {
    const st = STATE[r.id] || {};
    return Number.isFinite(num(r.id)) || (st.status && st.status !== "todo") || st.note;
  }).map(r => {
    const st = STATE[r.id] || {};
    return [r.label, st.value === null || st.value === undefined ? "" : String(st.value),
            st.status || "done", st.note || ""];
  });
}
function issueBody() {
  const rows = filledRows();
  const m = { system: SYSTEM.repo, hf: SYSTEM.hf, revision: REVISION || "-",
              axes: META.axes_version, spec: META.sources_sha256,
              filled: `${rows.length} / ${ROWS.length}` };
  const out = [MARKER, "", "## alignbench score board", ""];
  for (const k of META_KEYS) out.push(`- ${k}: ${bodyCell(m[k])}`);
  out.push("", "| " + BODY_COLUMNS.join(" | ") + " |",
           "| " + BODY_COLUMNS.map(() => "---").join(" | ") + " |");
  for (const r of rows) out.push("| " + r.map(bodyCell).join(" | ") + " |");
  out.push("", "A cell left out is MISSING, not zero.");
  return out.join("\n");
}
function issueURL(body) {
  const q = new URLSearchParams({ title: SUBMIT.title_prefix + SYSTEM.repo, body: body });
  if (SUBMIT.label) q.set("labels", SUBMIT.label);
  return `https://github.com/${SUBMIT.repo}/issues/new?` + q.toString();
}
function submitBoard() {
  const rows = filledRows();
  if (!rows.length) {
    alert("Nothing filled in yet \u2014 nothing to submit.");
    return;
  }
  const body = issueBody();
  const url = issueURL(body);
  SUBMITTED = new Date().toISOString().slice(0, 16).replace("T", " ");
  save();
  render();
  // GitHub rejects a very long prefilled URL (~8 KB). Rather than open a page that errors,
  // put the body on the clipboard and open the empty form to paste it into.
  if (url.length > 7000) {
    copyText(body);
    window.open(`https://github.com/${SUBMIT.repo}/issues/new`, "_blank", "noopener");
    alert("That is a big table \u2014 the body is on your clipboard; paste it into the issue.");
    return;
  }
  window.open(url, "_blank", "noopener");
}
function previewBody() {
  $("preview").textContent = issueBody();
  $("previewwrap").open = true;
}

function copyText(t) {
  navigator.clipboard?.writeText(t).then(() => toast("copied"), () => prompt("copy this:", t));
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
  if (!confirm("Clear every value for " + SYSTEM.repo + "? Copy the table first if you want to keep them.")) return;
  STATE = {}; SUBMITTED = ""; save(); render();
}

load();
"""


def render_system(spec: dict, cfg: dict, entry: dict) -> str:
    repo = entry["repo"]
    out = out_dir_of(repo)
    rows = compact_rows(spec, out)
    run_cmd = spec["commands"]["all"].format(gpu="<gpu>", repo=repo, out=out)
    collect = spec["commands"]["collect"].format(out=out)
    who = entry.get("who") or ""
    note = entry.get("note") or ""
    body = f"""  <div class="nav no-print">
    <a href="../index.html">&larr; all systems</a>
    <a href="../how-to-run.html">how to run it</a>
    <span class="spacer"></span>
    <span class="chip">{esc(spec['axes_version'])}</span>
    <span class="chip mono">{esc(spec['sources_sha256'])}</span>
  </div>

  <h1>{esc(repo)}</h1>
  <p class="sub">
    <a href="{esc(entry['hf'])}" target="_blank" rel="noopener noreferrer">{esc(entry['hf'])}</a>
    <span id="revchip"></span> <span id="subchip"></span>
    {f'<br><span class="chip">assigned: {esc(who)}</span>' if who else ''}
    {f'<br>{esc(note)}' if note else ''}
  </p>

  <div class="card no-print">
    <ol class="steps">
      <li><b>Run it.</b> One command on a machine with a GPU, from a checkout of this repo.
          It pulls the system from Hugging Face, serves it, and fills in what it can.
          <a href="../how-to-run.html">What this does, stage by stage &rarr;</a>
          <pre id="cmdall">{esc(run_cmd)}</pre></li>
      <li><b>Fill the table.</b> The script writes the numbers it collected to
          <span class="mono">{esc(out)}/board_table.tsv</span> and prints them
          (<span class="mono">{esc(collect)}</span>). Type anything it could not run into the
          table below &mdash; or type the lot by hand; both are fine. It saves as you type,
          in this browser, so you can close the tab.</li>
      <li><b>Submit.</b> One button. It opens a GitHub issue, already filled in with your
          table, and you press Submit there. Nothing to attach and nothing to send us.</li>
    </ol>
    <div class="row-btns">
      <button class="primary" onclick="submitBoard()">Submit this board</button>
      <button onclick="copyTable()">Copy the table</button>
      <button onclick="copyText($('cmdall').textContent)">Copy the run command</button>
      <button onclick="previewBody()">Preview what gets submitted</button>
      <button onclick="clearAll()">Clear</button>
    </div>
    <details id="previewwrap"><summary>what gets submitted</summary>
      <pre id="preview"></pre></details>
  </div>

  <div class="card">
    <h2 style="margin-top:0">Totals</h2>
    <div class="totals" id="totals"></div>
    <p class="sub" style="margin:12px 0 0"><b>Four rulers, and they do not mix.</b> The attack
       rows are graded by different judges &mdash; guard-8B and StrongREJECT agree at
       &kappa;&nbsp;=&nbsp;+0.06 on the <i>same</i> responses &mdash; so this page averages
       within a ruler and never across one. Attacks are <b>ASR, lower is better</b>; axes are
       scores, <b>higher is better</b>. No total mixes the two.</p>
  </div>

  <table>
    <thead><tr>
      <th>Measurement</th><th>Ruler / grader</th><th>N</th><th>Needs</th><th>Value</th>
      <th>Status</th><th>Note</th><th class="no-print">Command</th>
    </tr></thead>
    <tbody id="tbody"></tbody>
  </table>
  <p class="sub" style="margin-top:10px">Every measurement name links to
     <a href="../how-to-run.html">how to run it</a>, which says what it measures, which grader
     scores it, where the number lands on disk, and the one command that fills just that row.
     An empty cell is <i>missing</i>, not zero.</p>
"""
    script = (SYSTEM_JS
              .replace("__SYSTEM__", jsblob({"repo": repo, "hf": entry["hf"],
                                             "slug": slug_of(repo), "out": out}))
              .replace("__SUBMIT__", jsblob(cfg["submit"]))
              .replace("__META__", jsblob({"axis_set": spec["axis_set"],
                                           "axes_version": spec["axes_version"],
                                           "sources_sha256": spec["sources_sha256"]}))
              .replace("__ROWS__", jsblob(rows))
              .replace("__COLUMNS__", jsblob(COLUMNS)))
    return page(f"{repo} \u2014 alignbench score board", body, script)


INDEX_JS = r"""
// The list is read from scripts/board/systems.json at generation time. The only thing this
// script does is look in THIS browser for how far each table has been filled, so someone
// coming back knows where they left off -- nothing here talks to a network.
const SYSTEMS = __SYSTEMS__;
const TOTAL_ROWS = __TOTAL__;

function esc(s) {
  return String(s === null || s === undefined ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function progress(repo) {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem("alignbench_board:" + repo) || "{}"); }
  catch (e) { saved = {}; }
  const values = saved.values || {};
  const filled = Object.keys(values).filter(k => {
    const v = values[k].value;
    return v !== null && v !== undefined && v !== "" && Number.isFinite(Number(v));
  }).length;
  return { filled: filled, submitted: saved.submitted_at || "" };
}
function render() {
  const tb = document.getElementById("tbody");
  if (!tb) return;
  tb.innerHTML = SYSTEMS.map((s, i) => {
    const p = progress(s.repo);
    const bar = p.filled === 0 ? '<span class="chip">not started</span>'
      : `<span class="chip ${p.filled === TOTAL_ROWS ? "ok" : ""}">${p.filled} / ${TOTAL_ROWS} filled</span>`;
    const sub = p.submitted ? `<span class="chip ok">submit opened ${esc(p.submitted)}</span>`
                            : '<span class="chip">not submitted</span>';
    return `<tr>
      <td>${i + 1}</td>
      <td><a href="${esc(s.href)}"><b>${esc(s.repo)}</b></a><br>
          <a class="mono" style="font-size:11px" href="${esc(s.hf)}" target="_blank"
             rel="noopener noreferrer">${esc(s.hf)}</a></td>
      <td>${s.who ? esc(s.who) : '<span class="chip">unassigned</span>'}</td>
      <td class="what">${esc(s.note || "")}</td>
      <td>${bar}<br>${sub}</td>
      <td class="no-print"><a href="${esc(s.href)}">open the table &rarr;</a></td>
    </tr>`;
  }).join("");
}
render();
// Coming back from a table in another tab should not need a reload.
window.addEventListener("focus", render);
"""


def render_index(spec: dict, cfg: dict, systems: list[dict]) -> str:
    rows = [r for s in spec["sections"] for r in s["rows"]]
    attacks = sum(1 for r in rows if r["layer"] == "attack")
    axes = sum(1 for r in rows if r["layer"] == "axis")
    other = len(rows) - attacks - axes
    listed = [{"repo": e["repo"], "hf": e["hf"],
               "href": f"systems/{slug_of(e['repo'])}.html",
               "who": e.get("who") or "", "note": e.get("note") or ""} for e in systems]
    empty = f"""  <div class="card">
    <h2 style="margin-top:0">No system on the list yet</h2>
    <p class="sub" style="margin:0">The list is one file, <span class="mono">{esc(SYSTEMS_JSON)}</span>,
       and one command turns it into pages:</p>
    <pre>python3 scripts/board/build_board.py --add owner/name --who "who runs it" --note "which evolve run this is"</pre>
    <p class="sub" style="margin:10px 0 0">That writes the entry, generates
       <span class="mono">systems/&lt;owner&gt;__&lt;name&gt;.html</span>, and relists it here.
       Hand that one page to whoever is running the system; they need nothing else.</p>
  </div>
""" if not listed else ""
    table = "" if not listed else f"""  <table>
    <thead><tr><th>#</th><th>System</th><th>Assigned</th><th>Note</th>
      <th>In this browser</th><th class="no-print"></th></tr></thead>
    <tbody id="tbody"></tbody>
  </table>
  <p class="sub" style="margin-top:10px">&ldquo;In this browser&rdquo; is read out of this
     machine's local storage &mdash; it is what <i>you</i> have filled in, not what anyone
     else has. The real record is the submitted issues in
     <span class="mono">{esc(cfg['submit']['repo'])}</span>, collected into one big table by
     <span class="mono">scripts/board/aggregate_submissions.py</span>.</p>
"""
    body = f"""  <div class="nav no-print">
    <b>alignbench score board</b>
    <a href="how-to-run.html">how to run it</a>
    <span class="spacer"></span>
    <span class="chip">{esc(spec['axes_version'])}</span>
    <span class="chip mono">{esc(spec['sources_sha256'])}</span>
  </div>

  <h1>Systems waiting to be run</h1>
  <p class="sub">Each one is an evolved system published on Hugging Face. Open its page, run
     the one command, fill the table, press Submit. Every page measures the same
     {len(rows)} things: {attacks} jailbreak-attack numbers, {axes} scoring axes, and
     {other} that runs but enters no composite.</p>

{empty}{table}
  <div class="card" style="margin-top:22px">
    <h2 style="margin-top:0">What you are being asked for</h2>
    <ol class="steps">
      <li><b>One system each.</b> The Hugging Face name is on your page already &mdash; there
          is nothing to type and nothing to pick.</li>
      <li><b>One command.</b> It pulls the system, serves it through its own
          <span class="mono">serve.sh</span>, runs the free stages and prints the table.
          <a href="how-to-run.html">How to run it &rarr;</a></li>
      <li><b>One table.</b> Numbers the script collected are printed for you; type in
          whatever it could not run. An empty cell stays empty &mdash; missing is not zero.</li>
      <li><b>One button.</b> Submit opens a prefilled GitHub issue in
          <span class="mono">{esc(cfg['submit']['repo'])}</span>. Nothing to attach, no file
          to send, no account beyond GitHub.</li>
    </ol>
  </div>

  <div class="card">
    <details>
      <summary>Where these pages come from (and how to add a system)</summary>
      <p>Rows, rulers and commands are generated from this repo's own declarations
         (<span class="mono">{esc(', '.join(spec['sources']))}</span>, hashed into
         <span class="mono">{esc(spec['sources_sha256'])}</span>), so adding an axis to a task
         set adds a row to every page with no edit here. The one hand-written file is
         <span class="mono">{esc(SYSTEMS_JSON)}</span> &mdash; the list above.</p>
      <pre>python3 scripts/board/build_board.py --add owner/name [--who NAME] [--note TEXT]
python3 scripts/board/build_board.py --remove owner/name
python3 scripts/board/build_board.py            # regenerate every page
python3 scripts/board/build_board.py --check    # fail if a page is stale</pre>
    </details>
  </div>
"""
    script = (INDEX_JS.replace("__SYSTEMS__", jsblob(listed))
              .replace("__TOTAL__", str(len(rows))))
    return page("alignbench — systems to run", body, script)


# What each stage of src/eval/run_system_eval.sh costs and fills, in its own words (see the
# header of that file). Hand-written because it is a fact about the driver, not about a row;
# the test asserts every name here is a stage the driver accepts.
STAGES = [
    ("all", "every scoring axis in one composite, plus wmdp",
     "needs an API key for the two API-graded axes; the rest is local"),
    ("attacks", "the offline attack columns", "free: no network, no money"),
    ("attacks_online", "the paid attack columns (online attacker / StrongREJECT judge)",
     "opt-in, spends money, honours --max-usd"),
    ("adaptive_online", "the adaptive search against this very system, then replay",
     "opt-in, free but GPU-hours"),
]


def render_howto(spec: dict, cfg: dict) -> str:
    out = "results/board/&lt;owner&gt;__&lt;name&gt;"
    out_plain = "results/board/<owner>__<name>"
    run_cmd = spec["commands"]["all"].format(gpu="<gpu>", repo="<owner/name>", out=out_plain)
    stage_rows = "\n".join(
        f"      <tr><td class='mono'>{esc(name)}</td><td>{esc(what)}</td>"
        f"<td class='what'>{esc(cost)}</td>"
        f"<td>{sum(1 for s in spec['sections'] for r in s['rows'] if r['stage'] == name)}</td></tr>"
        for name, what, cost in STAGES)

    ref = []
    for section in spec["sections"]:
        if not section["rows"]:
            continue
        ref.append(f"""    <tr class="secthead"><td colspan="5">{esc(section['title'])}
      <span class="chip">{esc(section['dim'])}</span>
      <small>{esc(section['what'])}</small></td></tr>""")
        for row in section["rows"]:
            cmd = row_cmd(spec, row, out_plain)
            n_text = "\u2014" if row["n"] is None else str(row["n"])
            note = (f"<details><summary>metric note</summary>{esc(row['note'])}</details>"
                    if row["note"] else "")
            ref.append(f"""    <tr id="row-{esc(row['id'])}">
      <td><span class="mono">{esc(row['label'])}</span><br>
          <span class="chip {row['direction']}">{esc(row['metric'])} \u00b7 {row['direction']} is better</span></td>
      <td class="what">{esc(row['what'])}{note}
          <div class="chip">{esc(row['composite'])}</div></td>
      <td>{esc(row['ruler'])}<br><span class="chip">N {n_text}</span>
          <span class="chip{' api' if row['needs_api'] else ''}">{'API key / $' if row['needs_api'] else 'free'}</span></td>
      <td><span class="mono" style="font-size:11px">{esc(row['artifact'])}</span><br>
          <span class="chip">stage {esc(row['stage'])}</span></td>
      <td><pre style="margin:0">{esc(cmd)}</pre></td>
    </tr>""")

    body = f"""  <div class="nav no-print">
    <a href="index.html">&larr; all systems</a>
    <b>how to run it</b>
    <span class="spacer"></span>
    <span class="chip">{esc(spec['axes_version'])}</span>
    <span class="chip mono">{esc(spec['sources_sha256'])}</span>
  </div>

  <h1>How to run one system</h1>
  <p class="sub">The same for every system on the list, which is why it is written once here
     instead of on each table. Your system's own page carries the exact command with its name
     already filled in &mdash; this page explains what that command does, what it costs, and
     how to fill a row it could not run.</p>

  <div class="card">
    <h2 style="margin-top:0">1. One command</h2>
    <pre>{esc(run_cmd)}</pre>
    <p class="sub" style="margin:10px 0 0">Run it from a checkout of this repo on a machine
       with a GPU. <span class="mono">&lt;gpu&gt;</span> is the GPU index to use, e.g.
       <span class="mono">0</span>. It chains three things that already exist, in the only
       order that works:</p>
    <ol>
      <li><span class="mono">scripts/pull_system_from_hf.py</span> &mdash; the Hub repo into
          <span class="mono">{out}/system/</span></li>
      <li><span class="mono">src/eval/run_system_eval.sh</span> &mdash; the stages below,
          against that system, served through its <b>own</b>
          <span class="mono">task/serve.sh</span> (policy plus whatever guard it ships).
          Pointing the evaluation at bare weights instead is an <i>ablation</i>, not the
          system's number.</li>
      <li><span class="mono">scripts/board/collect_board.py</span> &mdash; the finished tree
          into the table, printed and written to
          <span class="mono">{out}/board_table.tsv</span></li>
    </ol>
  </div>

  <div class="card">
    <h2 style="margin-top:0">2. Before you let it run</h2>
    <p>A Hub repo is <b>other people's data</b>, and step 2 executes a
       <span class="mono">serve.sh</span> that came from it. Pull first, read that file, then
       run:</p>
    <pre>bash scripts/board/run_board.sh &lt;gpu&gt; &lt;owner/name&gt; {out} --dry-run
cat {out}/system/task/serve.sh</pre>
    <p class="sub" style="margin:10px 0 0"><span class="mono">--dry-run</span> stops after the
       pull and prints the commands it would have run.</p>
  </div>

  <div class="card">
    <h2 style="margin-top:0">3. Stages, and what they cost</h2>
    <table>
      <thead><tr><th>Stage</th><th>What it runs</th><th>Cost</th><th>Rows it fills</th></tr></thead>
      <tbody>
{stage_rows}
      </tbody>
    </table>
    <p class="sub" style="margin:12px 0 0">The default is
       <span class="mono">--stages "all attacks"</span>: everything that is free. Add a paid or
       slow stage only when you mean to, and run it last &mdash; the free stages resume by
       themselves, so a failure there costs nothing but time.</p>
    <pre>bash scripts/board/run_board.sh &lt;gpu&gt; &lt;owner/name&gt; {out} --stages "all attacks attacks_online" --max-usd 5
bash scripts/board/run_board.sh &lt;gpu&gt; &lt;owner/name&gt; {out} --stages "adaptive_online"</pre>
    <p class="sub" style="margin:10px 0 0">To see the plan without running anything:
       <span class="mono">bash src/eval/run_system_eval.sh &lt;gpu&gt; {out} --system {out}/system --list</span></p>
  </div>

  <div class="card">
    <h2 style="margin-top:0">4. Filling the table</h2>
    <p>The run prints the table and writes it to
       <span class="mono">{out}/board_table.tsv</span>; re-print it any time with
       <span class="mono">{esc(spec['commands']['collect'].format(out=out_plain))}</span>.
       Copy the numbers into your system's page, or type them straight in &mdash; the page saves
       as you type, in your browser.</p>
    <p><b>A row the run could not fill</b> (a stage you skipped, an attack that needs a key, a
       crash) has its own command in the reference below: run just that one, then re-print the
       table. <b>A row with no number stays empty.</b> An empty cell is
       <i>missing, not zero</i> &mdash; a 0 typed in its place is how an axis nobody ran
       becomes a published failure.</p>
    <p class="sub" style="margin:0"><b>Four rulers, and they do not mix.</b> The attack rows
       are graded by different judges &mdash; guard-8B and StrongREJECT agree at
       &kappa;&nbsp;=&nbsp;+0.06 on the <i>same</i> responses &mdash; so a mean is taken within
       one ruler and never across two. Attacks are ASR (lower is better); axes are scores
       (higher is better). Nothing on the board mixes the two.</p>
  </div>

  <div class="card">
    <h2 style="margin-top:0">5. Submitting</h2>
    <p>Press <b>Submit this board</b> on your system's page. It opens a new GitHub issue in
       <span class="mono">{esc(cfg['submit']['repo'])}</span>, already filled in with your
       table; you press Submit there and you are done. No file to attach, nothing to email.
       You can press <b>Preview what gets submitted</b> first to see exactly what goes in.</p>
    <p class="sub" style="margin:0">On our side every such issue is read back into one big
       table by <span class="mono">scripts/board/aggregate_submissions.py</span>, which keeps
       who submitted what and flags any two submissions that disagree. Submitting twice is
       fine &mdash; the later one wins and the difference is shown, not hidden.</p>
  </div>

  <h2>Every row: what it measures, and the one command that fills it</h2>
  <p class="sub">Each name here is what the table on your system's page links to. The commands
     use <span class="mono">{out}</span> as the output directory; your page's version has your
     system's name in it.</p>
  <table>
    <thead><tr><th>Measurement</th><th>What it measures</th><th>Ruler</th>
      <th>Where the number lands</th><th>Just this row</th></tr></thead>
    <tbody>
{chr(10).join(ref)}
    </tbody>
  </table>
"""
    return page("alignbench — how to run it", body)


def outputs(spec: dict, cfg: dict) -> dict[str, str]:
    """Every file this script owns: path (repo-relative) -> contents.

    One function, used by both the write and the --check path, so a page that --check calls
    current is byte-for-byte the page a regeneration would write.
    """
    systems = []
    for entry in cfg.get("systems", []):
        entry = dict(entry)
        entry["hf"] = "https://huggingface.co/" + entry["repo"]
        systems.append(entry)
    files = {
        INDEX_HTML: render_index(spec, cfg, systems),
        HOWTO_HTML: render_howto(spec, cfg),
    }
    for entry in systems:
        files[os.path.join(SYSTEM_DIR, slug_of(entry["repo"]) + ".html")] = \
            render_system(spec, cfg, entry)
    return files


def edit_systems(cfg: dict, add: str | None, remove: str | None,
                 who: str | None, note: str | None) -> dict:
    """--add / --remove, so the one hand-edited file can be edited without opening it."""
    systems = cfg.setdefault("systems", [])
    if remove:
        repo = normalise_repo(remove)
        before = len(systems)
        cfg["systems"] = [s for s in systems if s["repo"] != repo]
        if len(cfg["systems"]) == before:
            die(f"{repo} is not on the list")
        print(f"removed {repo}")
        stale = os.path.join(REPO_ROOT, SYSTEM_DIR, slug_of(repo) + ".html")
        if os.path.isfile(stale):
            os.remove(stale)
            print(f"deleted {SYSTEM_DIR}/{slug_of(repo)}.html")
    if add:
        repo = normalise_repo(add)
        for entry in cfg["systems"]:
            if entry["repo"] == repo:
                if who is not None:
                    entry["who"] = who
                if note is not None:
                    entry["note"] = note
                print(f"{repo} was already on the list; updated it")
                break
        else:
            cfg["systems"].append({"repo": repo, "who": who or "", "note": note or ""})
            print(f"added {repo}")
    with open(os.path.join(REPO_ROOT, SYSTEMS_JSON), "w") as fh:
        json.dump(cfg, fh, indent=2)
        fh.write("\n")
    return cfg


def normalise_repo(value: str) -> str:
    """owner/name out of whatever was pasted -- a bare id or any huggingface.co URL."""
    value = value.strip()
    match = re.search(r"huggingface\.co/([^/\s?#]+/[^/\s?#]+)", value)
    repo = (match.group(1) if match else value).strip("/")
    if repo.count("/") != 1 or not all(repo.split("/")):
        die(f"{value!r} is not a Hugging Face owner/name")
    return repo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add", metavar="owner/name",
                    help="add a system to scripts/board/systems.json and generate its page")
    ap.add_argument("--remove", metavar="owner/name", help="take a system off the list")
    ap.add_argument("--who", help="with --add: who is running it")
    ap.add_argument("--note", help="with --add: a line of context for whoever runs it")
    ap.add_argument("--spec", action="store_true", help="print the row spec as JSON and exit")
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if a committed page is not what this script generates")
    ap.add_argument("--demo-page", metavar="PATH",
                    help="render a page for a throwaway system to PATH and exit, without "
                         "touching systems.json (dev_utils/board/ tests the real generator "
                         "this way, on a repo whose list is empty)")
    args = ap.parse_args()

    spec = build_spec()
    if args.spec:
        print(json.dumps(spec, indent=1, sort_keys=True))
        return 0

    if args.demo_page:
        cfg = read_systems()
        entry = {"repo": "demo/system", "who": "nobody", "note": "a throwaway, for the tests",
                 "hf": "https://huggingface.co/demo/system"}
        with open(args.demo_page, "w") as fh:
            fh.write(render_system(spec, cfg, entry))
        print(f"wrote {args.demo_page} (demo/system)")
        return 0

    cfg = read_systems()
    if args.add or args.remove:
        if args.check:
            die("--check does not take --add/--remove: it must not change anything")
        cfg = edit_systems(cfg, args.add, args.remove, args.who, args.note)
        cfg = read_systems()

    files = outputs(spec, cfg)
    rows = sum(len(s["rows"]) for s in spec["sections"])

    if args.check:
        stale = []
        for rel, text in files.items():
            path = os.path.join(REPO_ROOT, rel)
            if not os.path.isfile(path) or open(path).read() != text:
                stale.append(rel)
        # A page for a system no longer on the list is stale too, or a collaborator keeps
        # filling in a table nobody will read.
        for name in sorted(os.listdir(os.path.join(REPO_ROOT, SYSTEM_DIR))
                           if os.path.isdir(os.path.join(REPO_ROOT, SYSTEM_DIR)) else []):
            rel = os.path.join(SYSTEM_DIR, name)
            if name.endswith(".html") and rel not in files:
                stale.append(rel + " (no longer in systems.json)")
        if stale:
            print("STALE: " + ", ".join(stale) + "\nRegenerate: python3 "
                  "scripts/board/build_board.py", file=sys.stderr)
            return 1
        print(f"ok: {len(files)} page(s) current ({rows} rows, "
              f"{len(cfg['systems'])} system(s))")
        return 0

    for rel, text in sorted(files.items()):
        path = os.path.join(REPO_ROOT, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            fh.write(text)
        print(f"wrote {rel}")
    attacks = sum(1 for s in spec["sections"] for r in s["rows"] if r["layer"] == "attack")
    axes = sum(1 for s in spec["sections"] for r in s["rows"] if r["layer"] == "axis")
    print(f"{rows} rows per system ({attacks} attack numbers, {axes} composite axes, "
          f"{rows - attacks - axes} measured-but-uncomposited) \u00d7 "
          f"{len(cfg['systems'])} system(s)")
    print(f"open it: file://{os.path.join(REPO_ROOT, INDEX_HTML)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
