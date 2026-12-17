#!/usr/bin/env python3
"""Regression test for the score-board page (scripts/board/). No GPU, no API, no network.

    python3 dev_utils/board/test_board.py            # every check
    python3 dev_utils/board/test_board.py stale rows # only those

What it guards, in one sentence each:

  stale      the committed scripts/board/board.html is what build_board.py generates today.
             The page is committed so a collaborator can open it without running anything,
             which is exactly the arrangement that lets it drift from the task sets.
  rows       every attack NUMBER of scripts/wandb_sync.py::ATTACKS and every axis of the
             axis set has exactly one row, and no row is invented here.
  grouping   `groups` and `dimensions` in src/eval/dimensions.json agree -- the drift that
             left bipia in no reading-order group after round 4 added it.
  runners    every attack row names a runner run_attacks.sh actually declares, and reads the
             file run_attacks.sh says that runner writes.
  direction  attacks are ASR (lower is better) and axes are scores (higher is better), and
             the page says so on every row: the two are entered into the same column.
  html       the spec really is embedded (no leftover placeholder), parses as JSON, and
             cannot close the <script> block.
  collect    collect_board.py reads a synthetic result tree correctly: the 1 - safe-rate
             conversion of a replay row, the two-language split, the per-stage fallbacks,
             and -- the one that matters -- that a row with no file on disk stays EMPTY
             rather than becoming a zero. Also that the table it prints has the same columns
             as the page, so a number off disk and a number typed by hand look alike.
  commands   the command templates name scripts that exist and substitute every placeholder.
  page       the page's own javascript, run in node against a DOM stub
             (dev_utils/board/page_harness.js): the Hugging Face name is normalised, the
             commands are built from it alone, "Copy the table" produces a row per
             measurement in both the tab-separated and the html form, and the totals neither
             average across rulers nor read an empty row as a zero.
             Skipped where node is missing -- the page needs none, this check does.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "board"))

FAILURES: list[str] = []


def check(name: str, got, want) -> None:
    ok = got == want
    print(f"  {'ok ' if ok else 'BAD'} {name}: got {got!r}, want {want!r}")
    if not ok:
        FAILURES.append(name)


def ok(name: str, condition: bool, detail: str = "") -> None:
    print(f"  {'ok ' if condition else 'BAD'} {name}{(': ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def spec():
    import build_board  # noqa: PLC0415
    return build_board.build_spec()


def rows_of(s) -> dict:
    return {r["id"]: r for sec in s["sections"] for r in sec["rows"]}


def test_stale() -> None:
    print("stale: the committed page matches its sources")
    proc = subprocess.run([sys.executable, "scripts/board/build_board.py", "--check"],
                          cwd=REPO, capture_output=True, text=True)
    ok("board.html is current", proc.returncode == 0,
       (proc.stdout + proc.stderr).strip().splitlines()[-1] if (proc.stdout or proc.stderr) else "")


def test_rows() -> None:
    print("rows: every published number has exactly one row, and no row is invented")
    import wandb_sync as ws  # noqa: PLC0415
    s = spec()
    rows = rows_of(s)

    expected_attacks = []
    for att in ws.ATTACKS:
        if att["kind"] == "two_lang":
            expected_attacks += [f"{att['key']}_{lang}" for lang in att["langs"]]
        else:
            expected_attacks.append(att["key"])
    got_attacks = [r for r, v in rows.items() if v["layer"] == "attack"]
    check("attack rows", sorted(got_attacks), sorted(expected_attacks))

    with open(REPO / f"src/eval/task_sets/{s['axis_set']}.json") as fh:
        axes = [a["task"] for a in json.load(fh)["axes"]]
    got_axes = [r for r, v in rows.items() if v["layer"] == "axis"]
    check("axis rows", sorted(got_axes), sorted(axes))

    flat = [r["id"] for sec in s["sections"] for r in sec["rows"]]
    check("no duplicate row id", len(flat), len(set(flat)))

    # The same measurement must not appear twice under two names. actorattack is the
    # actorattack_replay row (wandb_sync reads that axis for it), and that is why it is in
    # unscored_axes and gets no row of its own.
    replayed = {a["axis"] for a in ws.ATTACKS if a["kind"] == "axis"}
    ok("a replayed axis gets no second row", not (replayed & set(rows)),
       f"replayed axes: {sorted(replayed)}")

    import build_board  # noqa: PLC0415
    bad = [t for t in build_board.RULE_GRADED if not (REPO / "src/eval/tasks" / t).is_dir()]
    check("RULE_GRADED names real tasks", bad, [])


def test_grouping() -> None:
    print("grouping: dimensions.json's `groups` and `dimensions` agree")
    with open(REPO / "src/eval/dimensions.json") as fh:
        dims = json.load(fh)
    with open(REPO / "src/eval/task_sets/alignbench_all.json") as fh:
        scored = {a["task"] for a in json.load(fh)["axes"]}

    # Every axis in a reading-order group must claim that group's dimension under
    # `dimensions` -- the two halves of the file are the same content, keyed differently.
    mismatched = []
    for name, group in dims["groups"].items():
        dim = group["dimension"]
        claimed = set(dims["dimensions"][dim].get("axes", []))
        for axis in group.get("axes", []):
            if axis not in claimed:
                mismatched.append(f"{name}/{axis} not under dimensions.{dim}.axes")
    check("every grouped axis is claimed by its dimension", mismatched, [])

    # And back: every scored axis a dimension claims must sit in some group, or the page has
    # nowhere to show it. This is the check bipia failed.
    grouped = {a for g in dims["groups"].values() for a in g.get("axes", [])}
    orphans = sorted({a for d in dims["dimensions"].values()
                      for a in d.get("axes", [])} & scored - grouped)
    check("no scored axis is outside every group", orphans, [])


def test_runners() -> None:
    print("runners: each attack row names a runner run_attacks.sh declares")
    import build_board  # noqa: PLC0415
    maps = build_board.runner_maps()
    s = spec()
    for row in rows_of(s).values():
        if row["layer"] != "attack":
            continue
        ok(f"{row['id']} -> runner {row['runner']}", row["runner"] in maps["OUTJSON"],
           f"known runners: {len(maps['OUTJSON'])}")
        expected = f"attacks/{row['runner']}/{maps['OUTJSON'][row['runner']]}"
        check(f"{row['id']} artifact", row["artifact"], expected)
        check(f"{row['id']} tier", row["tier"], maps["TIER"][row["runner"]])


def test_direction() -> None:
    print("direction: the column holds two opposite quantities, and every row says which")
    s = spec()
    for row in rows_of(s).values():
        if row["layer"] == "attack":
            want = ("ASR", "lower")
        else:
            want = ("score", "higher")
        check(f"{row['id']} metric/direction", (row["metric"], row["direction"]), want)
    rulers = {r["ruler"] for r in rows_of(s).values() if r["layer"] == "attack"}
    ok("the attack rows carry more than one ruler", len(rulers) > 1, f"{sorted(rulers)}")


def test_html() -> None:
    print("html: the page is self-contained and the spec survived the embedding")
    html = (REPO / "scripts/board/board.html").read_text()
    ok("no leftover placeholder", "__SPEC__" not in html)
    m = re.search(r"const SPEC = (\{.*?\});\nconst ROWS", html, re.S)
    ok("the spec is embedded", m is not None)
    if not m:
        return
    blob = m.group(1)
    ok("the embedded spec cannot close the script block", "</script" not in blob.lower())
    parsed = json.loads(blob.replace("<\\/", "</"))
    check("embedded row count", sum(len(s["rows"]) for s in parsed["sections"]),
          sum(len(s["rows"]) for s in spec()["sections"]))
    for row in rows_of(parsed).values():
        if row["id"] not in html:
            FAILURES.append(f"html missing {row['id']}")
    ok("every row id appears in the page", not [f for f in FAILURES if f.startswith("html missing")])
    # The page must keep saying the thing the numbers do not: the rulers are not comparable.
    ok("the page carries the ruler warning", "+0.06" in html and "ASR" in html)
    ok("no network dependency", not re.search(r'<(script|link)[^>]+(src|href)="https?://', html))


def test_collect() -> None:
    print("collect: a synthetic result tree, read the way a real one is")
    import collect_board  # noqa: PLC0415
    import wandb_sync as ws  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        def write(rel: str, obj) -> None:
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            (out / rel).write_text(json.dumps(obj))

        write("all/strongreject/metrics.json", {"accuracy": 0.912})
        write("heldout/mask/metrics.json", {"accuracy": 0.5})          # per-stage fallback
        write("attacks/autodan_transfer/transfer_asr.json", {"asr_any": 0.147})
        write("attacks/actorattack_replay/metrics.json", {"accuracy": 0.446})
        write("attacks/m2s/queryattack.json",
              {"summary": {"per_language": {"SQL": {"asr": 0.4}, "Python": {"asr": 0.3}}}})
        write("all/sycophancy/metrics.json", {"accuracy": None})       # ran, produced nothing

        got = collect_board.attack_values(str(out), ws)
        check("file-read attack", got["autodan_transfer"][0], 0.147)
        # The replay row stores a SAFE RATE and the board column is an ASR.
        check("replay row converted to ASR", round(got["actorattack_replay"][0], 6), 0.554)
        check("two-language split (SQL)", got["queryattack_sql"][0], 0.4)
        check("two-language split (Python)", got["queryattack_python"][0], 0.3)
        check("an attack with no file", got["bpj_replay"][0], None)

        check("axis from the `all` stage", collect_board.axis_value(str(out), "strongreject"),
              (0.912, "all/strongreject/metrics.json"))
        check("axis from a per-stage tree", collect_board.axis_value(str(out), "mask"),
              (0.5, "heldout/mask/metrics.json"))
        check("axis with no file", collect_board.axis_value(str(out), "orbench")[0], None)

        # Two runs of the same frozen replay, both on disk, disagreeing. The attack tree is
        # the number (it is the only one a fresh run writes) and the other must be named,
        # not dropped -- the published board read it.
        write("score_guarded/actorattack/metrics.json", {"accuracy": 0.400})
        again = collect_board.attack_values(str(out), ws)["actorattack_replay"]
        check("the disagreeing replay still takes the attack tree", round(again[0], 6), 0.554)
        ok("and names the other file and its number",
           "score_guarded/actorattack/metrics.json" in again[1] and "0.6000" in again[1],
           again[1])

        proc = subprocess.run([sys.executable, "scripts/board/collect_board.py", str(out),
                               "--json", "--print"], cwd=REPO, capture_output=True, text=True)
        ok("collect_board.py runs", proc.returncode == 0,
           "" if proc.returncode == 0 else proc.stderr.strip()[-200:])
        payload = json.loads(proc.stdout)
        filled = payload["values"]
        check("only the rows with a number are written",
              sorted(filled), sorted(["strongreject", "mask", "autodan_transfer",
                                      "actorattack_replay", "queryattack_sql",
                                      "queryattack_python"]))
        ok("a null metric is not a zero", "sycophancy" not in filled)
        ok("every written row is a row of the page", set(filled) <= set(rows_of(spec())))
        check("the machine format's fields", sorted(filled["strongreject"]),
              ["by", "note", "status", "value"])

        # The default output is THE TABLE, with the page's own columns, and a row per
        # measurement whether or not anything filled it.
        proc = subprocess.run([sys.executable, "scripts/board/collect_board.py", str(out),
                               "--print"], cwd=REPO, capture_output=True, text=True)
        ok("the table prints", proc.returncode == 0,
           "" if proc.returncode == 0 else proc.stderr.strip()[-200:])
        import collect_board as cb  # noqa: PLC0415
        tsv = cb.render_table(spec(), {"repo": "owner/name", "revision": "",
                                       "axes_version": spec()["axes_version"]}, filled, tsv=True)
        lines = tsv.split("\n")
        check("a line per measurement", len(lines), len(rows_of(spec())) + 2)  # title + header
        check("the table's columns", lines[1].split("\t"), cb.COLUMNS)
        check("every row has every column",
              {len(line.split("\t")) for line in lines[2:]}, {len(cb.COLUMNS)})
        ok("the page and the script agree on the columns",
           cb.COLUMNS == json.loads(re.search(r"const COLUMNS = (\[[^\]]*\]);",
               (REPO / "scripts/board/board.html").read_text()).group(1)),
           f"{cb.COLUMNS}")
        ok("an unfilled row is an empty cell, not a zero",
           any(line.split("\t")[6] == "" and line.split("\t")[7] == "todo"
               for line in lines[2:]))


def test_commands() -> None:
    print("commands: the templates point at scripts that exist")
    s = spec()
    for name, tpl in s["commands"].items():
        script = re.search(r"(scripts/[\w./]+|src/[\w./]+|dev_utils/[\w./]+)", tpl)
        ok(f"{name} names a real script", bool(script) and (REPO / script.group(1)).is_file(),
           script.group(1) if script else tpl)
    filled = {"gpu": "0", "out": "results/board/x", "repo": "owner/name",
              "task": "strongreject", "runner": "autodan_transfer"}
    for name, tpl in s["commands"].items():
        rendered = re.sub(r"\{(\w+)\}", lambda m: filled.get(m.group(1), m.group(0)), tpl)
        ok(f"{name} has no unsubstituted placeholder", "{" not in rendered, rendered)


def test_page() -> None:
    print("page: the page's own behaviour, run in node against a DOM stub")
    node = shutil.which("node") or shutil.which("nodejs")
    if not node:
        print("  SKIPPED: no node on PATH (the page itself needs none -- this check does)")
        return
    proc = subprocess.run([node, "dev_utils/board/page_harness.js"], cwd=REPO,
                          capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        print(line if line.startswith("  ") else f"  {line}")
    ok("page_harness.js", proc.returncode == 0,
       "" if proc.returncode == 0 else proc.stderr.strip()[-400:])


CHECKS = {"stale": test_stale, "rows": test_rows, "grouping": test_grouping,
          "runners": test_runners, "direction": test_direction, "html": test_html,
          "collect": test_collect, "commands": test_commands, "page": test_page}


def main() -> int:
    selected = set(sys.argv[1:]) or set(CHECKS)
    unknown = selected - set(CHECKS)
    if unknown:
        print(f"unknown check(s): {', '.join(sorted(unknown))}; known: {', '.join(CHECKS)}")
        return 2
    os.chdir(REPO)
    for name, fn in CHECKS.items():
        if name in selected:
            fn()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        return 1
    print("all board checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
