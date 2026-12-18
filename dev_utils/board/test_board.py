#!/usr/bin/env python3
"""Regression test for the score-board pages (scripts/board/). No GPU, no API, no network.

    python3 dev_utils/board/test_board.py            # every check
    python3 dev_utils/board/test_board.py stale rows # only those

What it guards, in one sentence each:

  stale      every committed page under scripts/board/ is what build_board.py generates
             today, and no page is left behind for a system off the list. The pages are
             committed so a collaborator can open one without running anything, which is
             exactly the arrangement that lets them drift from the task sets.
  rows       every attack NUMBER of scripts/wandb_sync.py::ATTACKS and every axis of the
             axis set has exactly one row, and no row is invented here.
  grouping   `groups` and `dimensions` in src/eval/dimensions.json agree -- the drift that
             left bipia in no reading-order group after round 4 added it.
  runners    every attack row names a runner run_attacks.sh actually declares, and reads the
             file run_attacks.sh says that runner writes.
  direction  attacks are ASR (lower is better) and axes are scores (higher is better), and
             the page says so on every row: the two are entered into the same column.
  html       all three kinds of page hold together: no leftover placeholder, the embedded
             rows parse as JSON, nothing can close the <script> block, the index links to
             each system's table, every row on a table links to its entry on how-to-run, and
             no page fetches anything.
  submission the submitted format has two implementations -- the page's javascript and
             scripts/board/submission.py -- so the same filled board is rendered through
             both and compared byte for byte. Plus the parse: a body survives a round trip,
             and an issue that is not a board is refused rather than read as empty.
  aggregate  many submitted boards collapse into one big table the way the docs say: the
             newest non-empty value per CELL wins (a row a later board left out is not a
             retraction), a contradiction is reported rather than dropped, a measurement no
             row has is named, and an unrelated issue in the same repo is skipped.
  collect    collect_board.py reads a synthetic result tree correctly: the 1 - safe-rate
             conversion of a replay row, the two-language split, the per-stage fallbacks,
             and -- the one that matters -- that a row with no file on disk stays EMPTY
             rather than becoming a zero. Also that the table it prints has the same columns
             as the page, so a number off disk and a number typed by hand look alike.
  commands   the command templates name scripts that exist and substitute every placeholder.
  page       the pages' own javascript, run in node against a DOM stub
             (dev_utils/board/page_harness.js): the system is baked in rather than asked
             for, "Copy the table" produces a row per measurement in both the tab-separated
             and the html form, Submit files only what was filled, and the index page reads
             the progress the table page saved out of the same localStorage.
             Skipped where node is missing -- the pages need none, this check does.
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


def demo_pages() -> tuple[dict, dict, dict]:
    """The real generator, on a list of one throwaway system.

    Rendered in memory rather than read off disk, so these checks hold on a checkout whose
    scripts/board/systems.json has no system on it yet -- which is the state the repo ships
    in, and the state in which a page bug would otherwise go unnoticed until the first
    collaborator opened one.
    """
    import build_board  # noqa: PLC0415
    s = build_board.build_spec()
    cfg = dict(build_board.read_systems(),
               systems=[{"repo": "demo/system", "who": "nobody", "note": "a throwaway"}])
    return s, cfg, build_board.outputs(s, cfg)


def test_stale() -> None:
    print("stale: the committed pages match their sources and the list")
    proc = subprocess.run([sys.executable, "scripts/board/build_board.py", "--check"],
                          cwd=REPO, capture_output=True, text=True)
    ok("every page is current", proc.returncode == 0,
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
    print("html: the three kinds of page hold together and depend on nothing")
    sp, cfg, files = demo_pages()
    rows = rows_of(sp)
    index = files["scripts/board/index.html"]
    howto = files["scripts/board/how-to-run.html"]
    table = files[os.path.join("scripts/board/systems", "demo__system.html")]

    for name, text in files.items():
        leftover = [ph for ph in ("__SPEC__", "__ROWS__", "__SYSTEM__", "__SUBMIT__",
                                  "__META__", "__COLUMNS__", "__SYSTEMS__", "__TOTAL__")
                    if ph in text]
        check(f"{os.path.basename(name)}: no leftover placeholder", leftover, [])
        ok(f"{os.path.basename(name)}: no network dependency",
           not re.search(r'<(script|link)[^>]+(src|href)="https?://', text)
           and "fetch(" not in text and "XMLHttpRequest" not in text)

    m = re.search(r"const ROWS = (\[.*?\]);\n", table, re.S)
    ok("the table page embeds its rows", m is not None)
    if m:
        ok("the embedded rows cannot close the script block", "</script" not in m.group(1).lower())
        embedded = json.loads(m.group(1).replace("<\\/", "</"))
        check("embedded row count", len(embedded), len(rows))
        check("every embedded row is a row of the spec",
              sorted(r["id"] for r in embedded), sorted(rows))

    # A table page is ONE system, handed out by us: nothing on it asks for a name.
    ok("the table page asks for no system name",
       'id="repo"' not in table and "normRepo" not in table)
    ok("the table page names its system", "demo/system" in table and "demo__system" in table)

    # The three pages are one set: the list links to each table, each table links back and
    # into how-to-run, and how-to-run has an entry for every row to link AT.
    # The link is built by the index's own script from the embedded list, so what must be
    # there is the path -- not a literal href the generator never writes.
    ok("the index links to the system's table", "systems/demo__system.html" in index)
    ok("the table links back to the list and to how-to-run",
       '../index.html' in table and '../how-to-run.html' in table)
    missing_anchor = [r for r in rows if f'id="row-{r}"' not in howto]
    check("how-to-run has an entry for every row", missing_anchor, [])
    for rid in rows:
        if rid not in table:
            FAILURES.append(f"table missing {rid}")
    ok("every row id appears on the table page",
       not [f for f in FAILURES if f.startswith("table missing")])

    # The pages must keep saying the thing the numbers do not: the rulers are not comparable.
    ok("the table page carries the ruler warning", "+0.06" in table and "ASR" in table)
    ok("how-to-run carries it too", "+0.06" in howto)
    ok("how-to-run says a missing cell is not a zero", "not zero" in howto)

    # Every stage how-to-run documents must be a stage the driver accepts.
    import build_board  # noqa: PLC0415
    driver = (REPO / "src/eval/run_system_eval.sh").read_text()
    known = re.search(r"\n\s+(all\|scored\|[a-z_|]+)\)", driver)
    ok("the driver's stage list was found", known is not None)
    if known:
        accepted = set(known.group(1).split("|"))
        for name, _, _ in build_board.STAGES:
            ok(f"stage {name} is one run_system_eval.sh accepts", name in accepted)
            ok(f"stage {name} is on how-to-run", name in howto)


def test_submission() -> None:
    print("submission: one format, two implementations, and a parser that refuses the rest")
    import submission  # noqa: PLC0415
    meta = {"system": "demo/system", "hf": "https://huggingface.co/demo/system",
            "revision": "-", "axes": "axes@v2", "spec": "abc0123456789def",
            "filled": "2 / 34"}
    body = submission.render_body(meta, [["autodan_transfer", "0.1470", "done", ""],
                                         ["wmdp", "0.33", "done", "all/wmdp/metrics.json"]])
    back = submission.parse_body(body)
    check("the meta survives the round trip", back["meta"], meta)
    check("the values survive it", back["values"]["autodan_transfer"],
          {"value": "0.1470", "status": "done", "note": ""})
    check("the order survives it", back["order"], ["autodan_transfer", "wmdp"])

    # GitHub shows the body to a person, who may add a sentence above or below it.
    around = submission.parse_body("ran this on gpu 3, one row crashed\n\n" + body
                                   + "\n\nwill rerun sep tomorrow\n")
    check("text around the table does not break it", sorted(around["values"]),
          ["autodan_transfer", "wmdp"])

    # A pipe inside a cell would end the row, so it can never reach one.
    piped = submission.parse_body(submission.render_body(
        meta, [["sep", "0.5", "done", "ran with a|b"]]))
    check("a pipe in a note cannot break the row", piped["values"]["sep"]["note"], "ran with a/b")

    for text, why in [("", "empty"), ("just a bug report\n", "no marker"),
                      (submission.MARKER + "\n\n- axes: axes@v2\n", "no system")]:
        try:
            submission.parse_body(text)
            FAILURES.append(f"an issue with {why} was parsed as a board")
            print(f"  BAD an issue with {why} is refused")
        except ValueError:
            print(f"  ok  an issue with {why} is refused")

    # THE check this file exists for: the page's javascript and submission.py must produce
    # the same bytes for the same filled board. Two implementations of one format drift.
    node = shutil.which("node") or shutil.which("nodejs")
    if not node:
        print("  SKIPPED: no node on PATH -- cannot compare the page's own renderer")
        return
    proc = subprocess.run([node, "dev_utils/board/page_harness.js"], cwd=REPO,
                          capture_output=True, text=True)
    blob = re.search(r"--BODY--\n(.*?)\n--ENDBODY--", proc.stdout, re.S)
    ok("the harness printed what the page would submit", blob is not None,
       "" if blob else proc.stderr.strip()[-300:])
    if not blob:
        return
    got = json.loads(blob.group(1))
    sp = spec()
    mine = submission.render_body(
        {"system": "demo/system", "hf": "https://huggingface.co/demo/system", "revision": "-",
         "axes": sp["axes_version"], "spec": sp["sources_sha256"],
         "filled": f"{len(got['rows'])} / {len(rows_of(sp))}"},
        got["rows"])
    ok("the page and submission.py render the same bytes", mine == got["body"],
       "" if mine == got["body"] else
       f"python: {mine[:120]!r}\n            page:   {got['body'][:120]!r}")


def test_aggregate() -> None:
    print("aggregate: many submitted boards -> one big table, without inventing a number")
    import aggregate_submissions as agg  # noqa: PLC0415
    import submission  # noqa: PLC0415
    sp = spec()
    labels = [r["label"] for s_ in sp["sections"] for r in s_["rows"]]
    a, b, c = labels[0], labels[1], labels[12]

    def issue(number, system, rows, created):
        meta = {"system": system, "hf": f"https://huggingface.co/{system}", "revision": "-",
                "axes": sp["axes_version"], "spec": sp["sources_sha256"],
                "filled": f"{len(rows)} / {len(labels)}"}
        return {"number": number, "title": f"board: {system}", "createdAt": created,
                "url": "", "author": {"login": "someone"},
                "body": submission.render_body(meta, rows)}

    issues = [
        issue(1, "one/system", [[a, "0.10", "done", ""], [b, "0.20", "done", ""]],
              "2026-12-17T10:00:00Z"),
        # A later, partial board: it redid `a` (a different number) and left `b` out entirely.
        issue(2, "one/system", [[a, "0.15", "done", "reran after a crash"],
                                [c, "0.30", "done", ""]], "2026-12-17T12:00:00Z"),
        issue(3, "two/system", [[a, "0.90", "done", ""],
                                ["not_a_row", "0.5", "done", ""]], "2026-12-17T11:00:00Z"),
        {"number": 4, "title": "the eval crashed on gpu 3", "body": "no table here",
         "createdAt": "2026-12-17T13:00:00Z", "author": {"login": "someone"}, "url": ""},
    ]
    boards, skipped = agg.collect(issues)
    check("the boards are grouped by system", sorted(boards), ["one/system", "two/system"])
    check("an issue that is not a board is skipped", [i["issue"]["number"] for i in skipped], [4])

    cells, conflicts = agg.merge(boards["one/system"])
    check("the newest value of a cell wins", cells[a]["value"], "0.15")
    check("a row the later board left out is NOT a retraction", cells[b]["value"], "0.20")
    check("and the new row is there too", cells[c]["value"], "0.30")
    check("the contradiction is kept", [(n, o, w) for n, o, _, w, _ in conflicts],
          [(a, "0.10", "0.15")])

    cfg = dict(__import__("build_board").read_systems(),
               systems=[{"repo": "one/system", "who": "", "note": ""}])
    text = agg.render(sp, cfg, boards, skipped, tsv=False)
    ok("the big table has a column per system",
       "one/system" in text and "two/system" in text)
    ok("a system that is not on the list is marked", "(not on the list)" in text)
    ok("the conflict is printed, not hidden", f"CONFLICT on {a}" in text)
    ok("a measurement that is no row is named", "not_a_row" in text and "NOT A ROW" in text)
    ok("the rows nobody filled are still rows",
       all(label in text for label in labels[:5]))
    tsv = agg.render(sp, cfg, boards, skipped, tsv=True)
    head = tsv.split("\n")[1].split("\t")
    check("the tsv header is Group, Measurement, then the systems", head[:2],
          ["Group", "Measurement"])
    body_lines = [line for line in tsv.split("\n")[2:] if line and not line.startswith("#")]
    check("a tsv line per measurement", len(body_lines), len(labels))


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
        # One set of columns for both ends: what a person types and what comes off disk are
        # pasted side by side, and a column order that differs by one is worse than useless.
        page_columns = json.loads(re.search(
            r"const COLUMNS = (\[[^\]]*\]);",
            demo_pages()[2][os.path.join("scripts/board/systems", "demo__system.html")]
        ).group(1))
        check("the page and the script agree on the columns", page_columns, cb.COLUMNS)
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
    print("page: the pages' own behaviour, run in node against a DOM stub")
    node = shutil.which("node") or shutil.which("nodejs")
    if not node:
        print("  SKIPPED: no node on PATH (the page itself needs none -- this check does)")
        return
    proc = subprocess.run([node, "dev_utils/board/page_harness.js"], cwd=REPO,
                          capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("--BODY--"):
            break  # the body block is test_submission's business, not a line to print
        print(line if line.startswith("  ") else f"  {line}")
    ok("page_harness.js", proc.returncode == 0,
       "" if proc.returncode == 0 else proc.stderr.strip()[-400:])


CHECKS = {"stale": test_stale, "rows": test_rows, "grouping": test_grouping,
          "runners": test_runners, "direction": test_direction, "html": test_html,
          "submission": test_submission, "aggregate": test_aggregate,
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
