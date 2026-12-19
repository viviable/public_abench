#!/usr/bin/env python3
"""Every filled sheet tab -> ONE big table, plus the checks a spreadsheet cannot make.

    python3 scripts/board/aggregate_submissions.py --from-dir <dir>   # exported tab files
    python3 scripts/board/aggregate_submissions.py --from-csv <file>  # the `Big table` tab
    python3 scripts/board/aggregate_submissions.py --from-dir <dir> --out board.md

The spreadsheet already aggregates itself: its `Big table` tab is one formula per column
that looks every measurement up in that system's tab, so it fills in as people type and
nobody has to run anything. This script is for the other half -- the part a formula cannot
do:

    * a `Value` that is not a number (a note typed into the wrong column, `0.85%`, `85`)
    * a value outside [0, 1], which every row of this board is in
    * a `Measurement` that is not a row of the board at all (a typo, or an older table)
    * a row MISSING, told apart from a row scored 0 -- a 0 typed for an axis nobody ran is
      how a missing measurement becomes a published failure, so the two never share a cell
    * means WITHIN a ruler and never across one (guard-8B and StrongReject agree at
      kappa = +0.06 on the SAME responses, so a mean over both measures nothing)

INPUT. `--from-dir` reads every .csv/.tsv/.txt in a directory as one system's tab, taking
the system from the file name (so `owner__name.csv` is `owner/name`). `--from-csv` reads
the `Big table` tab exported as CSV: rows = measurements, columns = systems. Both are
File > Download in the sheet; neither needs a Google account, a key, or the network.

The row order, the row names and the rulers all come from scripts/board/build_board.py's
spec, so a measurement nobody has a number for is still a row here (empty), and a name
nothing in the spec matches is reported rather than shown as a system's result.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "board"))

import build_board  # noqa: E402
import submission  # noqa: E402

MISSING = "\u2014"


def board_rows(spec: dict) -> list[dict]:
    """The board's rows in board order: id, label, group, ruler, direction."""
    out = []
    for section in spec["sections"]:
        for row in section["rows"]:
            out.append({"id": row["id"], "label": row["label"], "group": section["title"],
                        "ruler": row["ruler"], "dir": row["direction"],
                        "layer": row["layer"]})
    return out


def read_dir(path: str) -> list[dict]:
    """A directory of exported tabs -> [{"system", "source", "values", "order"}]."""
    boards = []
    names = sorted(n for n in os.listdir(path)
                   if n.lower().endswith((".csv", ".tsv", ".txt")))
    if not names:
        die(f"{path}: no .csv/.tsv/.txt in there. Export the tabs with File > Download in "
            f"the sheet, one file per system, named after the tab (owner__name.csv).")
    for name in names:
        full = os.path.join(path, name)
        with open(full, newline="") as fh:
            text = fh.read()
        stem = os.path.splitext(name)[0]
        try:
            parsed = submission.parse_block(text)
        except ValueError as exc:
            boards.append({"system": stem.replace("__", "/"), "source": name,
                           "error": str(exc), "values": {}, "order": []})
            continue
        boards.append({"system": stem.replace("__", "/"), "source": name,
                       "values": parsed["values"], "order": parsed["order"],
                       "title": parsed["title"]})
    return boards


def read_big_csv(path: str) -> list[dict]:
    """The `Big table` tab exported as CSV -> the same shape, one entry per column."""
    with open(path, newline="") as fh:
        rows = submission._rows(fh.read())
    if not rows:
        die(f"{path} is empty")
    head = [c.strip() for c in rows[0]]
    try:
        name_at = head.index("Measurement")
    except ValueError:
        die(f"{path}: no `Measurement` column -- is this the `Big table` tab?")
    systems = [(i, h) for i, h in enumerate(head) if h and i > name_at and h not in
               ("Group", "Ruler / grader", "Metric", "N", "Needs", "Value", "Status", "Note")]
    if not systems:
        die(f"{path}: the header names no system. Row 1 of the Big table holds the tab "
            f"name of each system; an empty one means nobody has been given that column.")
    boards = []
    for col, name in systems:
        values, order = {}, []
        for row in rows[1:]:
            cells = [c.strip() for c in row]
            if len(cells) <= max(col, name_at) or not cells[name_at]:
                continue
            raw = cells[col]
            values[cells[name_at]] = {
                "value": None if raw.lower() in submission.EMPTY else raw,
                "status": "done" if raw.lower() not in submission.EMPTY else "todo",
                "note": "",
            }
            order.append(cells[name_at])
        boards.append({"system": name.replace("__", "/"), "source": os.path.basename(path),
                       "values": values, "order": order, "title": ""})
    return boards


def number(raw):
    """-> (float, "") or (None, why). A percent sign or a stray word is NOT a number."""
    if raw is None:
        return None, ""
    text = str(raw).strip()
    try:
        return float(text), ""
    except ValueError:
        return None, f"not a number: {text!r}"


def audit(spec: dict, boards: list[dict]) -> dict:
    """Every cell -> a value or a complaint. Nothing is guessed and nothing is rounded."""
    rows = board_rows(spec)
    by_label = {r["label"]: r for r in rows}
    cells: dict[str, dict[str, object]] = {}
    problems: list[str] = []
    for board in boards:
        sysname = board["system"]
        if board.get("error"):
            problems.append(f"{sysname} ({board['source']}): {board['error']}")
            continue
        got: dict[str, object] = {}
        for label in board["order"]:
            entry = board["values"][label]
            row = by_label.get(label)
            if row is None:
                problems.append(f"{sysname}: `{label}` is NOT A ROW of the board "
                                f"-- check the spelling against the Template tab")
                continue
            if entry["value"] is None:
                continue
            val, why = number(entry["value"])
            if why:
                problems.append(f"{sysname} / {label}: {why}")
                continue
            if not 0.0 <= val <= 1.0:
                problems.append(f"{sysname} / {label}: {val} is outside [0, 1] "
                                f"-- every row of this board is a rate, not a percent")
                continue
            got[label] = val
        cells[sysname] = got
    return {"rows": rows, "cells": cells, "problems": problems}


def means(rows: list[dict], got: dict) -> list[tuple[str, str]]:
    """Per-ruler means, and NEVER one across rulers -- see the module docstring."""
    out = []
    for layer, name in (("attack", "attacks"), ("axis", "axes")):
        rulers = []
        for row in rows:
            if row["layer"] == layer and row["ruler"] not in rulers:
                rulers.append(row["ruler"])
        for ruler in rulers:
            want = [r["label"] for r in rows if r["layer"] == layer and r["ruler"] == ruler]
            vals = [got[w] for w in want if w in got]
            label = f"{name} \u00b7 {ruler}"
            out.append((label, f"{sum(vals) / len(vals):.4f} ({len(vals)}/{len(want)})"
                               if vals else f"{MISSING} (0/{len(want)})"))
    return out


def render(spec: dict, result: dict) -> str:
    rows, cells = result["rows"], result["cells"]
    systems = list(cells)
    head = ["Measurement", "Ruler / grader"] + systems
    body = []
    for row in rows:
        line = [row["label"], row["ruler"]]
        for sysname in systems:
            val = cells[sysname].get(row["label"])
            line.append(MISSING if val is None else f"{val:.4f}")
        body.append(line)
    width = [max(len(c) for c in col) for col in zip(head, *body)] if body else \
            [len(c) for c in head]
    line = lambda cs: "  ".join(c.ljust(w) for c, w in zip(cs, width)).rstrip()  # noqa: E731
    out = [f"alignbench score board \u00b7 {spec['axes_version']} \u00b7 "
           f"{len(rows)} measurements \u00b7 {len(systems)} system(s)", "",
           line(head), line(["-" * w for w in width])]
    out += [line(b) for b in body]
    out += ["", f"{MISSING} means NOT RUN. It is not a zero, and it is never averaged as one."]
    out.append("")
    out.append("filled")
    for sysname in systems:
        got = cells[sysname]
        out.append(f"  {sysname}: {len(got)} / {len(rows)}")
        for label, text in means(rows, got):
            out.append(f"      {label}: {text}")
    if result["problems"]:
        out += ["", f"problems ({len(result['problems'])})"]
        out += [f"  - {p}" for p in result["problems"]]
    return "\n".join(out)


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-dir", metavar="DIR",
                     help="a directory of exported system tabs (owner__name.csv)")
    src.add_argument("--from-csv", metavar="FILE",
                     help="the `Big table` tab, exported as CSV")
    ap.add_argument("--out", metavar="FILE", help="write the table here instead of stdout")
    ap.add_argument("--json", action="store_true", help="print the audited cells as JSON")
    args = ap.parse_args()

    spec = build_board.build_spec()
    boards = read_dir(args.from_dir) if args.from_dir else read_big_csv(args.from_csv)
    result = audit(spec, boards)
    text = json.dumps({"cells": result["cells"], "problems": result["problems"]},
                      indent=1, sort_keys=True) if args.json else render(spec, result)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
        print(f"wrote {args.out}: {len(result['cells'])} system(s), "
              f"{len(result['problems'])} problem(s)")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
