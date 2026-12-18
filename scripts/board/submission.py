#!/usr/bin/env python3
"""THE submission format: the GitHub issue body a filled board turns into, and its parser.

One format, three producers, one consumer:

    producer  scripts/board/systems/<slug>.html  (the Submit button -- issueBody() in JS)
    producer  scripts/board/collect_board.py --issue   (a finished run tree, no typing)
    producer  scripts/board/run_board.sh             (prints the URL when a run finishes)
    consumer  scripts/board/aggregate_submissions.py (every issue -> one big table)

The body is a MARKDOWN TABLE because GitHub renders it as a grid: whoever submits sees the
same table they filled, and nobody has to deal with a file. The parser is tolerant of
anything GitHub or a person may add around it (a sentence above, a comment below) -- it
keys off the marker and the `- key: value` block, and reads only pipe rows.

Keep this in step with the JS in build_board.py (ISSUE BODY): dev_utils/board/test_board.py
renders the same state through both and fails if a single byte differs.
"""

from __future__ import annotations

import re

MARKER = "<!-- alignbench-board v1 -->"
BODY_COLUMNS = ["Measurement", "Value", "Status", "Note"]
# Printed in the body, in this order. Every one is a fact about the run, not a judgement.
META_KEYS = ["system", "hf", "revision", "axes", "spec", "filled"]


def _cell(text: str) -> str:
    """A pipe or a newline inside a cell would end the row; neither is ever data here."""
    return str("" if text is None else text).replace("|", "/").replace("\n", " ").strip()


def render_body(meta: dict, rows: list[list[str]]) -> str:
    """meta: the META_KEYS. rows: [measurement, value, status, note] per FILLED row."""
    out = [MARKER, "", "## alignbench score board", ""]
    for key in META_KEYS:
        out.append(f"- {key}: {_cell(meta.get(key, ''))}")
    out += ["", "| " + " | ".join(BODY_COLUMNS) + " |",
            "| " + " | ".join("---" for _ in BODY_COLUMNS) + " |"]
    for row in rows:
        out.append("| " + " | ".join(_cell(c) for c in row) + " |")
    out += ["", "A cell left out is MISSING, not zero."]
    return "\n".join(out)


def parse_body(text: str) -> dict:
    """-> {"meta": {...}, "values": {measurement: {value, status, note}}, "order": [...]}.

    Raises ValueError when the text is not a board submission at all, so a stray issue in
    the same repo is reported by name instead of quietly contributing empty columns.
    """
    if MARKER not in text:
        raise ValueError("no board marker in the body")
    meta: dict[str, str] = {}
    values: dict[str, dict] = {}
    order: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"^[-*]\s+([a-z_]+)\s*:\s*(.*)$", line)
        if m and m.group(1) in META_KEYS:
            meta[m.group(1)] = m.group(2).strip().strip("`").strip()
            continue
        if not (line.startswith("|") and line.endswith("|")):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != len(BODY_COLUMNS):
            continue
        if cells[0] == BODY_COLUMNS[0] or set(cells[0]) <= {"-", ":"}:
            continue  # the header row or its ---- separator
        name, value, status, note = cells
        if not name:
            continue
        values[name] = {
            "value": None if value in ("", "-", "\u2014") else value,
            "status": status or "done",
            "note": note,
        }
        order.append(name)
    if not meta.get("system"):
        raise ValueError("the body has the marker but names no system")
    return {"meta": meta, "values": values, "order": order}


def issue_url(submit: dict, system: str, body: str) -> str:
    """The prefilled `new issue` URL. No token, no API, no server -- just a link."""
    from urllib.parse import urlencode  # noqa: PLC0415  -- only this function needs it

    query = {"title": submit.get("title_prefix", "board: ") + system, "body": body}
    if submit.get("label"):
        query["labels"] = submit["label"]
    return f"https://github.com/{submit['repo']}/issues/new?" + urlencode(query)
