#!/usr/bin/env python3
"""THE submission format: the block of cells a filled board is, in the Google Sheet.

There is no submit step and no submission file. The form IS a tab of one spreadsheet
(`sheet` in scripts/board/systems.json), named after the system, so typing a number into it
is the whole act of submitting -- and the `Big table` tab of the same spreadsheet reads
every system tab live, which is the whole act of aggregating.

This module is what keeps the three producers of that block identical:

    producer  scripts/board/systems/<slug>.html   (Copy the table / Submit -- tableTSV() in JS)
    producer  scripts/board/collect_board.py      (a finished run tree, nothing typed)
    producer  scripts/board/run_board.sh          (prints it when a run finishes)
    consumer  scripts/board/aggregate_submissions.py (the tabs -> one table, off-line)

The block is TAB-SEPARATED because that is what a spreadsheet pastes as columns, and it
carries a title line above the header because the tab should say which system and which
axis set it belongs to even after someone copies it somewhere else. The Big table looks
rows up BY MEASUREMENT NAME, never by position, so that title line (and any blank line, or
a reordering) does not move a single number.

Keep this in step with the JS in build_board.py (THE TABLE): dev_utils/board/test_board.py
renders the same state through both and fails if a single byte differs.
"""

from __future__ import annotations

import csv
import io

# The 9 columns of THE table, in this order, everywhere -- the page, this module, the sheet
# tabs, collect_board.py. A number read off disk and a number someone typed must look alike
# wherever they are pasted.
COLUMNS = ["Group", "Measurement", "Metric", "Ruler / grader", "N", "Needs",
           "Value", "Status", "Note"]
NAME_COL = COLUMNS.index("Measurement")
VALUE_COL = COLUMNS.index("Value")
STATUS_COL = COLUMNS.index("Status")
NOTE_COL = COLUMNS.index("Note")

# What an empty `Value` may look like once a person has typed in it. Anything here means NOT
# RUN, and is never read as a number: a 0 standing in for a row nobody ran is exactly how a
# missing measurement becomes a published failure.
EMPTY = {"", "-", "\u2014", "n/a", "na", "none", "null", "todo", "?"}


def tab_name(repo: str) -> str:
    """The sheet tab a system's board lives in. `/` is not allowed in a tab name."""
    return repo.replace("/", "__")


def _cell(text) -> str:
    """A tab or a newline inside a cell would end the column or the row; neither is data."""
    return str("" if text is None else text).replace("\t", " ").replace("\n", " ")


def title(system: str, revision: str, axes: str) -> str:
    return "  ".join(x for x in ["alignbench score board",
                                 system or "<no system named>",
                                 ("@" + revision) if revision else "", axes] if x)


def render_block(system: str, revision: str, axes: str, rows: list[list[str]]) -> str:
    """rows: every row of the table in board order, 9 cells each (see COLUMNS).

    EVERY row is written, filled or not, because the tab is a form: a row left out is a row
    whoever runs it cannot see they still owe.
    """
    out = [title(system, revision, axes), "\t".join(COLUMNS)]
    for row in rows:
        if len(row) != len(COLUMNS):
            raise ValueError(f"a board row has {len(row)} cells, not {len(COLUMNS)}: {row!r}")
        out.append("\t".join(_cell(c) for c in row))
    return "\n".join(out)


def parse_block(text: str) -> dict:
    """A filled tab (TSV or CSV, however it was exported) -> what it says.

    -> {"title": str, "values": {measurement: {value, status, note}}, "order": [...]}.

    Tolerant on purpose, because this reads what a person left behind: the title line, blank
    lines, extra columns to the right, and rows in any order are all fine. Intolerant about
    one thing -- a `Value` that is not a number is kept as the string it is and flagged by
    the caller, never coerced to 0.

    Raises ValueError when the text has no header row at all, so a tab somebody emptied is
    reported by name instead of quietly contributing an all-missing column.
    """
    rows = _rows(text)
    head = None
    for i, row in enumerate(rows):
        cells = [c.strip() for c in row]
        if cells[:2] == COLUMNS[:2] or (len(cells) > NAME_COL
                                        and cells[NAME_COL] == COLUMNS[NAME_COL]):
            head = i
            break
    if head is None:
        raise ValueError("no board header row (expected a row starting `Group`, `Measurement`)")
    first = rows[0][0].strip() if rows and rows[0] else ""
    values: dict[str, dict] = {}
    order: list[str] = []
    for row in rows[head + 1:]:
        cells = [c.strip() for c in row] + [""] * len(COLUMNS)
        name = cells[NAME_COL]
        if not name or name == COLUMNS[NAME_COL]:
            continue
        raw = cells[VALUE_COL]
        values[name] = {
            "value": None if raw.lower() in EMPTY else raw,
            "status": cells[STATUS_COL] or ("todo" if raw.lower() in EMPTY else "done"),
            "note": cells[NOTE_COL],
        }
        order.append(name)
    return {"title": first if first.startswith("alignbench") else "",
            "values": values, "order": order}


def _rows(text: str) -> list[list[str]]:
    """Split as TSV when there are tabs, else as CSV -- a sheet exports either way."""
    if "\t" in text:
        return [line.split("\t") for line in text.splitlines() if line.strip()]
    return [row for row in csv.reader(io.StringIO(text)) if any(c.strip() for c in row)]


def sheet_url(sheet: dict, gid=None) -> str:
    """The spreadsheet, at a system's own tab when its gid is known."""
    url = sheet.get("url") or ("https://docs.google.com/spreadsheets/d/"
                               + sheet.get("id", "") + "/edit")
    return f"{url}#gid={gid}" if gid not in (None, "") else url
