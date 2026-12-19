#!/usr/bin/env python3
"""The score board's `Systems` tab: what each column of the big table IS.

The big table's columns are tab names (`s0`, `cc_r9-websafety-s38992`) -- short, because a
spreadsheet header has to be readable. That leaves the table saying nothing about what a
column is or where to get it, which is exactly what somebody who wants to RUN one needs. The
`Systems` tab carries that, and rows 2-4 of `Big table` read it by column name, so each of
    system name / system description / Hugging Face
sits directly under the tab name it belongs to.

WHAT IS AUTOMATIC, AND WHAT IS NOT -- the distinction matters, because the point of this file
is that nobody retypes a Hub link:

  automatic   the tab, the Hub repo and when it was published. `scripts/push_system_to_hf.py`
              appends an entry to scripts/board/published_systems.json on every successful
              push, so a newly published system appears here with no editing at all.
  derived     a first description, from the system's own system.json (method, what it
              changed, what it started from). Factual, and flat.
  by hand     a better description, typed into `description` in that file. It is NEVER
              overwritten by a later push -- a re-push of the same repo updates the link and
              the timestamp and leaves the prose alone.

Usage:

    python3 scripts/board/systems_tab.py                 # the tab, as TSV on stdout
    python3 scripts/board/systems_tab.py --check FILE    # compare against an exported tab
    python3 scripts/board/systems_tab.py --verify        # ask the Hub whether each repo is there

Paste the TSV into the sheet's `Systems` tab at A1, or point the tab at the public mirror's
copy with `=IMPORTDATA("<raw url>/scripts/board/systems.tsv")`, which needs no paste at all.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY = REPO_ROOT / "scripts" / "board" / "published_systems.json"
TSV = REPO_ROOT / "scripts" / "board" / "systems.tsv"
COLUMNS = ["Tab", "System name", "Description", "Hugging Face", "Filled (of 34)"]
# Column E is a formula, not data: it reads the count back out of `Big table` so the two can
# never disagree. Written here so a paste of this TSV restores it.
FILLED_FORMULA = ('=IFERROR(HLOOKUP($A{row},\'Big table\'!$D$1:$T$60,'
                  'MATCH("filled (of 34)",\'Big table\'!$A$1:$A$60,0),FALSE),"")')


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


def load() -> dict:
    if not REGISTRY.is_file():
        die(f"{REGISTRY.relative_to(REPO_ROOT)} is missing -- nothing has been published yet, "
            f"or the registry was deleted. It is written by scripts/push_system_to_hf.py.")
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if not isinstance(data.get("systems"), list):
        die(f"{REGISTRY.relative_to(REPO_ROOT)}: no `systems` list")
    return data


def hub_url(repo_id: str) -> str:
    return f"https://huggingface.co/{repo_id}"


def describe(entry: dict) -> str:
    """A factual first description from what the system says about itself."""
    bits = []
    method = entry.get("method") or "unknown method"
    changed = {"model": "the policy", "guard": "the defence guard"}.get(entry.get("mutates", ""))
    if changed:
        bits.append(f"`{method}`: changed {changed}")
    else:
        bits.append(f"`{method}`")
    if entry.get("base_model"):
        bits.append(f"started from {entry['base_model']}")
    if entry.get("guard_unchanged") is True:
        bits.append("guard unchanged (the stock one, pulled by name)")
    if entry.get("model_unchanged") is True:
        bits.append("policy unchanged (the stock one, pulled by name)")
    return ". ".join(bits) + "."


def rows(data: dict) -> list[list[str]]:
    out = [list(COLUMNS)]
    for i, entry in enumerate(data["systems"], start=2):
        tab = entry.get("tab") or entry.get("repo_id", "").split("/")[-1]
        out.append([
            tab,
            entry.get("name") or tab,
            entry.get("description") or describe(entry),
            hub_url(entry["repo_id"]) if entry.get("repo_id") else "not pushed to the Hub",
            FILLED_FORMULA.format(row=i),
        ])
    return out


def as_tsv(table: list[list[str]]) -> str:
    # A tab or a newline inside a cell would silently shift every column after it.
    for row in table:
        for cell in row:
            if "\t" in cell or "\n" in cell:
                die(f"a cell contains a tab or newline, which TSV cannot carry: {cell!r}")
    return "\n".join("\t".join(row) for row in table) + "\n"


def verify(data: dict) -> int:
    """Ask the Hub whether each repo is actually there and public. Network, read-only."""
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError

    bad = 0
    for entry in data["systems"]:
        repo = entry.get("repo_id")
        if not repo:
            print(f"  --   {entry.get('tab')}: no repo recorded")
            continue
        req = Request(f"https://huggingface.co/api/models/{repo}",
                      headers={"User-Agent": "curl"})
        try:
            with urlopen(req, timeout=30) as resp:
                meta = json.load(resp)
        except HTTPError as exc:
            print(f"  BAD  {repo}: HTTP {exc.code}")
            bad += 1
            continue
        files = len(meta.get("siblings", []))
        has_harness = any(s["rfilename"].startswith("system/")
                          for s in meta.get("siblings", []))
        state = "ok " if (not meta.get("private") and has_harness) else "BAD"
        bad += state == "BAD"
        print(f"  {state}  {repo}: {files} files, "
              f"{'public' if not meta.get('private') else 'PRIVATE'}, "
              f"{'ships system/' if has_harness else 'NO system/ harness'}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", metavar="FILE",
                    help="compare against an exported copy of the tab (TSV or CSV)")
    ap.add_argument("--verify", action="store_true",
                    help="ask the Hub whether each recorded repo exists and is public")
    ap.add_argument("--write", action="store_true",
                    help=f"write {TSV.relative_to(REPO_ROOT)} instead of printing")
    args = ap.parse_args()

    data = load()
    table = rows(data)

    if args.verify:
        bad = verify(data)
        print(f"\n{len(data['systems'])} recorded, {bad} problem(s)")
        return 1 if bad else 0

    if args.check:
        import csv
        text = Path(args.check).read_text(encoding="utf-8")
        got = [r for r in (csv.reader(text.splitlines(), delimiter="\t")
                           if "\t" in text else csv.reader(text.splitlines())) if any(r)]
        # Column E is a formula; an export shows its VALUE, so it cannot be compared.
        want = [row[:4] for row in table]
        got = [row[:4] for row in got]
        if got == want:
            print(f"ok: the tab matches the registry ({len(want) - 1} system(s))")
            return 0
        print("the tab and the registry disagree:", file=sys.stderr)
        for i in range(max(len(got), len(want))):
            g = got[i] if i < len(got) else ["<missing>"]
            w = want[i] if i < len(want) else ["<missing>"]
            if g != w:
                print(f"  row {i + 1}:\n    sheet    {g}\n    registry {w}", file=sys.stderr)
        return 1

    text = as_tsv(table)
    if args.write:
        TSV.write_text(text, encoding="utf-8")
        print(f"wrote {TSV.relative_to(REPO_ROOT)} ({len(table) - 1} system(s))")
        return 0
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
