#!/usr/bin/env python3
"""Every submitted board -> ONE big table.

    python3 scripts/board/aggregate_submissions.py                  # read the issues, print it
    python3 scripts/board/aggregate_submissions.py --out big.tsv    # ... and write it
    python3 scripts/board/aggregate_submissions.py --from-dir DIR   # parse saved bodies instead
    python3 scripts/board/aggregate_submissions.py --from-json FILE # parse `gh ... --json` output

A collaborator presses Submit on their system's page, which opens a prefilled GitHub issue in
the repo named by scripts/board/systems.json (`submit.repo`). This reads those issues back:
one column per system, one row per measurement, in the board's own order.

    rows      scripts/board/build_board.py's spec -- so a row nobody has filled anywhere is
              still a row, printed empty rather than silently absent
    parsing   scripts/board/submission.py::parse_body -- the same format the page writes
    fetching  the `gh` CLI (gh issue list). No token handling of our own; with no gh
              installed, pass --from-dir or --from-json instead.

Rules it does not break:
  * An empty cell is MISSING, not zero. Nothing here fills a gap with a number.
  * Two submissions for one system: the LATEST wins, and every cell the earlier one
    disagreed about is listed under the table rather than quietly dropped.
  * An issue whose body is not a board (someone filed a bug in the same repo) is counted and
    named, never parsed into empty columns.
  * A measurement no row of the board has is reported by name -- the page and this script
    cannot drift apart in silence.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "board"))

import submission  # noqa: E402  -- the format, owned in one file


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(2)


def fetch_gh(repo: str, label: str, limit: int) -> list[dict]:
    if not shutil.which("gh"):
        die("the `gh` CLI is not installed, so the issues cannot be read here.\n"
            "  install it (https://cli.github.com) and `gh auth login`, or save the issues\n"
            "  elsewhere and pass them in:\n"
            f"    gh issue list -R {repo} --state all --limit {limit} \\\n"
            "        --json number,title,body,author,createdAt,url > issues.json\n"
            "    python3 scripts/board/aggregate_submissions.py --from-json issues.json")
    cmd = ["gh", "issue", "list", "-R", repo, "--state", "all", "--limit", str(limit),
           "--json", "number,title,body,author,createdAt,url"]
    if label:
        cmd += ["--label", label]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        die(f"`{' '.join(cmd)}` failed:\n{done.stderr.strip()}")
    return json.loads(done.stdout or "[]")


def fetch_dir(path: str) -> list[dict]:
    """Saved issue bodies, one per file -- for a machine with no gh, and for the tests."""
    issues = []
    for name in sorted(os.listdir(path)):
        if not name.endswith((".md", ".txt")):
            continue
        with open(os.path.join(path, name)) as fh:
            issues.append({"number": name, "title": name, "body": fh.read(),
                           "author": {"login": ""}, "createdAt": "", "url": name})
    return issues


def collect(issues: list[dict]) -> tuple[dict, list[dict]]:
    """-> {system: [submission, ...] newest last}, [issues that are not boards]."""
    boards: dict[str, list[dict]] = {}
    skipped = []
    for issue in issues:
        try:
            parsed = submission.parse_body(issue.get("body") or "")
        except ValueError as exc:
            skipped.append({"issue": issue, "why": str(exc)})
            continue
        parsed["issue"] = issue
        boards.setdefault(parsed["meta"]["system"], []).append(parsed)
    for subs in boards.values():
        subs.sort(key=lambda s: (s["issue"].get("createdAt") or "",
                                 str(s["issue"].get("number") or "")))
    return boards, skipped


def merge(subs: list[dict]) -> tuple[dict, list[tuple]]:
    """Per CELL, the newest non-empty value wins -- and every value it replaced is kept.

    Merging per cell rather than per submission is what makes a second submission safe: a
    collaborator who reran two rows can submit just those two without wiping the rest, and a
    row the later board simply left out is not a retraction. A later value that CONTRADICTS
    an earlier one is a different thing, and comes out as a conflict rather than silently.
    """
    merged: dict[str, dict] = {}
    conflicts: list[tuple] = []
    for sub in subs:
        number = sub["issue"].get("number")
        for name, got in sub["values"].items():
            if got["value"] is None:
                continue
            was = merged.get(name)
            if was and was["value"] != got["value"]:
                conflicts.append((name, was["value"], was["issue"], got["value"], number))
            merged[name] = {"value": got["value"], "issue": number,
                            "status": got["status"], "note": got["note"]}
    return merged, conflicts


def render(spec: dict, cfg: dict, boards: dict, skipped: list[dict], tsv: bool) -> str:
    rows = [(s["title"], r) for s in spec["sections"] for r in s["rows"]]
    labels = {r["label"] for _, r in rows}

    listed = [e["repo"] for e in cfg.get("systems", [])]
    systems = listed + sorted(s for s in boards if s not in listed)
    merged = {s: merge(boards.get(s) or []) for s in systems}
    header = ["Group", "Measurement"] + [s + ("" if s in listed else " (not on the list)")
                                         for s in systems]

    table = []
    for group, row in rows:
        line = [group, row["label"]]
        for system in systems:
            got = merged[system][0].get(row["label"])
            line.append(got["value"] if got else "")
        table.append(line)

    notes = []
    for system in systems:
        subs = boards.get(system) or []
        if not subs:
            notes.append(f"{system}: nothing submitted yet")
            continue
        cells, conflicts = merged[system]
        last = subs[-1]["issue"]
        who = (last.get("author") or {}).get("login") or "?"
        known = [n for n in cells if n in labels]
        notes.append(
            f"{system}: {len(known)} of {len(rows)} cells filled, from {len(subs)} "
            f"submission(s), latest #{last.get('number')} by {who} {last.get('createdAt') or ''}"
            f" -- axes {subs[-1]['meta'].get('axes', '?')}, spec "
            f"{subs[-1]['meta'].get('spec', '?')}"
            + (f", revision {subs[-1]['meta']['revision']}"
               if subs[-1]["meta"].get("revision", "-") not in ("-", "") else ""))
        if len(subs) > 1:
            notes.append("    merged per cell: the newest non-empty value wins, and a row a "
                         "later board left out is not a retraction")
        for name, old, old_issue, new, new_issue in conflicts:
            notes.append(f"    CONFLICT on {name}: #{old_issue} says {old}, #{new_issue} "
                         f"says {new} -- {new} is in the table above")
        unknown = sorted(n for n in cells if n not in labels)
        if unknown:
            notes.append(f"    NOT A ROW of the board, so left out of the table: "
                         f"{', '.join(unknown)} -- regenerate the pages (python3 "
                         f"scripts/board/build_board.py) or fix the submission")
    for item in skipped:
        notes.append(f"skipped #{item['issue'].get('number')} "
                     f"({item['issue'].get('title', '')!r}): {item['why']}")

    submitted = sum(1 for s in systems if boards.get(s))
    title = (f"alignbench \u2014 every submitted board  "
             f"{spec['axes_version']}  spec {spec['sources_sha256']}  "
             f"{submitted} system(s) submitted of {len(listed)} listed")
    if tsv:
        body = "\n".join(["\t".join(header)]
                         + ["\t".join(str(c).replace("\t", " ") for c in r) for r in table])
        return "\n".join([title, body, ""] + ["# " + n for n in notes])
    width = [max(len(str(c)) for c in col) for col in zip(header, *table)] if table else []
    line = lambda cells: "  ".join(str(c).ljust(w) for c, w in zip(cells, width)).rstrip()  # noqa: E731
    return "\n".join([title, "", line(header), line(["-" * w for w in width])]
                     + [line(r) for r in table] + [""] + notes)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=None,
                    help="the GitHub repo to read (default: systems.json's submit.repo)")
    ap.add_argument("--label", default=None,
                    help="only issues with this label. Off by default: GitHub drops a label "
                         "the repo does not have from a prefilled URL, so a submission can "
                         "arrive unlabelled -- the body's own marker is what identifies it.")
    ap.add_argument("--limit", type=int, default=200, help="how many issues to read (200)")
    ap.add_argument("--from-dir", default=None, help="parse saved issue bodies in DIR instead")
    ap.add_argument("--from-json", default=None, help="parse `gh issue list --json ...` output")
    ap.add_argument("--out", default=None, help="also write it, tab-separated, to this file")
    args = ap.parse_args()

    import build_board  # noqa: PLC0415  -- the rows are its spec's, never a copy here

    spec = build_board.build_spec()
    cfg = build_board.read_systems()

    if args.from_dir:
        issues = fetch_dir(args.from_dir)
    elif args.from_json:
        with open(args.from_json) as fh:
            issues = json.load(fh)
    else:
        issues = fetch_gh(args.repo or cfg["submit"]["repo"], args.label or "", args.limit)

    boards, skipped = collect(issues)
    print(render(spec, cfg, boards, skipped, tsv=False))
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(render(spec, cfg, boards, skipped, tsv=True) + "\n")
        print(f"\nwrote {args.out}")
    if not boards:
        print("\nno board submitted yet", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
