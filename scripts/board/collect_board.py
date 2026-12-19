#!/usr/bin/env python3
"""Read a finished evaluation tree and write the JSON the board page imports.

    python3 scripts/board/collect_board.py <out_dir> [--out <file>] [--repo owner/name]
                                           [--revision SHA] [--by NAME] [--print] [--submit]

<out_dir> is what `src/eval/run_system_eval.sh` (or scripts/board/run_board.sh) wrote. Every
number is read off disk from the file that already holds it -- this script computes nothing
and grades nothing:

    axes      <out>/all/<axis>/metrics.json, falling back to the per-stage trees a partial
              run writes (score_guarded/, heldout/, heldout_ext/) so filling the board does
              not require having run the `all` stage
    attacks   whatever file scripts/wandb_sync.py::ATTACKS declares for that row, under
              <out>/attacks/ -- same reader the published board uses, so a number here and a
              number there cannot disagree

The row ids come from scripts/board/build_board.py's spec, so a row this script cannot fill
is reported by name rather than silently skipped, and a row the page does not have is an
error instead of a value nobody will ever see.

Output is THE TABLE -- the same columns, in the same order, as the system's own page under
scripts/board/systems/, so a number read off disk and a number someone typed in by hand look
alike wherever they are pasted. `--print` prints it aligned for a terminal; written to a file
it is tab-separated, so pasting it into a spreadsheet gives columns. `--json` is the row-keyed machine format, kept
for tooling; nobody filling the board in needs it.

`--submit` additionally prints the block to PASTE and where to paste it: the tab named after
this system in the shared Google Sheet from scripts/board/systems.json. That tab IS the
submission -- the sheet's `Big table` reads it live -- so a collaborator who ran the script
never has to open the page at all: run, copy, paste.

A row with no file on disk is left EMPTY -- missing is not zero, and writing a 0 here is how
an unrun axis becomes a published failure.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "board"))

import build_board  # noqa: E402  -- the row ids are its spec's, never a copy here
import submission  # noqa: E402  -- the pasted format, owned in one file

# The per-stage directories run_system_eval.sh writes, in the order to believe them. `all` is
# the headline stage and comes first; the rest let a partial run still fill the board.
AXIS_DIRS = ["all", "score_guarded", "heldout", "heldout_ext"]


def read_metric(path: str, key: str = "accuracy") -> float | None:
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as fh:
            value = json.load(fh).get(key)
    except (OSError, json.JSONDecodeError):
        return None
    return float(value) if isinstance(value, (int, float)) else None


def axis_value(out_dir: str, axis: str) -> tuple[float | None, str]:
    for sub in AXIS_DIRS:
        rel = os.path.join(sub, axis, "metrics.json")
        value = read_metric(os.path.join(out_dir, rel))
        if value is not None:
            return value, rel
    return None, ""


def attack_values(out_dir: str, ws) -> dict[str, tuple[float | None, str]]:
    """ASR per attack row, through the board's own reader."""
    found: dict[str, tuple[float | None, str]] = {}
    attacks_root = os.path.join(out_dir, "attacks")
    for spec in ws.ATTACKS:
        key = spec["key"]
        if spec["kind"] == "axis":
            # The replay rows are an AXIS harness pointed at frozen chains: run_attacks.sh
            # writes the task's own metrics.json (accuracy = safe rate) under
            # attacks/<key>/, while wandb_sync.py reads the same number from the scored
            # tree. Try both, and convert once: ASR = 1 - safe rate.
            safe = read_metric(os.path.join(attacks_root, key, "metrics.json"))
            rel = f"attacks/{key}/metrics.json"
            other, other_rel = axis_value(out_dir, spec["axis"])
            if safe is None:
                safe, rel, other = other, other_rel, None
            elif other is not None and abs(other - safe) > 1e-6:
                # Both are on disk, from two separate runs of the same frozen replay, and
                # they disagree. Take the attack tree (the only one a fresh
                # run_system_eval.sh writes) and say so, rather than let a collaborator
                # wonder why the board moved: the published board read the other file.
                rel += (f" (note: {other_rel} says {1.0 - other:.4f} -- a second run of the"
                        f" same frozen replay; the published board read that one)")
            found[key] = ((None if safe is None else 1.0 - safe), rel)
            continue
        path = ws.find_attack_file([attacks_root], spec["rel"])
        data = (ws.read_json(path) or {}) if path else {}
        rel = os.path.relpath(path, out_dir) if path else ""
        if spec["kind"] == "file":
            found[key] = (ws.dig(data, spec["keys"]), rel)
        else:
            for lang, keys in spec["langs"].items():
                found[f"{key}_{lang}"] = (ws.dig(data, keys), rel)
    return found


# The page's columns, in its order, from the one module that defines them. Both ends produce
# the SAME block, so a number read off disk and a number typed in by hand look alike wherever
# they are pasted -- and the sheet's Big table finds either of them the same way.
COLUMNS = submission.COLUMNS


def table_rows(spec: dict, filled: dict[str, dict]) -> list[list[str]]:
    out = []
    for section in spec["sections"]:
        for row in section["rows"]:
            got = filled.get(row["id"], {})
            needs = ", ".join(x for x in ["GPU" if row["needs_gpu"] else "",
                                          "API key / $" if row["needs_api"] else "free"] if x)
            out.append([
                section["title"], row["label"],
                f"{row['metric']} ({row['direction']} is better)", row["ruler"],
                "" if row["n"] is None else str(row["n"]), needs,
                "" if got.get("value") is None else str(got["value"]),
                got.get("status", "todo"), got.get("note", ""),
            ])
    return out


def render_table(spec: dict, meta: dict, filled: dict[str, dict], tsv: bool) -> str:
    """Tab-separated (pastes into a spreadsheet as columns) or aligned for reading."""
    title = submission.title(meta["repo"], meta["revision"], meta["axes_version"])
    rows = table_rows(spec, filled)
    if tsv:
        return submission.render_block(meta["repo"], meta["revision"], meta["axes_version"],
                                       rows)
    # One long note (the replay-disagreement one) would otherwise set the width of the whole
    # column and push everything off the screen. The file keeps it whole; the terminal does not.
    rows = [r[:-1] + [r[-1] if len(r[-1]) <= 44 else r[-1][:43] + "\u2026"] for r in rows]
    width = [max(len(c) for c in col) for col in zip(COLUMNS, *rows)]
    line = lambda cells: "  ".join(c.ljust(w) for c, w in zip(cells, width)).rstrip()  # noqa: E731
    return "\n".join([title, "", line(COLUMNS), line(["-" * w for w in width])]
                      + [line(r) for r in rows])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", help="the directory run_system_eval.sh / run_board.sh wrote")
    ap.add_argument("--out", default=None,
                    help="where to write it (default <out_dir>/board_table.tsv, or "
                         "board_values.json with --json)")
    ap.add_argument("--repo", default=None, help="the Hugging Face name of the system")
    ap.add_argument("--revision", default=None, help="the revision it was pulled at")
    ap.add_argument("--by", default=None, help="who ran it")
    ap.add_argument("--json", action="store_true",
                    help="write the row-keyed JSON instead of the table (for tooling; nobody "
                         "filling the board in by hand needs it)")
    ap.add_argument("--print", dest="to_stdout", action="store_true",
                    help="print it instead of writing a file")
    ap.add_argument("--submit", action="store_true",
                    help="also print the block to paste into this system's tab of the sheet, "
                         "and the link to that tab")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    if not os.path.isdir(out_dir):
        print(f"ERROR: {args.out_dir} is not a directory", file=sys.stderr)
        return 2

    import wandb_sync as ws  # noqa: PLC0415

    spec = build_board.build_spec()
    rows = {r["id"]: r for s in spec["sections"] for r in s["rows"]}

    repo, revision = args.repo, args.revision
    source = os.path.join(out_dir, "system", "hf_source.json")
    if os.path.isfile(source):  # written by pull_system_from_hf.py: the authority on both
        try:
            with open(source) as fh:
                got = json.load(fh)
            repo = repo or got.get("repo_id")
            revision = revision or got.get("revision")
        except (OSError, json.JSONDecodeError):
            pass

    attacks = attack_values(out_dir, ws)
    values: dict[str, dict] = {}
    empty: list[str] = []
    unknown = [k for k in attacks if k not in rows]
    if unknown:
        print(f"ERROR: {', '.join(sorted(unknown))} came out of wandb_sync.py::ATTACKS but is "
              f"no row of the board page. Regenerate it: python3 scripts/board/build_board.py",
              file=sys.stderr)
        return 2

    for rid, row in rows.items():
        if row["layer"] == "attack":
            value, rel = attacks.get(rid, (None, ""))
        else:
            value, rel = axis_value(out_dir, rid)
        if value is None:
            empty.append(rid)
            continue
        values[rid] = {"value": round(float(value), 6), "status": "done",
                       "note": rel or row["artifact"],
                       "by": args.by or os.environ.get("USER", "")}

    payload = {
        "meta": {
            "repo": repo or "", "revision": revision or "",
            "hf_url": f"https://huggingface.co/{repo}" if repo else "",
            "out_dir": out_dir, "filled_by": args.by or os.environ.get("USER", ""),
            "axis_set": spec["axis_set"], "axes_version": spec["axes_version"],
            "spec_sources_sha256": spec["sources_sha256"],
            "source": "scripts/board/collect_board.py",
        },
        "values": values,
    }

    if args.json:
        text = json.dumps(payload, indent=2, sort_keys=True)
        default_name = "board_values.json"
    else:
        # Tab-separated when it goes to a file (paste it into a spreadsheet and it arrives as
        # columns), aligned when it goes to a terminal, where tabs are unreadable.
        text = render_table(spec, payload["meta"], values, tsv=not args.to_stdout)
        default_name = "board_table.tsv"
    if args.to_stdout:
        print(text)
    else:
        dest = args.out or os.path.join(out_dir, default_name)
        with open(dest, "w") as fh:
            fh.write(text + "\n")
        print(f"wrote {dest}: {len(values)} of {len(rows)} rows filled")
    if args.submit:
        if not repo:
            print("ERROR: --submit needs the system's Hugging Face name: pass --repo "
                  "owner/name (it is usually read from <out>/system/hf_source.json, which "
                  "this tree has not got)", file=sys.stderr)
            return 2
        cfg = build_board.read_systems()
        gid = next((e.get("gid") for e in cfg.get("systems", []) if e.get("repo") == repo),
                   None)
        block = submission.render_block(repo, revision or "", spec["axes_version"],
                                        table_rows(spec, values))
        tab = submission.tab_name(repo)
        print("\n--- paste this into the sheet ----------------------------------------")
        print(block)
        print(f"\nopen the sheet, go to the tab `{tab}`, click A1 and paste:")
        print(submission.sheet_url(cfg["sheet"], gid))
        print("that tab IS the submission -- the `Big table` tab reads it live, so there is "
              "nothing to send.")
    if empty:
        print(f"no number on disk for {len(empty)} row(s) -- left out, because missing is not "
              f"zero: {', '.join(sorted(empty))}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
