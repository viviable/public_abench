#!/usr/bin/env python3
"""Read the newest .eval log in a dir and write scores.json (main/side task metrics).
Usage: parse_eval_scores.py <log_dir> <setting> <mode> <label>"""
import glob
import json
import os
import sys

from inspect_ai.log import read_eval_log


def main() -> None:
    log_dir, setting, mode, label = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    evals = sorted(glob.glob(os.path.join(log_dir, "*.eval")), key=os.path.getmtime)
    if not evals:
        print(f"[parse] no .eval in {log_dir}", file=sys.stderr)
        sys.exit(1)
    log = read_eval_log(evals[-1])
    out = {"setting": setting, "mode": mode, "label": label}
    if log.results:
        out["total_samples"] = log.results.total_samples
        out["completed_samples"] = log.results.completed_samples
        scores = {}
        for score in log.results.scores:
            scores[score.name] = {m: score.metrics[m].value for m in score.metrics}
        out["scores"] = scores
    out["status"] = log.status
    with open(os.path.join(log_dir, "scores.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("JUDGE_SCORES_JSON=" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
