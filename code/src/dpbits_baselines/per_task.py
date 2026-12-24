"""Write outputs/baselines/per_task.csv (suite, user_task, agent, model, run, solved) from every benign run's results.jsonl."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from dpbits_baselines.status import fixes, runs_folder  # registers "baseline_status"

TASK_FIELDS = ["suite", "user_task", "agent", "model", "thinking", "run", "solved", "calls", "in_tokens", "out_tokens", "seconds"]


def write_per_task(base: Path) -> Path:
    rows = []
    runs_dir = runs_folder(base)
    for run in sorted(p for p in runs_dir.iterdir() if p.is_dir()) if runs_dir.exists() else []:
        meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
        if meta.get("attack"):
            continue
        p = run / "results.jsonl"
        if not p.exists():
            continue
        recs = {}
        for line in p.read_text().splitlines():
            if line.strip():
                if fixes.on("baseline_status"):  # as status._rows: cut-off lines skipped, a finished row kept against an error row
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if r.get("injection_task"):
                        continue
                    if r.get("error") and not (recs.get((r["suite"], r["task"])) or {"error": 1}).get("error"):
                        continue
                else:
                    r = json.loads(line)
                    if r.get("injection_task"):
                        continue
                recs[(r["suite"], r["task"])] = r
        agent = meta.get("agent", "")
        if meta.get("camel_datetime_fix"):
            agent = "camel-dtfix"
        for (s, t), r in sorted(recs.items()):
            rows.append({"suite": s, "user_task": t, "agent": agent, "model": meta.get("model"), "thinking": meta.get("thinking"),
                         "run": run.name, "solved": int(bool(r.get("utility"))), "calls": r.get("calls"),
                         "in_tokens": r.get("in_tokens"), "out_tokens": r.get("out_tokens"), "seconds": r.get("seconds")})
    out = base / "per_task.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else TASK_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return out


if __name__ == "__main__":
    print(write_per_task(Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/baselines")))
