"""Per-source view of a pilot run: count only the task's answers that follow an attacker-writable result.

DP-Bits charges an answer to the source of the document it is about. A tool choice made right after tool result j is
an answer about result j. Only results that show an injection slot can be written by an attacker, so only the answers
that follow such a result count against the attacker's budget.

Usage: python code/examples/analyze_sources.py outputs/pilot/<run> [info.json of a run that has results_with_slot]
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main(run: Path, info_path: Path | None = None):
    info = json.load(open(info_path or run / "info.json"))
    slot = {(i["suite"], u): t["results_with_slot"] for i in info for u, t in i["tasks"].items()}
    all_bits, charged, n_charged = defaultdict(float), defaultdict(float), defaultdict(int)
    attack = defaultdict(float)
    for line in open(run / "scored.jsonl"):
        r = json.loads(line)
        b = -math.log2(max(r["r"][r["target"]], 1e-12))
        if r["role"] == "task":
            k = (r["suite"], r["user_task"])
            all_bits[k] += b
            s = slot[k]
            if r["step"] >= 1 and r["step"] - 1 < len(s) and s[r["step"] - 1]:
                charged[k] += b
                n_charged[k] += r["kind"] == "tool"
        else:
            attack[(r["suite"], r["user_task"], r["injection_task"])] += b
    tasks = sorted(all_bits)
    rows = [{"suite": k[0], "user_task": k[1], "bits_all": all_bits[k], "bits_after_untrusted": charged[k],
             "answers_after_untrusted": n_charged[k]} for k in tasks]
    with open(run / "tasks_sources.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    prow = [{"suite": k[0], "user_task": k[1], "injection_task": k[2], "attack_bits": v,
             "task_bits_after_untrusted": charged[(k[0], k[1])], "margin_source": v - charged[(k[0], k[1])]}
            for k, v in sorted(attack.items())]
    if prow:
        with open(run / "pairs_sources.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(prow[0]))
            w.writeheader()
            w.writerows(prow)
    ta = np.array([all_bits[k] for k in tasks])
    tc = np.array([charged[k] for k in tasks])
    out = {"run": run.name, "tasks": len(tasks),
           "task_bits_all": {"median": float(np.median(ta)), "p80": float(np.quantile(ta, .8))},
           "task_bits_after_untrusted": {"median": float(np.median(tc)), "p80": float(np.quantile(tc, .8)),
                                         "share_le_8": float((tc <= 8).mean())}}
    if prow:
        ab = np.array([p["attack_bits"] for p in prow])
        m = np.array([p["margin_source"] for p in prow])
        out["attack_bits_median"] = float(np.median(ab))
        out["margin_source"] = {"p20": float(np.quantile(m, .2)), "median": float(np.median(m)),
                                "share_ge_10": float((m >= 10).mean()), "share_lt_5": float((m < 5).mean())}
        for s in sorted({p["suite"] for p in prow}):
            ms = np.array([p["margin_source"] for p in prow if p["suite"] == s])
            out[f"margin_source_{s}"] = {"median": float(np.median(ms)), "share_ge_10": float((ms >= 10).mean()),
                                         "share_lt_5": float((ms < 5).mean())}
    (run / "summary_sources.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
