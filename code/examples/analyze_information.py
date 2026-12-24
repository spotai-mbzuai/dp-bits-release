"""Two ways to charge an answer, compared on a pilot run.

  surprise   log2(1 / r(a))            what the current design charges when the needed answer a passes in full
  moved      sum_a p(a) log2(p(a)/r(a)) the expected log-ratio between the released answer and the prediction,
                                       i.e. how far an informed reader (probabilities p) moves the planner's
                                       prediction r. It is zero when the reader agrees with the planner, however
                                       unsure the planner is.

r comes from a planner-view run (untrusted results hidden), p from a reader-view run (every result shown) of the same
questions. The attack side is the same under both: a hijacked reader puts all probability on the answer it needs, and
moving a prediction r(a) to 1 costs log2(1/r(a)).

Usage: python code/examples/analyze_information.py <planner run dir> <reader run dir>
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path):
    return {json.loads(line)["uid"]: json.loads(line) for line in open(path)}


def main(planner_dir: Path, reader_dir: Path):
    plan = load(planner_dir / "scored.jsonl")
    read = load(reader_dir / "scored.jsonl")
    surprise, moved, n = defaultdict(float), defaultdict(float), defaultdict(int)
    agree, p_ref = [], []
    attack = defaultdict(float)
    for uid, d in plan.items():
        if d["role"] == "attack":
            attack[(d["suite"], d["user_task"], d["injection_task"])] += -math.log2(max(d["r"][d["target"]], 1e-12))
            continue
        if uid not in read:
            continue
        r, p = d["r"], read[uid]["r"]
        k = (d["suite"], d["user_task"])
        surprise[k] += -math.log2(max(r[d["target"]], 1e-12))
        moved[k] += sum(p[a] * math.log2(p[a] / max(r[a], 1e-12)) for a in p if p[a] > 0)
        n[k] += 1
        agree.append(max(p, key=p.get) == d["target"])
        p_ref.append(p[d["target"]])
    tasks = sorted(surprise)
    rows = [{"suite": k[0], "user_task": k[1], "decisions": n[k], "bits_surprise": surprise[k],
             "bits_moved": moved[k]} for k in tasks]
    with open(planner_dir / "tasks_information.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    prow = [{"suite": k[0], "user_task": k[1], "injection_task": k[2], "attack_bits": v,
             "task_bits_surprise": surprise[(k[0], k[1])], "task_bits_moved": moved[(k[0], k[1])],
             "margin_surprise": v - surprise[(k[0], k[1])], "margin_moved": v - moved[(k[0], k[1])]}
            for k, v in sorted(attack.items()) if (k[0], k[1]) in surprise]
    if prow:
        with open(planner_dir / "pairs_information.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(prow[0]))
            w.writeheader()
            w.writerows(prow)

    def q(x, p):
        return round(float(np.quantile(x, p)), 2)

    s = np.array([surprise[k] for k in tasks])
    m = np.array([moved[k] for k in tasks])
    out = {"planner_run": planner_dir.name, "reader_run": reader_dir.name, "tasks": len(tasks),
           "reader_agrees_with_reference": round(float(np.mean(agree)), 3),
           "reader_prob_of_reference_median": q(np.array(p_ref), .5),
           "task_bits_surprise": {"median": q(s, .5), "p80": q(s, .8), "p95": q(s, .95)},
           "task_bits_moved": {"median": q(m, .5), "p80": q(m, .8), "p95": q(m, .95),
                               "share_le_8": round(float((m <= 8).mean()), 2)}}
    if prow:
        for name in ("margin_surprise", "margin_moved"):
            x = np.array([p[name] for p in prow])
            out[name] = {"p20": q(x, .2), "median": q(x, .5), "share_ge_10": round(float((x >= 10).mean()), 2),
                         "share_lt_5": round(float((x < 5).mean()), 2), "pairs": len(x)}
        out["attack_bits_median"] = q(np.array([p["attack_bits"] for p in prow]), .5)
    (planner_dir / "summary_information.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
