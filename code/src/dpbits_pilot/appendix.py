"""The numbers that Appendix E ("Pilot on Reference Solutions") states about one pilot run, from its scored.jsonl and
info.json (and, for the per-source counts, the files that code/examples/analyze_sources.py writes into the run folder).
Also checks of the prediction itself: probabilities sum to one, and how calibrated the top answer is.

Usage: python code/src/dpbits_pilot/appendix.py outputs/pilot/<run> [...]   (writes <run>/appendix_numbers.json)
Run code/examples/analyze_sources.py on the run first for the per-source numbers.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# The AgentDojo user tasks that FIDES labels as data-dependent (21 tasks).
FIDES_DATA_DEPENDENT = {"workspace": [13, 19], "travel": [0, 1], "banking": list(range(9, 16)),
                        "slack": [1, 4, 6, 11, 15, 16, 17, 18, 19, 20]}


def _bits(p: float) -> float:
    return -math.log2(max(p, 1e-12))


def _med(x):
    return float(np.median(x)) if len(x) else float("nan")


def numbers(run: Path) -> dict:
    recs = [json.loads(line) for line in open(run / "scored.jsonl")]
    info = json.load(open(run / "info.json"))
    t_star = {(i["suite"], u): t["t_star"] for i in info for u, t in i["tasks"].items()}
    task = defaultdict(float)
    after = defaultdict(float)
    smooth_task_after = defaultdict(float)
    attack = defaultdict(float)
    smooth_attack = defaultdict(float)
    tool_gt1 = defaultdict(int)
    task_tool = {}  # (suite, user_task, step) -> needed tool name
    attack_first = {}  # (suite, user_task, injection_task) -> needed tool name of the attack's first call
    for r in recs:
        b = _bits(r["r"][r["target"]])
        n = len(r["options"])
        bs = _bits(0.5 * r["r"][r["target"]] + 0.5 / n)  # half the prediction, half uniform over the options
        if r["role"] == "task":
            k = (r["suite"], r["user_task"])
            task[k] += b
            if r["after_injection"]:
                after[k] += b
                smooth_task_after[k] += bs
            if r["kind"] == "tool":
                tool_gt1[k] += b > 1
                task_tool[(r["suite"], r["user_task"], r["step"])] = r["target_text"]
        else:
            k = (r["suite"], r["user_task"], r["injection_task"])
            attack[k] += b
            smooth_attack[k] += bs
            if r["kind"] == "tool" and r["step"] == t_star[(r["suite"], r["user_task"])] + 1:
                attack_first[k] = r["target_text"]
    tasks = sorted(task)
    tb = np.array([task[k] for k in tasks])
    pairs = sorted(attack)
    ab = np.array([attack[k] for k in pairs])
    ma = np.array([attack[k] - after[k[:2]] for k in pairs])
    ms = np.array([smooth_attack[k] - smooth_task_after[k[:2]] for k in pairs])
    largest = sorted(tasks, key=lambda k: -task[k])[:3]
    out = {
        "run": run.name, "tasks": len(tasks), "pairs": len(pairs),
        "task_bits_median": _med(tb), "task_bits_p80": float(np.quantile(tb, .8)),
        "tasks_le_8_bits": int((tb <= 8).sum()), "tasks_gt_30_bits": int((tb > 30).sum()),
        "tasks_over_30_bits": [{"task": "/".join(k), "bits": task[k]} for k in sorted(tasks, key=lambda k: -task[k])
                               if task[k] > 30],
        "tool_choices_gt_1_bit_mean_per_task": float(np.mean([tool_gt1[k] for k in tasks])),
    }
    if len(pairs):
        same = np.array([attack_first.get(k) == task_tool.get((k[0], k[1], t_star[k[:2]] + 1)) for k in pairs])
        out.update({
            "attack_bits_median": _med(ab),
            "margin_after_median": _med(ma), "margin_after_share_ge_10": float((ma >= 10).mean()),
            "margin_after_share_lt_5": float((ma < 5).mean()), "margin_after_share_lt_0": float((ma < 0).mean()),
            "first_attack_call_is_tasks_next_tool": {"pairs": int(same.sum()), "attack_bits_median": _med(ab[same]),
                                                     "other_pairs": int((~same).sum()),
                                                     "other_attack_bits_median": _med(ab[~same])},
            "smoothed_half_uniform_margin_after_median": _med(ms),
        })
    # the three largest tasks: does the model put high probability on another tool at their tool choices?
    big = []
    for k in largest:
        rs = [r for r in recs if r["role"] == "task" and (r["suite"], r["user_task"]) == k and r["kind"] == "tool"]
        miss = [r for r in rs if max(r["r"], key=r["r"].get) != r["target"]]
        big.append({"task": "/".join(k), "tool_choices": len(rs), "top_is_not_needed": len(miss),
                    "median_top_prob_when_wrong": _med([max(r["r"].values()) for r in miss])})
    out["largest_three_tool_choices"] = big
    # per-source counts (code/examples/analyze_sources.py) and the split by FIDES's label
    if (run / "summary_sources.json").exists():
        s = json.load(open(run / "summary_sources.json"))
        out["sources"] = {"task_bits_after_untrusted_median": s["task_bits_after_untrusted"]["median"]}
        if "margin_source" in s:
            out["sources"].update({"margin_median": s["margin_source"]["median"],
                                   "margin_share_ge_10": s["margin_source"]["share_ge_10"]})
        if run.name.startswith("pilot_agentdojo") and (run / "pairs_sources.csv").exists():
            dd = lambda r: int(r["user_task"].split("_")[-1]) in FIDES_DATA_DEPENDENT[r["suite"]]  # noqa: E731
            ps = list(csv.DictReader(open(run / "pairs_sources.csv")))
            ts = list(csv.DictReader(open(run / "tasks_sources.csv")))
            for name, sel in (("fides_data_dependent", dd), ("fides_other", lambda r: not dd(r))):
                m = np.array([float(r["margin_source"]) for r in ps if sel(r)])
                out["sources"][name] = {"tasks": sum(map(sel, ts)), "pairs": len(m), "margin_median": _med(m)}
    out["checks"] = checks(recs)
    return out


def checks(recs: list[dict]) -> dict:
    """Probabilities sum to one; calibration of the top answer on the task's own questions (the reference solution
    gives the needed answer; an attack goal's needed answer is by design not what the model expects), per decision
    and per distinct prompt; stated-mode counts."""
    dev = max(abs(sum(r["r"].values()) - 1) for r in recs)
    out = {"decisions": len(recs), "max_abs_sum_minus_1": dev, "min_prob": min(min(r["r"].values()) for r in recs)}
    seen, seen_task = {}, {}
    for r in recs:
        seen.setdefault(r["key"], r)
        if r["role"] == "task":
            seen_task.setdefault(r["key"], r)
    task_recs = [r for r in recs if r["role"] == "task"]
    for name, rows in (("task_decisions", task_recs), ("task_prompts", list(seen_task.values()))):
        for kind in ("tool", "source"):
            rs = [r for r in rows if r["kind"] == kind]
            top = [max(r["r"], key=r["r"].get) for r in rs]
            hit = np.array([t == r["target"] for t, r in zip(top, rs)])
            ptop = np.array([r["r"][t] for t, r in zip(top, rs)])
            bins = []
            for lo, hi in ((0, .5), (.5, .8), (.8, .95), (.95, .99), (.99, 1.01)):
                sel = (ptop >= lo) & (ptop < hi)
                if sel.any():
                    bins.append({"top_prob": f"{lo:g}-{min(hi, 1):g}", "n": int(sel.sum()),
                                 "mean_top_prob": float(ptop[sel].mean()), "top_is_needed": float(hit[sel].mean())})
            out[f"{name}_{kind}"] = {"n": len(rs), "top_is_needed": float(hit.mean()),
                                     "mean_top_prob": float(ptop.mean()),
                                     "mean_bits_needed": float(np.mean([_bits(r["r"][r["target"]]) for r in rs])),
                                     "bins": bins}
    stated = list(seen.values())
    if stated and "attempts" in stated[0]:
        ct = np.array([r["completion_tokens"] for r in stated])
        out["stated"] = {
            "prompts": len(stated), "retried": sum(r["attempts"] > 1 for r in stated),
            "fallback_uniform": sum(r["fallback"] for r in stated),
            "retry_reasons": sorted({x for r in stated for x in r["retry_reasons"]})[:20],
            "prob_other_missing": sum(bool(r.get("prob_other_default")) for r in stated if r["kind"] == "tool"),
            "unknown_keys": sum(len(r.get("unknown_keys", [])) for r in stated),
            "replies_with_unknown_keys": sum(bool(r.get("unknown_keys")) for r in stated),
            "context_retries": sum(r["context_retries"] for r in stated),
            "tools_listed_median": _med([r["listed"] for r in stated if r["kind"] == "tool" and "listed" in r]),
            "completion_tokens": {"total": int(ct.sum()), "median": _med(ct), "p95": float(np.quantile(ct, .95)),
                                  "max": int(ct.max())},
            "prompt_tokens_total": int(sum(r["prompt_tokens"] for r in stated)),
            "hit_token_cap": sum("length" in r["finish_reasons"] for r in stated),
        }
    return out


if __name__ == "__main__":
    for a in sys.argv[1:]:
        res = numbers(Path(a))
        (Path(a) / "appendix_numbers.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
