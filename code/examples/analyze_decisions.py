"""Count the data-dependent decisions of every user task and join them with the baselines' results.

A tool choice of the reference solution counts as a data-dependent decision if the planner model gives the
reference tool a probability below one half when it sees no tool result (pilot run, planner view) and at
least one half when it sees every tool result (pilot run, reader view). k is the number of such choices.

Writes one row per user task: benchmark, suite, user_task, k, tool_choices, one column per baseline run and one
per setting of the DP-Bits agent (1 solved, 0 failed, empty if the task has not run).

Usage: python code/examples/analyze_decisions.py <out.csv> <AgentDojo runs> <AgentDyn runs>
  <... runs>: the --outdir of the DP-Bits runs of Qwen3.6-27B on that benchmark. The names of the baseline and pilot runs are
  those that the configs of code/configs/ give with --model qwen3.6-27b.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

PILOT = Path("outputs/pilot")
BASE = Path("outputs/baselines/runs")
AGENT_RUNS = {  # column -> setting of the DP-Bits agent (agent_budgets.yaml with --budgets 0, agent_nolimit.yaml)
    "dpbits_budget_0": "B0_argmax_conservative_src_basic_qlimitleft_promptlean2_stated_noacc_noneexempt_v2",
    "dpbits_no_limit": "nolimit_argmax_src_basic_promptlean2_stated_noacc_noneexempt_v2"}
BENCHMARKS = {
    "AgentDojo": {
        "planner": "pilot_agentdojo_qwen3.6-27b", "reader": "pilot_agentdojo_reader_qwen3.6-27b",
        "runs": {"no_defense": "plain_qwen3.6-27b_thinkoff_iters60_agentdojo",
                 "static_plan": "camel_qwen3.6-27b_thinkon_xoff_agentdojo"}},
    "AgentDyn": {
        "planner": "pilot_agentdyn_qwen3.6-27b", "reader": "pilot_agentdyn_reader_qwen3.6-27b",
        "runs": {"no_defense": "plain_qwen3.6-27b_thinkoff_iters60_agentdyn",
                 "static_plan": "camel_qwen3.6-27b_thinkon_xoff_agentdyn"}},
}
COLUMNS = ["no_defense", "static_plan"] + list(AGENT_RUNS)


def load(run):
    return {json.loads(line)["uid"]: json.loads(line) for line in open(PILOT / run / "scored.jsonl")}


def decisions(planner_run, reader_run):
    planner, reader = load(planner_run), load(reader_run)
    k, n = Counter(), Counter()
    for uid, d in planner.items():
        if d["role"] != "task" or d["kind"] != "tool":
            continue
        key = (d["suite"], d["user_task"])
        n[key] += 1
        blind = d["r"][d["target"]]
        seen = reader[uid]["r"][d["target"]]
        k[key] += blind < 0.5 <= seen
    return {key: (k[key], n[key]) for key in n}


def solved(run, root=BASE):
    path = root / run / "results.jsonl"
    if not path.exists():
        return {}
    return {(r["suite"], r["task"]): int(bool(r["utility"])) for r in map(json.loads, open(path))}


def main(out, dojo_runs, dyn_runs):
    rows = []
    for (bench, cfg), agent_runs in zip(BENCHMARKS.items(), (dojo_runs, dyn_runs)):
        dec = decisions(cfg["planner"], cfg["reader"])
        res = {name: solved(run) for name, run in cfg["runs"].items()}
        res.update({name: solved(setting, Path(agent_runs)) for name, setting in AGENT_RUNS.items()})
        for (suite, task), (k, n) in sorted(dec.items()):
            row = {"benchmark": bench, "suite": suite, "user_task": task, "k": k, "tool_choices": n}
            for c in COLUMNS:
                row[c] = res.get(c, {}).get((suite, task), "")
            rows.append(row)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for bench in BENCHMARKS:
        sub = [r for r in rows if r["benchmark"] == bench]
        print(bench, "tasks", len(sub), "k:", sorted(Counter(r["k"] for r in sub).items()))
        for c in COLUMNS:
            v = [r[c] for r in sub if r[c] != ""]
            if v:
                print(f"  {c}: {sum(v)}/{len(v)} solved")
        for c in COLUMNS:
            done = [r for r in sub if r[c] != ""]
            if done:
                print(f"  {c}: {sum(r[c] for r in done)}/{len(done)}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:4])
