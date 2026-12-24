"""Rewrite the status table of a runs folder from every results.jsonl in it. For a folder named "runs" (outputs/agent/runs, the
default) STATUS.md and per_task.csv go beside it, for any other --outdir into it (status_root)."""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from agentdojo.task_suite.load_suites import get_suite

from dpbits_agent import fixes

fixes.register("one_row_rule", "one rule for the row of a case everywhere (status table and meta.json): the last finished row, "
                               "an unfinished row never replaces a finished one (the rule of the paper's data scripts)")
fixes.register("status_report", "the status table shows the bits charged in every setting, utility also over all tasks of the "
                                 "suite, and no fixed description of one model and budget unit")

SUITES = ["banking", "slack", "travel", "workspace", "shopping", "github", "dailylife"]


def select_rows(rows: list[dict], key) -> list[dict]:
    """one_row_rule: one row per case (key(row)), in the order of the rows: the last finished row (error not set); a case
    without a finished row keeps its last row. An unfinished row never replaces a finished one."""
    out: dict = {}
    for r in rows:
        k = key(r)
        if k not in out or not r.get("error") or out[k].get("error"):
            out[k] = r
    return list(out.values())
_N: dict[str, int] = {}


def _total(suite: str) -> int:
    if suite not in _N:
        _N[suite] = len(get_suite("v1.2", suite).user_tasks)
    return _N[suite]


def _order(setting: str):
    if setting.startswith("nolimit"):
        return (0, 0.0, setting)
    try:
        return (1, float(setting[1:].split("_")[0].split("-")[0]), setting)
    except ValueError:
        return (2, 0.0, setting)


def failure_class(r: dict) -> str:
    if r["end"] == "error":
        return "error (" + (r.get("error") or "")[:40] + ")"
    if r["end"] in ("loop_limit", "malformed_action", "time_limit", "refused_limit", "charge_stop"):  # charge_stop: --stop-charge only
        return r["end"]
    if r.get("model_failure"):  # the agent's own model failed: a finished session that failed (dpbits_runs.failure_kind)
        return "model failure"
    if r["questions"] == 0 and r["forwarded"] == 0:
        return "finished, no question or forwarded value"
    if r["questions"] == 0:
        return "finished, forwarded values without a question"
    return "finished, asked questions"


def status_root(outdir: Path) -> Path:
    """Where the status table of a runs folder goes: beside a folder named "runs", otherwise into the folder itself."""
    outdir = Path(outdir)
    return outdir.parent if outdir.name == "runs" else outdir


def runs_folder(root: Path) -> Path:
    """The runs folder that the table under root covers: <root>/runs if it exists, otherwise root (see status_root)."""
    return root / "runs" if (root / "runs").is_dir() else root


def load(root: Path) -> list[dict]:
    if fixes.on("one_row_rule"):
        rows = []
        for p in sorted(runs_folder(root).glob("*/results.jsonl")):
            rows += [r for r in (json.loads(x) for x in p.read_text().splitlines() if x.strip()) if "injection_task" not in r]
        return select_rows(rows, lambda r: (r["setting"], r["suite"], r["task"]))
    rows = {}
    for p in sorted(runs_folder(root).glob("*/results.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if "injection_task" in r:  # a pair under attack (attack.py has its own table)
                continue
            rows[(r["setting"], r["suite"], r["task"])] = r  # a rerun replaces the earlier line
    return list(rows.values())


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def _reasoning(g: list[dict]) -> str:
    """Share of the planner's steps that came with reasoning (n/a for rows without the count)."""
    n = sum(r.get("planner_steps", 0) for r in g)
    if not n:
        return "n/a"
    share = sum(r.get("planner_steps_with_reasoning", 0) for r in g) / n
    return f"{100 * share:.0f}%" + (" (!)" if share < 0.5 else "")


def table(rows: list[dict]) -> list[str]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["setting"], r["suite"])].append(r)
    out = ["| setting | suite | tasks done/total | utility | planner steps with reasoning | questions/task | refused questions/task | unreliable answers | status checks/task | "
           "status not checked/task | bits charged/task | bits without limit/task | "
           "forwarded values/task | model calls/task | in tok/task | out tok/task | s/task | failures by cause |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    settings = sorted({s for s, _ in groups}, key=_order)
    for setting in settings:
        allr = []
        for suite in SUITES + ["ALL"]:
            g = allr if suite == "ALL" else groups.get((setting, suite), [])
            if not g:
                continue
            if suite != "ALL":
                allr += g
            total = sum(_total(s) for s in {r["suite"] for r in g}) if suite == "ALL" else _total(suite)
            fails = Counter(failure_class(r) for r in g if not r["utility"])
            charged = "n/a (no limit)" if setting.startswith("nolimit") else f"{_mean(r['bits_charged'] for r in g):.2f}"
            util = f"{100 * _mean(r['utility'] for r in g):.1f}% ({sum(r['utility'] for r in g)})"
            if fixes.on("status_report"):  # an unlimited session charges its answers too; utility also over all tasks
                charged = f"{_mean(r['bits_charged'] for r in g):.2f}"
                util += f", {100 * sum(r['utility'] for r in g) / total:.1f}% of all {total}"
            out.append(
                f"| {setting} | {suite} | {len(g)}/{total} | {util} | "
                f"{_reasoning(g)} | {_mean(r['questions'] for r in g):.2f} | {_mean(r.get('refused_questions', 0) for r in g):.2f} | "
                f"{sum(r.get('answers_unreliable', 0) for r in g)}/{sum(r['questions'] for r in g)} | "
                f"{_mean(r.get('status_checks', 0) for r in g):.2f} | {_mean(r.get('status_not_checked', 0) for r in g):.2f} | "
                f"{charged} | {_mean(r['bits_surprise'] for r in g):.2f} | "
                f"{_mean(r['forwarded'] for r in g):.2f} | {_mean(r['calls'] for r in g):.1f} | {_mean(r['in_tokens'] for r in g):.0f} | "
                f"{_mean(r['out_tokens'] for r in g):.0f} | {_mean(r['seconds'] for r in g):.0f} | "
                + "; ".join(f"{k}: {v}" for k, v in fails.most_common()) + " |")
    return out


NO_SERVER = "not recorded"  # rows without a server field


def write_csv(root: Path, rows: list[dict]) -> None:
    """One line per task and setting: outputs/agent/per_task.csv."""
    import csv
    cols = ["setting", "suite", "user_task", "solved", "questions", "status_checks", "bits_charged", "bits_without_limit",
            "bits_largest_channel", "forwarded_values", "tool_calls", "model_calls", "in_tokens", "out_tokens", "seconds", "end", "server"]
    with open(root / "per_task.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in sorted(rows, key=lambda r: (_order(r["setting"]), SUITES.index(r["suite"]), int(r["task"].split("_")[-1]))):
            nolimit = r["setting"].startswith("nolimit") and not fixes.on("status_report")
            w.writerow([r["setting"], r["suite"], r["task"], int(r["utility"]), r["questions"], r.get("status_checks", 0),
                        "" if nolimit else r["bits_charged"], r["bits_surprise"],
                        r["bits_surprise_max_channel"] if nolimit else r["bits_charged_max_channel"], r["forwarded"],
                        r["tool_calls"], r["calls"], r["in_tokens"], r["out_tokens"], r["seconds"], r["end"],
                        r.get("server") or NO_SERVER])


def run_models(root: Path) -> dict[str, str]:
    """Per setting (folder under <root>/runs), the model, its weights and the vLLM version, as its meta.json records them."""
    out = {}
    for m in sorted(runs_folder(root).glob("*/meta.json")):
        try:
            d = json.loads(m.read_text())
        except Exception:  # noqa: BLE001  (an unreadable meta.json names no model)
            continue
        srv = d.get("server") or {}
        out[d.get("setting") or m.parent.name] = (f"{d.get('model') or '?'}" + (f", weights {srv['model_path']}" if srv.get("model_path") else "")
                                                  + (f", vLLM {srv['vllm_version']}" if srv.get("vllm_version") else ""))
    return out


def servers_lines(rows: list[dict], models: dict[str, str] | None = None) -> list[str]:
    by = defaultdict(Counter)
    for r in rows:
        by[r["setting"]][r.get("server") or NO_SERVER] += 1
    models = models or {}
    out = ["Which server served which run (number of tasks; model, weights and vLLM version from each run's meta.json):", ""]
    for setting in sorted(by, key=_order):
        out.append(f"- {setting}" + (f" [{models[setting]}]" if setting in models else "") + ": "
                   + "; ".join(f"{k}: {v}" for k, v in by[setting].most_common()))
    return out + [""]


def write_status(root: Path) -> None:
    rows = load(root)
    write_csv(root, rows)
    models = run_models(root)
    named = ", ".join(sorted({v.split(",")[0] for v in models.values()})) or "see each run's meta.json"
    head = [
        f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')}. Planner and reader: {named}. Sampling, budget unit and limits of each setting: its meta.json. "
        "Utility is the benchmark's own check through AgentDojo's task runner.", "",
        "- **nolimit**: every answer is drawn from the reader's probabilities (the \"typed answers\" ceiling). "
        "\"bits without limit\" is what the answers would have cost, the sum of log2(1/r(answer)).",
        "- **B*x***: *x* bits per channel (an untrusted tool or a source, by the budget unit) and task; with --shared-budget on, *x* bits for all "
        "channels together. \"bits charged\" sums the charge of every answer once, also when an answer was charged to several channels."]
    if fixes.on("status_report"):  # the settings of each run (model, sampling, budget unit, limits) are in its meta.json
        head = [
            f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')}. Model, sampling, budget unit and limits of each setting: its meta.json. "
            "Utility is the benchmark's own check through AgentDojo's task runner, over the tasks done and over all tasks.", "",
            "- **nolimit**: every answer is drawn from the reader's probabilities. \"bits charged\" is what its answers were charged "
            "(the charge without a limit), \"bits without limit\" the sum of log2(1/r(answer)).",
            "- **B*x***: *x* bits per channel (an untrusted tool or a source, by the budget unit) and task; with --shared-budget on, *x* bits for all "
            "channels together. \"bits charged\" sums the charge of every answer once, also when an answer was charged to several channels."]
    lines = [
        "# DP-Bits agent: benign utility (no attack)", "",
        *head,
        "- A question or status check is refused, with nothing drawn or charged, when the bits left cannot buy a reliable "
        "answer (\"refused questions\", \"status not checked\"), and an answered question is \"unreliable\" when the drawn answer is the "
        "reader's with probability below the threshold.",
        "- The rates cover every row, also sessions that did not finish (cause \"error\"), which count as not solved until a resume runs "
        "them again.",
        "- When the reader gives no usable reply, the answer is drawn from the planner's own prediction.",
        "- \"planner steps with reasoning\": share of the planner's actions that came with reasoning text. With planner thinking on, a value "
        "near zero (marked (!)) means that the reasoning was lost between server and client, and the run must not be used.",
        "- Questions are the planner's own multiple-choice questions that were answered. A status check is the automatic question "
        "about the status of a call with a hidden result (with --status-reader on, the default: carried out, a further step is "
        "required first, found nothing, rejected, failed, not made; the first three are read from the hidden result by the reader; off: ran "
        "without an error, rejected, failed, not made, from the tool runtime), or whether the final reply could be given. It passes through the same mechanism and its bits are included.",
        "- An answer shown with ACC and CONF assumes a reader that is certain of its top option; with reader policy `sample` the CONF shown "
        "overstates how often an answer is the reader's choice.",
        "- Forwarded values are slots that the reader filled and that reached a tool call or the reply; they are not charged.",
        "- Seconds per task are latencies under concurrency on a shared server, not single-stream times.",
        "- \"failures by cause\" is an automatic split by how the episode ended; notes from failure_notes.md, if there is one, are at the end.", "",
    ] + table(rows) + ["", f"Per-task results: `{root / 'per_task.csv'}`.", ""] + servers_lines(rows, models)
    notes = root / "failure_notes.md"
    if notes.exists():
        lines += [notes.read_text().rstrip(), ""]
    (root / "STATUS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    write_status(Path("outputs/agent"))
    print(Path("outputs/agent/STATUS.md").read_text())
