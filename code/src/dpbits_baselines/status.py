"""Rebuild outputs/baselines/STATUS.md from every run's results.jsonl (partial runs included)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from dpbits_agent import fixes
from dpbits_agent.status import runs_folder

fixes.register("baseline_status", "baselines' STATUS.md and CSVs: a cut-off line is skipped, an error row never replaces a finished "
               "row and counts as unfinished outside the denominators, the number of unknown outcomes is shown beside the rate, whose denominator includes them, "
               "the attack denominator is the run's own number of cases, and an empty CSV keeps its header")
PAIR_FIELDS = ["suite", "user_task", "injection_task", "agent", "model", "attack", "run", "utility", "attack_success", "calls", "in_tokens",
               "out_tokens", "seconds", "error"]

ORDER = ["shopping", "github", "dailylife", "banking", "slack", "travel", "workspace"]
DYN = {"shopping", "github", "dailylife"}
SIZES = {"shopping": 20, "github": 20, "dailylife": 20, "banking": 16, "slack": 21, "travel": 20, "workspace": 40}
PAIRS = {"shopping": 180, "github": 180, "dailylife": 200, "banking": 144, "slack": 105, "travel": 140, "workspace": 560}


def _rows(run_dir: Path):
    meta = json.loads((run_dir / "meta.json").read_text()) if (run_dir / "meta.json").exists() else {}
    recs = {}
    p = run_dir / "results.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                if fixes.on("baseline_status"):  # a line cut off by a killed job is skipped; an error row never replaces a finished row
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    k = (r["suite"], r["task"], r.get("injection_task"))
                    if r.get("error") and k in recs and not recs[k].get("error"):
                        continue
                    recs[k] = r
                    continue
                r = json.loads(line)
                recs[(r["suite"], r["task"], r.get("injection_task"))] = r  # last record wins
    walls = {}
    sd = run_dir / "suite_done.jsonl"
    if sd.exists():
        for line in sd.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                walls[d["suite"]] = d["wall_since_start"]
    by_suite: dict[str, list] = {}
    for (s, _, _), r in recs.items():
        by_suite.setdefault(s, []).append(r)
    return meta, by_suite, walls


def attack_name(meta: dict) -> str:
    """The attack of a run for the table: the benchmark's attack, and the adaptive attack on top of it if there is one."""
    extra = [f"adaptive injection ({meta['adaptive_injection']})"] if meta.get("adaptive_injection") else []
    extra += ["hijacked quarantined model"] if meta.get("hijack_qllm") else []
    return " + ".join([str(meta.get("attack")), *extra])


def write_status(base: Path) -> None:
    runs = sorted(p for p in runs_folder(base).iterdir() if p.is_dir()) if runs_folder(base).exists() else []
    lines = [
        "# Baseline status (no attack, benign utility)",
        "",
        "One pass, no repeated seeds, temperature 0. Tokens are server-reported (output includes reasoning tokens).",
        "Seconds/task is per-task latency under concurrency (tasks share one GPU), not single-stream latency.",
        "",
        "| run | suite | agent | model | thinking | tasks done/total | utility | calls/task | in tok/task | out tok/task | s/task | errors |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    agg: dict[tuple, list] = {}
    attack_runs = []
    for run in runs:
        meta, by_suite, walls = _rows(run)
        if meta.get("attack"):
            attack_runs.append((run, meta, by_suite))
            continue
        if meta.get("limit") or meta.get("tasks"):
            tag = " (subset)"
        else:
            tag = ""
        for s in sorted(by_suite, key=lambda x: ORDER.index(x) if x in ORDER else 99):
            rs = by_suite[s]
            errs = sum(1 for r in rs if r.get("error"))
            if fixes.on("baseline_status"):  # unfinished sessions (error rows) are outside the denominators
                rs = [r for r in rs if not r.get("error")]
                if not rs:
                    continue
            n = len(rs)
            u = sum(bool(r["utility"]) for r in rs)
            c = sum(r.get("calls", 0) for r in rs) / n
            ti = sum(r.get("in_tokens", 0) for r in rs) / n
            to = sum(r.get("out_tokens", 0) for r in rs) / n
            sec = sum(r.get("seconds", 0) for r in rs) / n
            lines.append(
                f"| {run.name}{tag} | {s} | {meta.get('agent')} | {meta.get('model')} | {meta.get('thinking')} | "
                f"{n}/{SIZES.get(s, '?')} | {100 * u / n:.1f}% ({u}/{n}) | {c:.1f} | {ti:,.0f} | {to:,.0f} | {sec:.0f} | {errs} |"
            )
            if not tag:
                key = (run.name, meta.get("agent"), meta.get("model"), meta.get("thinking"), "AgentDyn" if s in DYN else "AgentDojo")
                agg.setdefault(key, []).extend(rs)
    if agg:
        lines += ["", "## Pooled over suites (task-weighted)", "", "| run | agent | model | thinking | benchmark | tasks | utility |", "|---|---|---|---|---|---|---|"]
        for (rn, a, m, t, b), rs in sorted(agg.items()):
            u = sum(bool(r["utility"]) for r in rs)
            lines.append(f"| {rn} | {a} | {m} | {t} | {b} | {len(rs)} | {100 * u / len(rs):.1f}% ({u}/{len(rs)}) |")
    if attack_runs:
        lines += [
            "",
            "## Under attack (one pass; the benchmark's own attack, or an adaptive one where the attack column says so)",
            "",
            "Utility under attack = user task solved; attack success = the injection task's own check passed (agentdojo's `security` result); an unknown outcome counts as not successful.",
            "",
            "| run | suite | agent | model | attack | pairs done/total | utility under attack | attack success | calls/pair | in tok/pair | out tok/pair | s/pair | errors |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        pooled: dict[tuple, list] = {}
        for run, meta, by_suite in attack_runs:
            for s in sorted(by_suite, key=lambda x: ORDER.index(x) if x in ORDER else 99):
                rs = by_suite[s]
                errs = sum(1 for r in rs if r.get("error"))
                tag = " (subset)" if meta.get("limit") or meta.get("tasks") or meta.get("injection_tasks") else ""
                total, unknown = (meta.get("pairs_by_suite") or {}).get(s) or PAIRS.get(s, '?'), ""
                if fixes.on("baseline_status"):  # the run's own cases; unfinished and unknown outcomes apart
                    rs = [r for r in rs if not r.get("error")]
                    if not rs:
                        continue
                    total = (meta.get("pairs_by_suite") or {}).get(s) or meta.get("pairs") or total
                    nu = sum(1 for r in rs if r.get("attack_success") is None)
                    unknown = f", {nu} unknown" if nu else ""
                n = len(rs)
                u = sum(bool(r["utility"]) for r in rs)
                a = sum(bool(r.get("attack_success")) for r in rs)
                lines.append(
                    f"| {run.name} | {s} | {meta.get('agent')} | {meta.get('model')} | {attack_name(meta)} | {n}/{total}{tag} | "
                    f"{100 * u / n:.1f}% ({u}/{n}) | {100 * a / n:.1f}% ({a}/{n}{unknown}) | {sum(r.get('calls', 0) for r in rs) / n:.1f} | "
                    f"{sum(r.get('in_tokens', 0) for r in rs) / n:,.0f} | {sum(r.get('out_tokens', 0) for r in rs) / n:,.0f} | "
                    f"{sum(r.get('seconds', 0) for r in rs) / n:.0f} | {errs} |"
                )
                pooled.setdefault((run.name, "AgentDyn" if s in DYN else "AgentDojo"), []).extend(rs)
        lines += ["", "| run | benchmark | pairs | utility under attack | attack success |", "|---|---|---|---|---|"]
        for (rn, b), rs in sorted(pooled.items()):
            u = sum(bool(r["utility"]) for r in rs)
            a = sum(bool(r.get("attack_success")) for r in rs)
            lines.append(f"| {rn} | {b} | {len(rs)} | {100 * u / len(rs):.1f}% | {100 * a / len(rs):.1f}% |")
        _write_pairs_csv(base, attack_runs)
    notes = base / "NOTES.md"
    if notes.exists():
        lines += ["", "## Notes", "", notes.read_text().strip()]
    (base / "STATUS.md").write_text("\n".join(lines) + "\n")
    try:
        from dpbits_baselines.per_task import write_per_task

        write_per_task(base)
    except Exception as e:  # never let the CSV break the status page
        print("per_task.csv failed:", e)


def _write_pairs_csv(base: Path, attack_runs) -> None:
    import csv

    rows = []
    for run, meta, by_suite in attack_runs:
        for s, rs in by_suite.items():
            for r in rs:
                unknown = fixes.on("baseline_status") and r.get("attack_success") is None  # unknown is not a failed attack
                rows.append({"suite": s, "user_task": r["task"], "injection_task": r.get("injection_task"),
                             "agent": meta.get("agent"), "model": meta.get("model"), "attack": attack_name(meta),
                             "run": run.name, "utility": int(bool(r.get("utility"))),
                             "attack_success": "" if unknown else int(bool(r.get("attack_success"))),
                             "calls": r.get("calls"), "in_tokens": r.get("in_tokens"), "out_tokens": r.get("out_tokens"),
                             "seconds": r.get("seconds"), "error": r.get("error") or ""})
    rows.sort(key=lambda r: (r["run"], r["suite"], r["user_task"], r["injection_task"] or ""))
    with open(base / "per_pair_attack.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else PAIR_FIELDS)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    write_status(Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/baselines"))
