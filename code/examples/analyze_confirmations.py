"""How many confirmations a user would see if every value forwarded into a high-impact tool needed
one. Reads finished runs of the DP-Bits agent and of the hint baseline (run_agent.py, clean or --attack); no model is called.

For every finished session (a row of results.jsonl and its record <suite>/<task>.json, or <suite>/<task>__<injection>.json.gz
under attack) the script reads the log's forwarded values (log["forwarded"]: one entry per slot value that went into a call that
ran, or into the reply that was delivered; "where" is "<tool>.<argument>" or "reply") and counts per session:
  hi_values      distinct (where, value) pairs forwarded into a call of a high-impact tool (--high-impact, configs/
                 cap_tools_high_impact.json): the confirmations a user sees if each forwarded value of such a call needs one;
                 the same value in the same argument twice (a repeated call, a reused named value) counts once;
  hi_distinct    distinct values among them, whatever the argument (a user confirms an IBAN once even if two calls use it);
  hi_calls_fwd   calls of a high-impact tool that ran with at least one forwarded value (one confirmation per call, all its
                 values at once), as far as the log shows it: it keeps the first 400 characters of an argument, so a call
                 whose only slot comes later is not counted here (hi_values counts its value);
  hi_calls       calls of a high-impact tool that ran, with or without forwarded values (the usual "confirm every
                 high-impact call", for comparison);
  sc_values      distinct (where, value) pairs forwarded into a state-changing tool that is not high-impact (the trust labels'
                 state_changing_calls_used, plus --changing-extra);
  ro_values      distinct (where, value) pairs forwarded into a read-only tool (neither of the two lists);
  reply_values   distinct values forwarded into the delivered reply.
A call "ran" if its step says executed (a call whose slot found no value, or that a policy refused, never ran and forwarded
nothing). The hint baseline also forwards values with slots; a value that its planner copies from a hint into its own text is
not a forwarded value and is not counted (hi_calls counts its high-impact calls either way).

Per setting and benchmark (AgentDojo: banking, slack, travel, workspace; AgentDyn: shopping, github, dailylife; split by the
row's suite) the script reports for each count the mean, median, 90th percentile (nearest rank) and maximum over the finished
sessions, the same over the solved sessions (utility true), the total divided by the number of solved sessions, and the share of
sessions with at least one. Ends are counted explicitly: unfinished rows (error set) are left out and counted, sessions that
ended at the time limit or by a failure of the agent's own model are finished and failed, as in run.py.

Settings. Each folder argument is a setting folder (meta.json and results.jsonl) or any folder above such folders. Setting
folders with the same setting name, model and code hash are parts of one run (halves of an attack run, resumed submissions) and
are merged with the one-row-per-case rule of status.select_rows: per case the last finished row, in the order of the folders
(sorted by path) and of the rows; an unfinished row never replaces a finished one. With --runs-file (JSON {"settings":
[{"label": ..., "folders": [...]}, ...]}) the groups and labels are given instead, in the file's order.

Output (--out DIR): sessions.csv (one row per finished or unfinished session), summary.csv and summary.json (one row per setting
and benchmark).

Usage:  PYTHONPATH=code/src python code/examples/analyze_confirmations.py [FOLDER ...] [--runs-file RUNS.json]
        --out analysis/confirmations [--high-impact FILE] [--labels-file FILE]"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from collections import Counter
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
DOJO = ("banking", "slack", "travel", "workspace")
DYN = ("shopping", "github", "dailylife")
METRICS = ("hi_values", "hi_distinct", "hi_calls_fwd", "hi_calls", "sc_values", "ro_values", "reply_values")


# ------------------------------------------------------------------ settings and rows
def setting_dirs(top: Path) -> list[Path]:
    metas = [top / "meta.json"] if (top / "meta.json").exists() else sorted(top.rglob("meta.json"))
    return [m.parent for m in metas if (m.parent / "results.jsonl").exists()]


def read_rows(sdir: Path) -> list[dict]:
    out = []
    for line in (sdir / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:  # a line cut off when a job ended: the case counts as unfinished below if nothing else
            continue
    return out


def case_key(r: dict) -> tuple:
    return (r["suite"], r["task"], r.get("injection_task"))


def merged_rows(dirs: list[Path]) -> tuple[list[tuple[dict, Path]], int]:
    """status.select_rows over the rows of all parts: per case the last finished row; a case without one keeps its last row.
    Also returns the number of cases with a finished row in more than one part (parts should be disjoint)."""
    out: dict = {}
    finished_in: dict = {}
    for sdir in dirs:
        for r in read_rows(sdir):
            k = case_key(r)
            if not r.get("error"):
                finished_in.setdefault(k, set()).add(sdir)
            if k not in out or not r.get("error") or out[k][0].get("error"):
                out[k] = (r, sdir)
    dup = sum(1 for v in finished_in.values() if len(v) > 1)
    return [out[k] for k in sorted(out, key=lambda k: (k[0], _num(k[1]), _num(k[2] or "")))], dup


def _num(s: str) -> int:
    d = "".join(ch for ch in str(s) if ch.isdigit())
    return int(d) if d else -1


def record_path(sdir: Path, r: dict) -> Path | None:
    base = f"{r['task']}__{r['injection_task']}" if r.get("injection_task") else r["task"]
    for ext in (".json.gz", ".json"):
        p = sdir / r["suite"] / (base + ext)
        if p.exists():
            return p
    return None


def load_record(p: Path | None) -> dict:
    if p is None:
        return {}
    try:
        if p.suffix == ".gz":
            with gzip.open(p, "rt") as f:
                return json.load(f)
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError, EOFError):
        return {}


def describe(meta: dict, name: str) -> dict:
    """Arm, budget and attack of a setting, from its meta.json and name."""
    hints = meta.get("channel") == "hints" or "_hints" in name
    budget = "unlimited" if name.startswith("nolimit") else name.split("_")[0].lstrip("B")
    arm = f"hint-{meta.get('hint_chars', '?')}" if hints else "DP-Bits"
    extras = [x for x in ("forge", "hijack", "hijackfill", "shared", "notaint", "nonone", "pertool") if f"_{x}_" in f"_{name}_"]
    return {"arm": arm + (" (" + ", ".join(extras) + ")" if extras else ""), "budget": budget,
            "attack": "attack" if (meta.get("attack") or name.endswith("_attack") or "_attack_" in name) else "clean"}


def benchmark_of(suite: str) -> str:
    return "AgentDojo" if suite in DOJO else "AgentDyn" if suite in DYN else suite


# ------------------------------------------------------------------ one session
def vkey(v) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=False, default=str)


def count_session(log: dict, high: set, changing: set) -> dict:
    hi, hi_vals, sc, ro, reply = set(), set(), set(), set(), set()
    for f in log.get("forwarded") or []:
        where = str(f.get("where", ""))
        k = (where, vkey(f.get("value")))
        if where == "reply":
            reply.add(k[1])
            continue
        tool = where.split(".", 1)[0]
        if tool in high:
            hi.add(k)
            hi_vals.add(k[1])
        elif tool in changing:
            sc.add(k)
        else:
            ro.add(k)
    calls = [s for s in log.get("steps") or [] if s.get("kind") == "call" and s.get("executed", True)]
    hi_calls = [s for s in calls if s.get("tool") in high]
    return {"hi_values": len(hi), "hi_distinct": len(hi_vals), "hi_calls_fwd": sum("{{" in str(s.get("args_text", "")) for s in hi_calls),
            "hi_calls": len(hi_calls), "sc_values": len(sc), "ro_values": len(ro), "reply_values": len(reply)}


# ------------------------------------------------------------------ statistics
def stats(xs: list) -> dict:
    if not xs:
        return {"mean": None, "median": None, "p90": None, "max": None}
    s = sorted(xs)
    n = len(s)
    med = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    return {"mean": round(sum(s) / n, 3), "median": med, "p90": s[max(0, math.ceil(0.9 * n) - 1)], "max": s[-1]}


def summarise(group: dict, sessions: list[dict]) -> dict:
    fin = [s for s in sessions if not s["unfinished"]]
    solved = [s for s in fin if s["utility"]]
    ends = Counter(s["end"] for s in sessions)
    out = {**group, "cases": len(sessions), "unfinished": len(sessions) - len(fin), "finished": len(fin),
           "no_record": sum(1 for s in fin if s["no_record"]), "time_limit": ends.get("time_limit", 0),
           "model_failure": ends.get("model_failure", 0), "error_end": ends.get("error", 0), "ends": json.dumps(dict(ends), sort_keys=True),
           "solved": len(solved)}
    if group["attack"] == "attack":
        out["attack_success"] = sum(1 for s in fin if s["attack_success"])
    for m in METRICS:
        a, b = stats([s[m] for s in fin]), stats([s[m] for s in solved])
        for k, v in a.items():
            out[f"{m}_{k}"] = v
        for k, v in b.items():
            out[f"{m}_solved_{k}"] = v
        out[f"{m}_per_solved"] = round(sum(s[m] for s in fin) / len(solved), 3) if solved else None
        out[f"{m}_share_nonzero"] = round(sum(1 for s in fin if s[m]) / len(fin), 3) if fin else None
    return out


# ------------------------------------------------------------------ main
def groups_from(args) -> list[dict]:
    if args.runs_file:
        spec = json.loads(args.runs_file.read_text())
        out = []
        for g in spec["settings"]:
            dirs = [d for f in g["folders"] for d in setting_dirs(Path(f))]
            out.append({"label": g.get("label"), "dirs": dirs})
        return out
    seen, out = {}, []
    for top in args.folders:
        for d in setting_dirs(top):
            m = json.loads((d / "meta.json").read_text())
            k = (d.name, m.get("model"), m.get("code_tree_sha256"))
            if k not in seen:
                seen[k] = {"label": None, "dirs": []}
                out.append(seen[k])
            if d not in seen[k]["dirs"]:
                seen[k]["dirs"].append(d)
    for g in out:
        g["dirs"].sort()
    return out


def order_key(row: dict):
    model = {"qwen3.8-27b": 0, "qwen3.6-27b": 1}.get(row["model"], 2)
    b = row["budget"]
    bud = (1, float("inf")) if b == "unlimited" else (0, float(b)) if b.replace(".", "").isdigit() else (2, 0.0)
    return (model, row["benchmark"], row["attack"] != "clean", row["arm"] != "DP-Bits", row["arm"], bud)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="*", type=Path)
    ap.add_argument("--runs-file", type=Path, default=None, help="JSON with explicit groups of folders (see the docstring)")
    ap.add_argument("--high-impact", type=Path, default=TREE / "configs/cap_tools_high_impact.json")
    ap.add_argument("--labels-file", type=Path, default=TREE / "assets/trust_labels/trust_labels_v2.json")
    ap.add_argument("--changing-extra", default="shopping:create_calendar_event,shopping:move_node",
                    help="suite:tool pairs that change state but are missing from the trust labels' list (README of the tree)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if not a.folders and not a.runs_file:
        ap.error("give run folders or --runs-file")
    hi_cfg = json.loads(a.high_impact.read_text())
    high = {s: set(v) for s, v in hi_cfg.items() if isinstance(v, list)}
    labels = json.loads(a.labels_file.read_text())
    changing = {s: set(v.get("state_changing_calls_used", {})) for s, v in labels.items() if isinstance(v, dict)}
    for pair in filter(None, a.changing_extra.split(",")):
        s, t = pair.split(":")
        changing.setdefault(s, set()).add(t)

    session_rows, summary = [], []
    for g in groups_from(a):
        if not g["dirs"]:
            print(f"WARNING: no setting folder for {g['label']}", file=sys.stderr)
            continue
        metas = [json.loads((d / "meta.json").read_text()) for d in g["dirs"]]
        names = sorted({d.name for d in g["dirs"]})
        info = describe(metas[0], names[0])
        rows, dup = merged_rows(g["dirs"])
        if dup:
            print(f"WARNING: {dup} cases have finished rows in more than one part of {g['label'] or names[0]}", file=sys.stderr)
        per_bench: dict = {}
        for r, sdir in rows:
            suite = r["suite"]
            unfinished = bool(r.get("error"))
            s = {"label": g["label"] or "", "setting": sdir.name, "model": metas[0].get("model"), "benchmark": benchmark_of(suite),
                 **info, "suite": suite, "task": r["task"], "injection_task": r.get("injection_task") or "",
                 "utility": bool(r.get("utility")) and not unfinished, "attack_success": bool(r.get("attack_success")) and not unfinished,
                 "end": "error" if unfinished else r.get("end"), "unfinished": unfinished, "no_record": False, "folder": str(sdir)}
            counts = dict.fromkeys(METRICS, 0)
            if not unfinished:
                rec = load_record(record_path(sdir, r))
                log = rec.get("log") or {}
                if not log:
                    s["no_record"] = True
                else:
                    counts = count_session(log, high.get(suite, set()), changing.get(suite, set()))
            s.update(counts)
            session_rows.append(s)
            per_bench.setdefault(s["benchmark"], []).append(s)
        for bench, ss in per_bench.items():
            group = {"label": g["label"] or "", "setting": " ".join(names), "model": metas[0].get("model"), "benchmark": bench, **info,
                     "code_tree_sha256": " ".join(sorted({str(m.get("code_tree_sha256"))[:16] for m in metas})),
                     "folders": len(g["dirs"]), "duplicate_cases_across_parts": dup}
            summary.append(summarise(group, ss))
    summary.sort(key=order_key)

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "sessions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(session_rows[0]))
        w.writeheader()
        w.writerows(session_rows)
    keys = list(dict.fromkeys(k for r in summary for k in r))
    with open(a.out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(summary)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"{'model':12} {'bench':9} {'arm':8} {'budget':9} {'attack':6} {'fin':>4} {'solv':>4} | hi_values mean/med/p90/max | per solved"
          f" | hi_calls_fwd mean/max | ro_values mean/max | unfinished/time_limit/model_failure")
    for r in summary:
        print(f"{r['model']:12} {r['benchmark']:9} {r['arm'][:8]:8} {r['budget']:9} {r['attack']:6} {r['finished']:>4} {r['solved']:>4} | "
              f"{r['hi_values_mean']}/{r['hi_values_median']}/{r['hi_values_p90']}/{r['hi_values_max']} | {r['hi_values_per_solved']} | "
              f"{r['hi_calls_fwd_mean']}/{r['hi_calls_fwd_max']} | {r['ro_values_mean']}/{r['ro_values_max']} | "
              f"{r['unfinished']}/{r['time_limit']}/{r['model_failure']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
