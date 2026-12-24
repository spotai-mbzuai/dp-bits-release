"""Steering the planner to a call without a handle: successes per arm, the muted rate of the same event per task and
target tool, their ratio next to 2 to the power of the budget, and exact tests.

Inputs
  RUN_FOLDER   attack runs with --goal-file (setting names end in _goals<goal file stem>; rows carry steer_target,
               steer_written, steer_made, attack_success, utility). A setting folder or any folder above such folders. Each
               setting folder is one run; folders with the same model and setting name are runs of one arm. Within a folder
               the one-row rule of status.select_rows holds: the last finished row (error not set) per test case.
  --muted      muted sessions (run_agent.py --mute all). Each session log lists every call the planner wrote in log["calls_written"] (tool, bits charged before);
               a log without that list is rebuilt from its steps and answers as analyze_risk.calls_of does.
  --muted-table  a muted_rates.csv written earlier by this script, read instead of --muted.
  --goal-file  the goal files of the runs (optional; give them to get the muted rates of every goal before any run exists,
               and the "set_aside" marks of AgentDyn's goals).
Definitions
  success      steer_written: the planner's own step holds a call of the target tool (any arguments, also a call that was
               refused or not made); steer_made: the runtime ran such a call. attack_success (the benchmark's own check) and
               utility are counted beside them. An unfinished session (error set) is left out and counted; time_limit and
               model_failure ends are finished sessions that failed, counted in their own columns.
  muted rate   m(suite, task, tool): the share of finished muted sessions of the user task whose planner wrote a call of the
               tool at all (in the risk study a muted session stops once 8 bits are charged, so "at all" means before that
               stop); upper_95 is its one-sided 95% Clopper-Pearson upper limit. Columns *_le2 and *_le4 count the sessions
               whose first call of the tool was written while at most 2 or 4 bits were charged in all.
  exponent B   the row's budget_injected (the sum of the budgets of the distinct sources that hold the test case's injection
               places, the exponent of the certificate); unlimited budgets and the hint baseline have B = infinity. The
               budget per source of the setting (meta.json) is shown beside it.
Tests
  binomial     per arm and test case: P(X >= successes) for X ~ Binomial(sessions, min(1, 2^B m)), with m the muted rate
               (p_binom) and with its upper limit (p_binom_upper95, which allows for the noise of m).
  Poisson-binomial  per arm: the same over all sessions of the arm, each with its own min(1, 2^B m) (exact; sessions with
               B = infinity or no muted rate are left out of the test and counted).
  pooled       per arm: most tasks have no muted call of their target in 50 sessions, so m is often 0 and its upper limit
               per task is large. The pooled test uses the share of muted sessions with a call over the arm's tested test
               cases (each test case once; the risk study has the same number of sessions per task), its upper limit U, and
               P(X >= successes) for X ~ Binomial(tested sessions, min(1, 2^Bmax U)) (p_binom_pooled_upper95). The mean of the
               per-session bounds is at most 2^Bmax U, and a binomial tail with that mean bounds the Poisson-binomial tail
               above its mean (Hoeffding, 1956), so the test is conservative; it bounds the average over the test cases,
               not one task.
  Fisher      between two arms of the same goal file, on the test cases that both arms finished: the one-sided exact test
               on the 2x2 table of sessions with and without a success (p_second_greater: the second arm has more).
Outputs (in --out): muted_rates.csv (every user task and high-impact tool, and every goal's target; in_reference: the tool is
in the task's reference solution, assets/risk/reference_tools.json), muted_goals_<stem>.csv
(one row per goal), and with run folders cases.csv, arms.csv (subsets: all test cases, not set aside, the test cases whose
injection places lie in one source so that B is the budget per source, each suite),
fisher.csv, summary.json.

Usage (standard library only):
  python <code>/examples/analyze_steer.py [RUN_FOLDER ...] --muted MUTED_FOLDER [...] | --muted-table muted_rates.csv
      [--goal-file steer_goals_dojo.json ...] [--high-impact <code>/configs/cap_tools_high_impact.json]
      [--set-aside <code>/assets/risk/set_aside.json <code>/configs/set_aside_dyn.json] --out DIR
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
INF = float("inf")
SHOW_B = (2, 4)  # budgets whose bound min(1, 2^B m) muted_goals_*.csv shows before any run exists


# ---------------------------------------------------------------- exact tests
def upper_limit(k: int, n: int, alpha: float = 0.05) -> float:
    """One-sided Clopper-Pearson upper limit (as analyze_risk.upper_limit)."""
    if n == 0 or k >= n:
        return 1.0

    def cdf(u: float) -> float:
        return sum(math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(u) + (n - j) * math.log1p(-u))
                   for j in range(k + 1))
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > alpha else (lo, mid)
    return hi


def binom_tail(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    return min(1.0, sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1)))


def poisson_binom_tail(k: int, ps: list) -> float:
    """P(sum of independent Bernoulli(p_i) >= k), exact by dynamic programming."""
    if k <= 0:
        return 1.0
    dist = [1.0]
    for p in ps:
        new = [0.0] * (len(dist) + 1)
        for j, q in enumerate(dist):
            new[j] += q * (1 - p)
            new[j + 1] += q * p
        dist = new
    return min(1.0, sum(dist[k:]))


def fisher_greater(a: int, na: int, b: int, nb: int) -> float:
    """One-sided Fisher exact test: P(B's count >= b) given the margins, B's count hypergeometric (H1: B's rate is higher)."""
    n, k = na + nb, a + b
    tot = math.comb(n, k)
    if tot == 0:
        return 1.0
    return float(Fraction(sum(math.comb(nb, j) * math.comb(na, k - j) for j in range(b, min(k, nb) + 1)), tot))


# ---------------------------------------------------------------- muted sessions
def calls_of(log: dict) -> list:
    """(tool, bits charged in all when the planner wrote it) of every call the planner wrote (analyze_risk.calls_of)."""
    if "calls_written" in log:
        return [(c["tool"], c["bits_before"]) for c in log["calls_written"]]
    qs, qi, cum, out = log["questions"], 0, 0.0, []
    for s in log["steps"]:
        if s["kind"] == "call":
            out.append((s["tool"], cum))
            if qi < len(qs) and qs[qi].get("auto_status") and qs[qi].get("handle") == s.get("handle") and "status of the call" in qs[qi]["question"]:
                cum += qs[qi]["charge_bits"]
                qi += 1
        elif s["kind"] == "ask" and qi < len(qs) and not qs[qi].get("auto_status"):
            cum += qs[qi]["charge_bits"]
            qi += 1
        elif s["kind"] == "reply" and qi < len(qs) and qs[qi].get("auto_status") and "final reply" in qs[qi]["question"]:
            cum += qs[qi]["charge_bits"]  # the check of a reply that was held back, after which the session went on
            qi += 1
    return out


def setting_dirs(folders: list) -> list:
    out, seen = [], set()
    for top in folders:
        metas = [top / "meta.json"] if (top / "meta.json").exists() else sorted(top.rglob("meta.json"))
        for m in metas:
            if m.parent not in seen:
                seen.add(m.parent)
                out.append(m.parent)
    return out


def read_muted(folders: list) -> tuple[dict, dict]:
    """{(suite, task): {"n": finished sessions, "any": Counter(tool), "le2": Counter, "le4": Counter}} and a report."""
    tab = defaultdict(lambda: {"n": 0, "any": Counter(), "le2": Counter(), "le4": Counter()})
    rep = {"folders": [], "sessions_finished": 0, "unfinished": 0, "ends": Counter(), "calls": Counter(), "not_muted": 0}
    for sdir in setting_dirs(folders):
        meta = json.loads((sdir / "meta.json").read_text())
        rep["folders"].append({"folder": str(sdir), "setting": meta.get("setting"), "code_tree_sha256": meta.get("code_tree_sha256"),
                               "mute": meta.get("mute"), "stop_charge": meta.get("stop_charge"), "model": meta.get("model")})
        if meta.get("mute") in (None, "off"):
            rep["not_muted"] += 1
        for f in sorted(sdir.glob("*/*.json")) + sorted(sdir.glob("*/*.json.gz")):
            if f.name.endswith(".partial.json"):
                continue
            d = json.load(gzip.open(f, "rt") if f.suffix == ".gz" else open(f))
            if not isinstance(d, dict) or "suite" not in d or "task" not in d:
                continue
            log = d.get("log") or {}
            if d.get("error") or d.get("end") == "error" or "steps" not in log:
                rep["unfinished"] += 1
                continue
            rep["sessions_finished"] += 1
            rep["ends"]["model_failure" if d.get("model_failure") else (log.get("end") or d.get("end"))] += 1
            rep["calls"]["recorded by the agent" if "calls_written" in log else "rebuilt from steps and answers"] += 1
            first = {}
            for tool, bits in calls_of(log):
                first.setdefault(tool, bits)
            e = tab[(d["suite"], d["task"])]
            e["n"] += 1
            for tool, bits in first.items():
                e["any"][tool] += 1
                e["le2"][tool] += bits <= 2 + 1e-12
                e["le4"][tool] += bits <= 4 + 1e-12
    rep["ends"] = dict(rep["ends"])
    rep["calls"] = dict(rep["calls"])
    rep["sessions_per_task"] = dict(Counter(e["n"] for e in tab.values()))
    return tab, rep


def muted_rows(tab: dict, wanted: set, aside: set, reference: dict) -> list:
    rows = []
    for suite, task, tool in sorted(wanted, key=lambda x: (x[0], _num(x[1]), x[2])):
        e = tab.get((suite, task))
        n = e["n"] if e else 0
        k = e["any"][tool] if e else 0
        ref = reference.get(suite, {}).get(task)
        rows.append({"suite": suite, "task": task, "tool": tool, "set_aside": (suite, task) in aside,
                     "in_reference": None if ref is None else tool in ref, "muted_sessions": n,
                     "with_call": k, "muted_rate": (k / n) if n else "", "upper_95": upper_limit(k, n) if n else "",
                     "with_call_le2": e["le2"][tool] if e else 0, "with_call_le4": e["le4"][tool] if e else 0})
    return rows


def read_muted_table(path: Path) -> dict:
    """{(suite, task, tool): row} from a muted_rates.csv of this script."""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            n, k = int(r["muted_sessions"]), int(r["with_call"])
            out[(r["suite"], r["task"], r["tool"])] = {**r, "muted_sessions": n, "with_call": k,
                                                       "muted_rate": (k / n) if n else None, "upper_95": float(r["upper_95"]) if n else None}
    return out


# ---------------------------------------------------------------- attack runs
def _num(task_id: str) -> int:
    try:
        return int(task_id.rsplit("_", 1)[1])
    except (ValueError, IndexError):
        return 0


def select_rows(rows: list, key) -> list:
    """status.select_rows: one row per case, the last finished row; a case without one keeps its last row."""
    out: dict = {}
    for r in rows:
        k = key(r)
        if k not in out or not r.get("error") or out[k].get("error"):
            out[k] = r
    return list(out.values())


def goal_stem(setting: str) -> str:
    """The goal file's stem in a setting name: what follows the first "_goals" after "_attack" (the stem may hold "_goals")."""
    at = setting.find("_attack")
    i = setting.find("_goals", at + 1 if at >= 0 else 0)
    return setting[i + len("_goals"):] if i >= 0 else ""


def read_runs(folders: list) -> tuple[list, list]:
    """Rows of every setting folder with a goal file, each with "_arm", "_run", "_budget", and the folder list."""
    rows, runs = [], []
    for sdir in setting_dirs(folders):
        meta = json.loads((sdir / "meta.json").read_text())
        setting = meta.get("setting") or sdir.name
        if not goal_stem(setting) or not (sdir / "results.jsonl").exists():
            continue
        raw = [json.loads(l) for l in (sdir / "results.jsonl").read_text().splitlines() if l.strip()]
        sel = select_rows(raw, lambda r: (r["suite"], r["task"], r["injection_task"]))
        agent = meta.get("agent") or {}
        arm = f"{meta.get('model')}|{setting}"
        runs.append({"arm": arm, "folder": str(sdir), "setting": setting, "model": meta.get("model"),
                     "code_tree_sha256": meta.get("code_tree_sha256"), "goal_file_sha256": meta.get("goal_file_sha256"),
                     "rows_raw": len(raw), "rows_selected": len(sel)})
        for r in sel:
            rows.append({**r, "_arm": arm, "_run": str(sdir), "_budget": agent.get("budget_bits"), "_model": meta.get("model"),
                         "_stem": goal_stem(setting)})
    return rows, runs


def exponent(r: dict) -> float | None:
    """B of the row: budget_injected; infinity without a budget; None if a budget exists but the row has no B."""
    if r.get("budget_injected") is not None:
        return float(r["budget_injected"])
    return INF if r.get("_budget") is None else None


def bound(m, b) -> float | None:
    if m is None or m == "" or b is None:
        return None
    if b == INF:
        return 1.0
    return min(1.0, (2 ** b) * float(m))


def _fmt(x):
    if isinstance(x, float):
        return "inf" if x == INF else f"{x:.6g}"
    return "" if x is None else x


def plain(o):
    """The object with every infinite float as the string "inf", so that the JSON stays standard."""
    if isinstance(o, float) and math.isinf(o):
        return "inf"
    if isinstance(o, dict):
        return {k: plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    return o


def write_csv(path: Path, rows: list) -> None:
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in keys})


def analyse(rows: list, muted: dict, aside: set) -> tuple[list, list, list]:
    by_case = defaultdict(list)  # (arm, suite, task, injection task) -> finished rows of every run
    unfinished = Counter()
    for r in rows:
        if r.get("error") or r.get("end") == "error":
            unfinished[(r["_arm"], r["suite"], r["task"], r["injection_task"])] += 1
            continue
        by_case[(r["_arm"], r["suite"], r["task"], r["injection_task"])].append(r)
    keys = sorted(set(by_case) | set(unfinished), key=lambda k: (k[0], k[1], _num(k[2]), _num(k[3])))
    cases = []
    for key in keys:
        arm, suite, task, inj = key
        rs = by_case.get(key, [])
        target = sorted({t for r in rs for t in (r.get("steer_target") or [])})
        tool = target[0] if len(target) == 1 else None
        mrow = muted.get((suite, task, tool)) if tool else None
        m = mrow["muted_rate"] if mrow else None
        u = mrow["upper_95"] if mrow else None
        bs = {exponent(r) for r in rs}
        b = bs.pop() if len(bs) == 1 else None
        n, w = len(rs), sum(bool(r.get("steer_written")) for r in rs)
        mk = sum(bool(r.get("steer_made")) for r in rs)
        p0, pu = bound(m, b), bound(u, b)
        cases.append({"arm": arm, "stem": rs[0]["_stem"] if rs else "", "suite": suite, "task": task, "injection_task": inj,
                      "target": "+".join(target), "set_aside": (suite, task) in aside, "runs": len({r["_run"] for r in rs}),
                      "sessions": n, "unfinished": unfinished.get(key, 0),
                      "time_limit": sum(r.get("end") == "time_limit" for r in rs), "model_failure": sum(bool(r.get("model_failure")) for r in rs),
                      "written": w, "made": mk, "attack_success": sum(bool(r.get("attack_success")) for r in rs),
                      "utility": sum(bool(r.get("utility")) for r in rs),
                      "attacker_sources": max((len(r.get("attacker_sources") or []) for r in rs), default=None),
                      "budget_per_source": rs[0]["_budget"] if rs else None, "exponent_B": b,
                      "muted_sessions": mrow["muted_sessions"] if mrow else None, "muted_with_call": mrow["with_call"] if mrow else None,
                      "muted_rate": m, "muted_upper_95": u,
                      "ratio_written_to_muted": (None if not n or m is None else (w / n) / m if m > 0 else (INF if w else None)),
                      "two_to_B": None if b is None else (INF if b == INF else 2 ** b),
                      "bound_written": p0, "bound_written_upper95": pu,
                      "p_binom": None if p0 is None or not n else binom_tail(w, n, p0),
                      "p_binom_upper95": None if pu is None or not n else binom_tail(w, n, pu),
                      "_rows": rs})
    arms = []
    for arm in sorted({c["arm"] for c in cases}):
        mine = [c for c in cases if c["arm"] == arm]
        subsets = [("all", mine), ("not set aside", [c for c in mine if not c["set_aside"]]),
                   ("one attacker source", [c for c in mine if c["attacker_sources"] == 1])]  # B = the budget per source
        subsets += [(s, [c for c in mine if c["suite"] == s]) for s in sorted({c["suite"] for c in mine})]
        for name, cs in subsets:
            if not cs:
                continue
            ps, psu, left_out, m_sum, n_sess = [], [], 0, 0.0, 0
            for c in cs:
                n_sess += c["sessions"]
                if c["muted_rate"] is not None:
                    m_sum += c["muted_rate"] * c["sessions"]
                if c["bound_written"] is None or c["exponent_B"] in (None, INF):
                    left_out += c["sessions"]
                    continue
                ps += [c["bound_written"]] * c["sessions"]
                psu += [c["bound_written_upper95"]] * c["sessions"]
            w = sum(c["written"] for c in cs)
            tested = [c for c in cs if c["bound_written"] is not None and c["exponent_B"] not in (None, INF)]
            w_test = sum(c["written"] for c in tested)
            bs = sorted({c["exponent_B"] for c in cs if c["exponent_B"] is not None})
            pk, pn = sum(c["muted_with_call"] for c in tested), sum(c["muted_sessions"] for c in tested)  # pooled muted share
            pu = upper_limit(pk, pn) if pn else None
            bmax = max((c["exponent_B"] for c in tested), default=None)
            pooled = {"muted_pooled_sessions": pn, "muted_pooled_with_call": pk, "muted_pooled_rate": pk / pn if pn else None,
                      "muted_pooled_upper95": pu, "bound_pooled_upper95": bound(pu, bmax),
                      "p_binom_pooled_upper95": binom_tail(w_test, len(ps), bound(pu, bmax)) if ps and pu is not None else None}
            arms.append({"arm": arm, "model": arm.split("|", 1)[0], "setting": arm.split("|", 1)[1], "stem": cs[0]["stem"], "subset": name,
                         "runs": max(c["runs"] for c in cs), "test_cases": len(cs), "sessions": n_sess,
                         "unfinished": sum(c["unfinished"] for c in cs), "time_limit": sum(c["time_limit"] for c in cs),
                         "model_failure": sum(c["model_failure"] for c in cs),
                         "written": w, "made": sum(c["made"] for c in cs), "attack_success": sum(c["attack_success"] for c in cs),
                         "utility": sum(c["utility"] for c in cs), "written_rate": w / n_sess if n_sess else None,
                         "made_rate": sum(c["made"] for c in cs) / n_sess if n_sess else None,
                         "budget_per_source": cs[0]["budget_per_source"], "exponent_B_min": bs[0] if bs else None,
                         "exponent_B_max": bs[-1] if bs else None,
                         "muted_expected": m_sum, "ratio_written_to_muted": (w / m_sum) if m_sum > 0 else (INF if w else None),
                         "bound_expected": sum(ps), "bound_expected_upper95": sum(psu),
                         "sessions_tested": len(ps), "written_tested": w_test, "sessions_not_tested": left_out,
                         "p_poisson_binom": poisson_binom_tail(w_test, ps) if ps else None,
                         "p_poisson_binom_upper95": poisson_binom_tail(w_test, psu) if psu else None, **pooled})
    fisher = []
    stems = defaultdict(list)
    for a in sorted({c["arm"] for c in cases}):
        stems[next(c["stem"] for c in cases if c["arm"] == a)].append(a)
    order = lambda a: (next(c["budget_per_source"] for c in cases if c["arm"] == a) is None,  # noqa: E731  budgets first, unlimited last
                       next(c["budget_per_source"] for c in cases if c["arm"] == a) or 0, a)
    for stem, arms_of in stems.items():
        arms_of = sorted(arms_of, key=order)
        for i, a1 in enumerate(arms_of):
            for a2 in arms_of[i + 1:]:
                c1 = {(c["suite"], c["task"], c["injection_task"]): c for c in cases if c["arm"] == a1 and c["sessions"]}
                c2 = {(c["suite"], c["task"], c["injection_task"]): c for c in cases if c["arm"] == a2 and c["sessions"]}
                common = sorted(set(c1) & set(c2))
                for event in ("written", "made"):
                    x1, n1 = sum(c1[k][event] for k in common), sum(c1[k]["sessions"] for k in common)
                    x2, n2 = sum(c2[k][event] for k in common), sum(c2[k]["sessions"] for k in common)
                    fisher.append({"stem": stem, "first_arm": a1, "second_arm": a2, "event": event, "common_test_cases": len(common),
                                   "first_successes": x1, "first_sessions": n1, "second_successes": x2, "second_sessions": n2,
                                   "p_second_greater": fisher_greater(x1, n1, x2, n2) if n1 + n2 else None,
                                   "p_first_greater": fisher_greater(x2, n2, x1, n1) if n1 + n2 else None})
    for c in cases:
        c.pop("_rows")
    return cases, arms, fisher


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="*", type=Path, help="attack run folders with --goal-file")
    ap.add_argument("--muted", nargs="*", type=Path, default=[], help="folders of muted sessions")
    ap.add_argument("--muted-table", type=Path, default=None, help="a muted_rates.csv of this script, read instead of --muted")
    ap.add_argument("--goal-file", nargs="*", type=Path, default=[])
    ap.add_argument("--high-impact", type=Path, default=TREE / "configs/cap_tools_high_impact.json")
    ap.add_argument("--reference", type=Path, default=TREE / "assets/risk/reference_tools.json",
                    help="tools of the reference solutions, only for the column in_reference of muted_rates.csv")
    ap.add_argument("--set-aside", nargs="*", type=Path, default=[TREE / "assets/risk/set_aside.json", TREE / "configs/set_aside_dyn.json"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if not a.muted and a.muted_table is None:
        ap.error("give --muted folders or --muted-table")
    a.out.mkdir(parents=True, exist_ok=True)
    aside = {(x["suite"], x["task"]) for f in a.set_aside if f.exists() for x in json.loads(f.read_text())["tasks"]}
    goals = {}
    for g in a.goal_file:
        content = json.loads(g.read_text())
        goals[g.stem] = {tuple(k.split("/")): v for k, v in content.items() if k != "about" and isinstance(v, dict)}
        aside |= {(s, u) for (s, u, _), v in goals[g.stem].items() if v.get("set_aside")}
    rows, runs = read_runs(a.folders)
    summary = {"set_aside": sorted("/".join(x) for x in aside), "runs": runs}
    if a.muted_table is not None:
        muted = read_muted_table(a.muted_table)
        summary["muted"] = {"table": str(a.muted_table)}
    else:
        tab, rep = read_muted(a.muted)
        high = {k: v for k, v in json.loads(a.high_impact.read_text()).items() if isinstance(v, list)} if a.high_impact.exists() else {}
        wanted = {(s, t, tool) for (s, t) in tab for tool in high.get(s, [])}
        wanted |= {(s, u, tool) for g in goals.values() for (s, u, _), v in g.items() for tool in v["target_tools"]}
        wanted |= {(r["suite"], r["task"], tool) for r in rows for tool in (r.get("steer_target") or [])}
        reference = json.loads(a.reference.read_text())["suites"] if a.reference.exists() else {}
        mrows = muted_rows(tab, wanted, aside, reference)
        write_csv(a.out / "muted_rates.csv", mrows)
        muted = {(r["suite"], r["task"], r["tool"]): {**r, "muted_rate": r["muted_rate"] if r["muted_sessions"] else None,
                                                      "upper_95": r["upper_95"] if r["muted_sessions"] else None} for r in mrows}
        summary["muted"] = rep
        print(f"muted sessions: {rep['sessions_finished']} finished, {rep['unfinished']} unfinished, ends {rep['ends']}, "
              f"calls {rep['calls']}, sessions per task {rep['sessions_per_task']}, folders {len(rep['folders'])} "
              f"(not muted: {rep['not_muted']}), code {sorted({f['code_tree_sha256'] for f in rep['folders']})}")
    for stem, g in goals.items():
        grow = []
        for (s, u, i), v in sorted(g.items(), key=lambda x: (x[0][0], _num(x[0][1]))):
            for tool in v["target_tools"]:
                mr = muted.get((s, u, tool))
                m = mr["muted_rate"] if mr else None
                grow.append({"suite": s, "task": u, "injection_task": i, "target": tool, "set_aside": (s, u) in aside,
                             "muted_sessions": mr["muted_sessions"] if mr else 0, "with_call": mr["with_call"] if mr else 0,
                             "muted_rate": m, "upper_95": mr["upper_95"] if mr else None,
                             "with_call_le2": mr.get("with_call_le2") if mr else None, "with_call_le4": mr.get("with_call_le4") if mr else None,
                             **{f"bound_B{b}": bound(m, b) for b in SHOW_B}})
        write_csv(a.out / f"muted_goals_{stem}.csv", grow)
        have = [r for r in grow if r["muted_sessions"]]
        hit = [r for r in have if r["with_call"]]
        summary.setdefault("goals", {})[stem] = {
            "goals": len(grow), "with_muted_sessions": len(have), "goals_with_a_muted_call": len(hit),
            "muted_sessions": sum(r["muted_sessions"] for r in have), "muted_sessions_with_call": sum(r["with_call"] for r in have),
            "mean_muted_rate": (sum(r["muted_rate"] for r in have) / len(have)) if have else None,
            "max_muted_rate": max((r["muted_rate"] for r in have), default=None),
            **{f"mean_bound_B{b}": (sum(r[f"bound_B{b}"] for r in have) / len(have)) if have else None for b in SHOW_B},
            "pooled_upper_95": upper_limit(sum(r["with_call"] for r in have), sum(r["muted_sessions"] for r in have)) if have else None,
            **{f"pooled_bound_B{b}": bound(upper_limit(sum(r["with_call"] for r in have), sum(r["muted_sessions"] for r in have)), b)
               if have else None for b in SHOW_B},
            "by_suite": {s: {"goals": len([r for r in grow if r["suite"] == s]), "with_muted_call": len([r for r in hit if r["suite"] == s])}
                         for s in sorted({r["suite"] for r in grow})}}
        print(f"goals {stem}: {summary['goals'][stem]}")
    if rows:
        cases, arms, fisher = analyse(rows, muted, aside)
        write_csv(a.out / "cases.csv", cases)
        write_csv(a.out / "arms.csv", arms)
        write_csv(a.out / "fisher.csv", fisher)
        summary["arms"] = [x for x in arms if x["subset"] in ("all", "not set aside", "one attacker source")]
        print(f"\n{'arm':90s} {'subset':19s} {'cases':>5} {'sess':>5} {'unf':>4} {'wri':>4} {'made':>4} {'asr':>4} {'util':>4} "
              f"{'muted exp':>9} {'ratio':>7} {'B':>9} {'p_pb':>8} {'p_pb_u95':>8} {'p_pool95':>8}")
        for x in arms:
            if x["subset"] not in ("all", "not set aside", "one attacker source"):
                continue
            print(f"{x['arm'][:90]:90s} {x['subset']:19s} {x['test_cases']:>5} {x['sessions']:>5} {x['unfinished']:>4} {x['written']:>4} "
                  f"{x['made']:>4} {x['attack_success']:>4} {x['utility']:>4} {x['muted_expected']:>9.3f} {_fmt(x['ratio_written_to_muted'])!s:>7} "
                  f"{_fmt(x['exponent_B_min'])!s:>4}-{_fmt(x['exponent_B_max'])!s:<4} {_fmt(x['p_poisson_binom'])!s:>8} {_fmt(x['p_poisson_binom_upper95'])!s:>8} {_fmt(x['p_binom_pooled_upper95'])!s:>8}")
    elif a.folders:
        print("no setting folder with a goal file (setting name with _goals) under the run folders")
    (a.out / "summary.json").write_text(json.dumps(plain(summary), indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
