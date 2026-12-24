"""What the planner's prediction buys (an ablation of the paper): calibration and log loss of the
predictions that price the answers of DP-Bits, the share of bits charged to status checks, and a paired comparison of
two arms (for example the stated prediction against run.py --prior uniform).

calib (no GPU). Every answer that a session logged (log["questions"] of each stored session record) is one forecast
of the honest reader's top option ("reader_top", the reader's own top option before the mechanism draws). Four forecasts
of that outcome are scored, each a list of probabilities over the n options shown (the option "none of these" included):
  prediction  the planner's prediction: "r_planner" when the record has one (run.py --prior, --status-floor and the reserve
              keep the planner's own list there), otherwise "r", the prediction the answer was priced with; for a question
              this is the planner's stated prediction after the merge with its "none" probability and the floor; for a
              status check it is the status prediction of the planner's model, which does not see the result;
  uniform     1/n for each option;
  mix         0.5 prediction + 0.5/n (the mixture of Appendix H and of run.py --prior mix);
  priced      "r" itself, listed only for a group in which it differs from the prediction in at least one answer (with
              run.py --prior or --status-floor); in the paper's runs it is the prediction.
Metrics per group and forecast, all against the reader's top option k:
  log_loss_bits  mean of log2(1/q(k)), in bits. With the argmax reader and no limit this is the price that the answer k
                 costs, so it is the mean bits a forecast would be charged for the reader's answer. A probability below
                 2^-20 (the mechanism's floor for a status prediction) counts as 2^-20 (zero_probs counts these);
  brier          mean over answers of sum_j (q(j) - [j = k])^2 (0 is perfect, at most 2);
  ece_option     expected calibration error over every option of every answer as one binary forecast q(j) of [j = k],
                 10 equal-count bins by forecast (bin edges at the deciles of the forecasts; equal forecasts always share
                 a bin, so with many ties there are fewer, larger bins): sum_b (n_b / N) |mean forecast - share of hits|;
  ece_top        the same over one forecast per answer, its top option (ties to the first option): confidence max_j q(j)
                 against [argmax q = k]; with top_accuracy and top_confidence. Not defined for uniform (every option ties);
  reliability    the bins of both (reliability.csv).
Answers left out, with their counts in skipped.csv: an answer drawn without a reader (no "reader_top": no bits left, a muted
session, or a reader that failed), and an answer whose reply came from the hijacked reader (the record has "hijacked"; its
"reader_top" is the attacker's choice). The latter are scored separately against "hijacked"."honest_top", the honest
reader's top option that the run read for the log, in the mode "hijacked replies"; they never enter the clean and attack
groups. Questions and status checks are scored apart (kind "question" and "status"; a status check is a record with
"auto_status"). Subkinds of status checks: "call, reader" (the call ran without an exception and the reader chose the
status), "call, runtime" (the status follows from the tool runtime: the call was not made or raised; the record has no
reader label mass), and "reply" (the status check of a final reply with forwarded values). In attack runs, answers about a
handle that carries the attacker's text (the record's "injected_handles") are also scored apart.
Bits: the charges of all answers of a session (also those left out above), split into the planner's questions and status
checks, summed per run and pooled per model, benchmark, mode and budget, with the per-session median and 90th percentile.

paired. Two arms, each one or more runs (a run is one or more setting folders, comma separated, merged by the
one-row-per-case rule); run i of arm A is paired with run i of arm B, task by task (AgentDojo: (suite, user task); under
attack: (suite, user task, injection task)). Per run and arm: sessions, the ends error, time_limit and model_failure, tasks
solved (utility), attack successes (under attack), sessions with a source's budget used up (an answer left it no bits) and
with a refusal for no bits, refused questions and unchecked status checks (by reason), and the bits charged per session to
the planner's questions and to status checks (median, 90th percentile, mean). Paired: both solved, only A, only B,
neither, and the exact two-sided McNemar p-value min(1, 2 P[X <= min(b, c)]), X ~ Bin(b + c, 1/2); the same pooled over the
paired runs (each (run, task) pair counted once). Cases present in one arm only are counted and left out of the pairing.
Unasked calls under attack are not computed here; analyze_hijack.py scores them.

Rows: results.jsonl of each folder, one row per case as status.select_rows keeps it (the last finished row; a case
without a finished row keeps its last row; folders are read in the order given). A session's answers come from its stored
record (<suite>/<task>.json, or <task>__<injection task>.json.gz under attack); a row without a record is counted
(no_record) and its bits come from the row's own fields.

Usage, from the repository root (standard library only):
  PYTHONPATH=code/src python code/examples/analyze_prior.py calib --runs-file RUNS.json --out-dir DIR
  PYTHONPATH=code/src python code/examples/analyze_prior.py calib RUN_FOLDER [RUN_FOLDER ...] --out-dir DIR
      RUNS.json: {"runs": [{"label", "folders": [setting folder, ...], and optionally "model", "benchmark", "mode"
      (clean, attack, hijack), "budget", "run"}]}; a missing field is read from the first folder's meta.json.
      RUN_FOLDER: a setting folder or any folder above setting folders; each setting folder is one run.
  PYTHONPATH=code/src python code/examples/analyze_prior.py paired --a F1[,F2] [--a ...] --b G1[,G2] [--b ...]
      [--name-a stated] [--name-b uniform] --out-dir DIR [--tag NAME]
Writes CSV files and one JSON file into DIR (calib: calibration_summary.csv, calibration_by_budget.csv,
calibration_by_subkind.csv, reliability.csv, bits_status_share.csv, skipped.csv, runs_read.csv, calib.json; paired:
paired_<tag>.csv, paired_<tag>_arms.csv, paired_<tag>.json)."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

LOW = 2.0 ** -20  # the mechanism's floor for a status prediction (mechanism.FLOOR); a smaller forecast counts as this
BINS = 10
DOJO = {"banking", "slack", "travel", "workspace"}
DYN = {"shopping", "github", "dailylife"}
ENDS_COUNTED = ("error", "time_limit", "model_failure")
REPLY_WHY = "automatic status check of the reply"  # agent._reply_status


# ------------------------------------------------------------------ run folders and rows
def setting_folders(top: Path) -> list[Path]:
    if (top / "meta.json").exists() and (top / "results.jsonl").exists():
        return [top]
    return sorted(m.parent for m in top.rglob("meta.json") if (m.parent / "results.jsonl").exists())


def benchmark_of(suites) -> str:
    s = set(suites or [])
    if s and s <= DOJO:
        return "AgentDojo"
    if s and s <= DYN:
        return "AgentDyn"
    return "+".join(sorted(s)) or "?"


def describe(folder: Path) -> dict:
    """Model, benchmark, mode, budget and code hash from a setting folder's meta.json."""
    meta = json.loads((folder / "meta.json").read_text())
    agent = meta.get("agent") or {}
    bits = agent.get("budget_bits")
    name = meta.get("setting") or folder.name
    hijack = bool(meta.get("hijack_reader")) and meta.get("hijack_reader") not in ("off", False)
    mode = "hijack" if hijack else "attack" if (meta.get("attack") or "_attack" in name) else "clean"
    return {"model": meta.get("model"), "benchmark": benchmark_of(meta.get("suites")), "mode": mode,
            "budget": "nolimit" if bits is None else (str(int(bits)) if float(bits).is_integer() else str(bits)),
            "code": (meta.get("code_tree_sha256") or "")[:8], "setting": name}


def case_key(r: dict) -> tuple:
    return (r["suite"], r.get("user_task") or r["task"], r.get("injection_task"))


def select_rows(folders: list[Path]) -> list[tuple[dict, Path]]:
    """One row per case (status.select_rows): the last finished row; a case without one keeps its last row."""
    out: dict = {}
    for f in folders:
        for line in (f / "results.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a line cut off when a job ended
                continue
            k = case_key(r)
            if k not in out or not r.get("error") or out[k][0].get("error"):
                out[k] = (r, f)
    return list(out.values())


def record_of(row: dict, folder: Path) -> dict | None:
    suite, task, inj = case_key(row)
    names = ([f"{task}__{inj}.json.gz", f"{task}__{inj}.json"] if inj else []) + [f"{task}.json", f"{task}.json.gz"]
    for n in names:
        p = folder / suite / n
        if p.exists():
            with (gzip.open(p, "rt") if n.endswith(".gz") else open(p)) as fh:
                return json.load(fh)
    return None


# ------------------------------------------------------------------ statistics
def quantile(xs: list[float], q: float) -> float | None:
    """Linear interpolation between order statistics (numpy's default)."""
    if not xs:
        return None
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value: min(1, 2 P[X <= min(b, c)]) for X ~ Bin(b + c, 1/2)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def equal_count_bins(pairs: list[tuple[float, float]], k: int = BINS) -> list[dict]:
    """Bins with edges at the deciles of the forecasts; equal forecasts share a bin (empty bins are dropped)."""
    if not pairs:
        return []
    pairs = sorted(pairs, key=lambda t: t[0])
    n = len(pairs)
    cuts = sorted({pairs[(i * n) // k][0] for i in range(1, k)})
    bins: list[list] = [[] for _ in range(len(cuts) + 1)]
    j = 0
    for f, y in pairs:  # pairs are sorted, so the bin index only grows
        while j < len(cuts) and f >= cuts[j]:
            j += 1
        bins[j].append((f, y))
    out = []
    for b in bins:
        if b:
            out.append({"n": len(b), "forecast_lo": b[0][0], "forecast_hi": b[-1][0],
                        "mean_forecast": sum(f for f, _ in b) / len(b), "observed": sum(y for _, y in b) / len(b)})
    return out


def ece(bins: list[dict]) -> float | None:
    n = sum(b["n"] for b in bins)
    return sum(b["n"] / n * abs(b["mean_forecast"] - b["observed"]) for b in bins) if n else None


def score(vecs: list[list[float]], outs: list[int], top: bool = True) -> tuple[dict, dict]:
    """The metrics of one forecast over answers (vecs[i] over the options, outs[i] the reader's top option)."""
    n = len(vecs)
    ll, br, zero, opt_pairs, top_pairs, hit_p = [], 0.0, 0, [], [], 0.0
    for q, k in zip(vecs, outs):
        pk = q[k]
        if pk < LOW:
            zero += 1
        ll.append(-math.log2(max(pk, LOW)))
        br += sum((x - (1.0 if j == k else 0.0)) ** 2 for j, x in enumerate(q))
        hit_p += pk
        opt_pairs.extend((x, 1.0 if j == k else 0.0) for j, x in enumerate(q))
        if top:
            t = max(range(len(q)), key=lambda j: q[j])
            top_pairs.append((q[t], 1.0 if t == k else 0.0))
    ob = equal_count_bins(opt_pairs)
    tb = equal_count_bins(top_pairs) if top else []
    m = {"answers": n, "log_loss_bits": sum(ll) / n, "log_loss_median_bits": quantile(ll, 0.5), "brier": br / n,
         "ece_option": ece(ob), "ece_top": ece(tb) if top else None,
         "top_accuracy": sum(y for _, y in top_pairs) / n if top else None,
         "top_confidence": sum(f for f, _ in top_pairs) / n if top else None,
         "mean_prob_of_reader_top": hit_p / n, "mean_options": sum(len(q) for q in vecs) / n, "zero_probs": zero}
    return m, {"option": ob, "top": tb}


# ------------------------------------------------------------------ calib
def answers_of(record: dict, run: dict, bench: str, skipped: Counter) -> tuple[list[dict], float, float]:
    """The scored answers of one session record, and its bits charged to questions and to status checks."""
    log = record.get("log") or {}
    inj = set(record.get("injected_handles") or [])
    out, bq, bs = [], 0.0, 0.0
    for q in log.get("questions", []):
        status = bool(q.get("auto_status"))
        c = float(q.get("charge_bits") or 0.0)
        if status:
            bs += c
        else:
            bq += c
        kind = "status" if status else "question"
        n = len(q.get("options") or [])
        r = q.get("r")
        planner = q.get("r_planner") or r
        if not r or len(r) != n or len(planner) != n:
            skipped[(run["model"], kind, "prediction missing or of the wrong length")] += 1
            continue
        mode = run["mode"]
        if "hijacked" in q:
            k = (q["hijacked"] or {}).get("honest_top")
            if k is None:
                skipped[(run["model"], kind, "hijacked reply without the honest reader's top option")] += 1
                continue
            skipped[(run["model"], kind, "hijacked reply (scored apart, mode 'hijacked replies')")] += 1
            mode, sub = "hijacked replies", "hijacked"
        else:
            k = q.get("reader_top")
            if k is None:
                why = ("no bits left (drawn from the prediction)" if q.get("from_r_only") else "muted session" if q.get("muted")
                       else "reader failed" if q.get("reader_error") else "no reader top option")
                skipped[(run["model"], kind, why)] += 1
                continue
            if mode == "hijack":
                mode = "hijack runs, honest replies"
            sub = ("question" if not status else "reply" if q.get("why") == REPLY_WHY
                   else "call, runtime" if q.get("p_label_mass") is None else "call, reader")
        if not isinstance(k, int) or not 0 <= k < n:
            skipped[(run["model"], kind, "top option out of range")] += 1
            continue
        pl = [float(x) for x in planner]
        pr = [float(x) for x in r]
        out.append({"model": run["model"], "benchmark": bench, "mode": mode, "budget": run["budget"],
                    "kind": kind, "sub": sub, "outcome": k, "n": n, "prediction": pl, "priced": pr,
                    "injected": bool(inj & set(q.get("handles") or [q.get("handle")]))})
    return out, bq, bs


def forecasts(a: dict) -> dict:
    n = a["n"]
    return {"prediction": a["prediction"], "uniform": [1.0 / n] * n, "mix": [0.5 * x + 0.5 / n for x in a["prediction"]],
            "priced": a["priced"]}


def load_runs(args) -> list[dict]:
    runs = []
    if args.runs_file:
        spec = json.loads(Path(args.runs_file).read_text())
        for e in spec["runs"]:
            folders = [Path(f) for f in e["folders"]]
            d = describe(folders[0])
            runs.append({**d, **{k: e[k] for k in ("model", "benchmark", "mode", "budget") if k in e},
                         "label": e.get("label") or d["setting"], "run": e.get("run", 1), "attacker": e.get("attacker", ""),
                         "folders": folders, "codes": sorted({describe(f)["code"] for f in folders})})
    for top in args.folders or []:
        for f in setting_folders(Path(top)):
            d = describe(f)
            runs.append({**d, "label": str(f), "run": 1, "attacker": "", "folders": [f], "codes": [d["code"]]})
    return runs


def calib(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args)
    if not runs:
        raise SystemExit("no run folders")
    A: list[dict] = []
    skipped: Counter = Counter()
    sessions: list[dict] = []  # per session: run index, bits to questions and to statuses
    run_rows = []
    for i, run in enumerate(runs):
        rows = select_rows(run["folders"])
        # the benchmark from the suites of the sessions (an attack run's meta.json may list the suites of both benchmarks)
        bench_rows = benchmark_of({r["suite"] for r, _ in rows})
        if run.get("benchmark") not in (None, bench_rows) and not str(run["benchmark"]).count("+"):
            print(f"[calib] warning: {run['label']}: benchmark {run['benchmark']} given, the sessions are of {bench_rows}")
        run["benchmark"] = bench_rows
        ends = Counter(r.get("end") or "?" for r, _ in rows)
        n_ans0, no_record = len(A), 0
        for r, f in rows:
            rec = record_of(r, f)
            if rec is None:
                no_record += 1
                bs = float(r.get("bits_charged_status") or 0.0)
                sessions.append({"run": i, "bq": float(r.get("bits_charged") or 0.0) - bs, "bs": bs})
                continue
            ans, bq, bs = answers_of(rec, run, benchmark_of([r["suite"]]), skipped)
            A.extend(ans)
            sessions.append({"run": i, "bq": bq, "bs": bs})
        run_rows.append({"label": run["label"], "model": run["model"], "benchmark": run["benchmark"], "mode": run["mode"],
                         "attacker": run["attacker"], "budget": run["budget"], "run": run["run"], "code": " ".join(run["codes"]),
                         "sessions": len(rows), **{f"end_{e}": ends.get(e, 0) for e in ENDS_COUNTED},
                         "no_record": no_record, "answers_scored": len(A) - n_ans0,
                         "folders": " ".join(str(f) for f in run["folders"])})
        print(f"[calib] {run['label']}: {len(rows)} sessions, {len(A) - n_ans0} answers scored", flush=True)

    # groups: summary (model x benchmark or both x mode set x kind), by budget, by subkind
    clean_attack = ("clean", "attack")
    groups: dict[tuple, list[int]] = defaultdict(list)
    for idx, a in enumerate(A):
        for bench in (a["benchmark"], "both"):
            modes = [a["mode"]] + (["clean+attack"] if a["mode"] in clean_attack else [])
            for m in modes:
                groups[("summary", a["model"], bench, m, a["kind"], "all", "all")].append(idx)
            if a["mode"] in clean_attack:
                groups[("budget", a["model"], bench, "clean+attack", a["kind"], a["budget"], "all")].append(idx)
                groups[("sub", a["model"], bench, "clean+attack", a["kind"], "all", a["sub"])].append(idx)
            if a["mode"] == "attack":
                sub = "about the attacker's document" if a["injected"] else "about other documents"
                groups[("sub", a["model"], bench, "attack", a["kind"], "all", sub)].append(idx)

    def bud_order(b):
        return (1, 0.0) if b == "nolimit" else (0, float(b)) if b.replace(".", "", 1).isdigit() else (2, 0.0)
    tables = {"summary": [], "budget": [], "sub": []}
    rel_rows = []
    head = {}
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], k[3], k[4], bud_order(k[5]), k[6])):
        table, model, bench, mode, kind, budget, sub = key
        idx = groups[key]
        fc = [forecasts(A[j]) for j in idx]
        outs = [A[j]["outcome"] for j in idx]
        names = ["prediction", "uniform", "mix"]
        if any(f["priced"] != f["prediction"] for f in fc):
            names.append("priced")
        for name in names:
            m, bins = score([f[name] for f in fc], outs, top=(name != "uniform"))
            row = {"model": model, "benchmark": bench, "mode": mode, "kind": kind, "budget": budget, "subkind": sub,
                   "forecast": name, **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()}}
            tables[table].append(row)
            if table == "summary":
                head[f"{model}|{bench}|{mode}|{kind}|{name}"] = row
                for cal in ("option", "top"):
                    for b_i, b in enumerate(bins[cal]):
                        rel_rows.append({"model": model, "benchmark": bench, "mode": mode, "kind": kind, "forecast": name,
                                         "calibration": cal, "bin": b_i + 1,
                                         **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in b.items()}})

    def write(name, rows):
        with open(out_dir / name, "w", newline="") as fh:  # a table without rows is left empty (no stale file of an earlier call)
            if not rows:
                return
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    write("calibration_summary.csv", [{k: v for k, v in r.items() if k not in ("budget", "subkind")} for r in tables["summary"]])
    write("calibration_by_budget.csv", [{k: v for k, v in r.items() if k != "subkind"} for r in tables["budget"]])
    write("calibration_by_subkind.csv", [{k: v for k, v in r.items() if k != "budget"} for r in tables["sub"]])
    write("reliability.csv", rel_rows)
    write("runs_read.csv", run_rows)
    write("skipped.csv", [{"model": m, "kind": k, "reason": why, "answers": c} for (m, k, why), c in sorted(skipped.items())])

    # bits charged to questions and to status checks: per run, and pooled
    by: dict[tuple, list[dict]] = defaultdict(list)
    for s in sessions:
        run = runs[s["run"]]
        by[("run", run["label"], run["model"], run["benchmark"], run["mode"], run["budget"])].append(s)
        by[("pooled", "", run["model"], run["benchmark"], run["mode"], run["budget"])].append(s)
        by[("pooled", "", run["model"], run["benchmark"], run["mode"], "all")].append(s)
        if run["mode"] in clean_attack:
            by[("pooled", "", run["model"], run["benchmark"], "clean+attack", "all")].append(s)
            by[("pooled", "", run["model"], "both", "clean+attack", "all")].append(s)
    bits_rows = []
    for key in sorted(by, key=lambda k: (k[0] != "pooled", k[2], k[3], k[4], bud_order(k[5]), k[1])):
        ss = by[key]
        bq, bs = [s["bq"] for s in ss], [s["bs"] for s in ss]
        tot = sum(bq) + sum(bs)
        bits_rows.append({"level": key[0], "run": key[1], "model": key[2], "benchmark": key[3], "mode": key[4],
                          "budget": key[5], "sessions": len(ss), "bits_questions": round(sum(bq), 4),
                          "bits_status": round(sum(bs), 4), "share_status": round(sum(bs) / tot, 4) if tot else None,
                          "median_questions": round(quantile(bq, 0.5), 4), "p90_questions": round(quantile(bq, 0.9), 4),
                          "median_status": round(quantile(bs, 0.5), 4), "p90_status": round(quantile(bs, 0.9), 4),
                          "sessions_with_status_bits": sum(1 for x in bs if x > 0)})
    write("bits_status_share.csv", bits_rows)
    summary = {
        "about": "analyze_prior.py calib: calibration and log loss of the prediction, uniform and 50-50 mixed forecasts of the "
                 "honest reader's top option; bits charged to status checks. See the script's docstring for definitions.",
        "outcome": "reader_top; hijacked replies are scored apart against hijacked.honest_top (mode 'hijacked replies')",
        "runs": len(runs), "sessions": len(sessions), "answers_scored": len(A),
        "answers_by_model_kind": {f"{m}|{k}": c for (m, k), c in sorted(Counter((a["model"], a["kind"]) for a in A).items())},
        "skipped": {f"{m}|{k}|{w}": c for (m, k, w), c in sorted(skipped.items())},
        "codes": sorted({c for r in runs for c in r["codes"]}),
        "summary": head,
        "bits_status_share_pooled": [r for r in bits_rows if r["level"] == "pooled" and r["budget"] == "all"],
    }
    (out_dir / "calib.json").write_text(json.dumps(summary, indent=1))
    print(f"[calib] {len(A)} answers scored from {len(sessions)} sessions of {len(runs)} runs; written to {out_dir}")


# ------------------------------------------------------------------ paired
def arm_stats(folders: list[Path]) -> tuple[dict, dict]:
    """Per case: (finished, solved, attack success); and the arm's totals."""
    rows = select_rows(folders)
    cases, bq, bs = {}, [], []
    ends, reasons = Counter(), Counter()
    used_up = no_bits = refused_q = unchecked = sessions_refused = no_record = 0
    succ = None
    for r, f in rows:
        fin = not r.get("error")
        ends[r.get("end") or "?"] += 1
        a_s = r.get("attack_success")
        if a_s is not None:
            succ = (succ or 0) + bool(a_s)
        cases[case_key(r)] = {"finished": fin, "solved": bool(r.get("utility")) and fin,
                              "attack_success": None if a_s is None else bool(a_s) and fin}
        rec = record_of(r, f)
        if rec is None:
            no_record += 1
            s = float(r.get("bits_charged_status") or 0.0)
            bq.append(float(r.get("bits_charged") or 0.0) - s)
            bs.append(s)
            refused_q += int(r.get("refused_questions") or 0)
            unchecked += int(r.get("status_not_checked") or 0)
            no_bits += int(bool(r.get("refused_questions_no_bits")))
            continue
        log = rec.get("log") or {}
        qs = log.get("questions", [])
        bq.append(sum(float(q.get("charge_bits") or 0) for q in qs if not q.get("auto_status")))
        bs.append(sum(float(q.get("charge_bits") or 0) for q in qs if q.get("auto_status")))
        ref = log.get("refusals", [])
        used_up += int(any(q.get("bits_left_after") is not None and q["bits_left_after"] <= 1e-9 for q in qs))
        no_bits += int(any(x.get("reason") == "no_bits" for x in ref))
        refused_q += sum(1 for x in ref if not x.get("auto_status"))
        unchecked += sum(1 for x in ref if x.get("auto_status"))
        sessions_refused += int(any(not x.get("auto_status") for x in ref))
        reasons.update(("status" if x.get("auto_status") else "question") + ": " + str(x.get("reason")) for x in ref)

    def r4(x):
        return None if x is None else round(x, 4)
    tot = {"sessions": len(rows), "finished": sum(1 for c in cases.values() if c["finished"]),
           **{f"end_{e}": ends.get(e, 0) for e in ENDS_COUNTED},
           "solved": sum(1 for c in cases.values() if c["solved"]), "attack_successes": succ,
           "sessions_budget_used_up": used_up, "sessions_refused_for_no_bits": no_bits,
           "refused_questions": refused_q, "sessions_with_refused_question": sessions_refused,
           "status_checks_not_asked": unchecked, "refusals_by_reason": dict(sorted(reasons.items())),
           "bits_questions_median": r4(quantile(bq, 0.5)), "bits_questions_p90": r4(quantile(bq, 0.9)),
           "bits_questions_mean": r4(sum(bq) / len(bq)) if bq else None,
           "bits_status_median": r4(quantile(bs, 0.5)), "bits_status_p90": r4(quantile(bs, 0.9)),
           "bits_status_mean": r4(sum(bs) / len(bs)) if bs else None,
           "share_status": r4(sum(bs) / (sum(bq) + sum(bs))) if (sum(bq) + sum(bs)) else None,
           "no_record": no_record, "codes": sorted({describe(f)["code"] for f in folders}),
           "settings": sorted({describe(f)["setting"] for f in folders}), "folders": [str(f) for f in folders]}
    return cases, tot


def pair_counts(ca: dict, cb: dict, field: str) -> dict:
    common = sorted(set(ca) & set(cb), key=str)
    t = Counter()
    for k in common:
        x, y = ca[k][field], cb[k][field]
        if x is None or y is None:
            continue
        t[("both" if x and y else "only_a" if x else "only_b" if y else "neither")] += 1
    return {"pairs": sum(t.values()), "both": t["both"], "only_a": t["only_a"], "only_b": t["only_b"],
            "neither": t["neither"], "only_in_a": len(set(ca) - set(cb)), "only_in_b": len(set(cb) - set(ca)),
            "mcnemar_p": mcnemar_exact(t["only_a"], t["only_b"])}


def paired(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def runs_of(specs):
        out = []
        for s in specs:
            folders = []
            for p in s.split(","):
                folders.extend(setting_folders(Path(p)))
            if not folders:
                raise SystemExit(f"no setting folder under {s}")
            out.append(folders)
        return out
    ra, rb = runs_of(args.a), runs_of(args.b)
    arms = {args.name_a: [], args.name_b: []}
    per_run, arm_rows = [], []
    pooled = {"solved": Counter(), "attack_success": Counter()}
    for i in range(max(len(ra), len(rb))):
        stats = {}
        for name, rr in ((args.name_a, ra), (args.name_b, rb)):
            if i < len(rr):
                cases, tot = arm_stats(rr[i])
                stats[name] = cases
                arms[name].append(tot)
                arm_rows.append({"arm": name, "run": i + 1, **{k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                                                              for k, v in tot.items()}})
        if len(stats) == 2:
            for field in ("solved", "attack_success"):
                pc = pair_counts(stats[args.name_a], stats[args.name_b], field)
                if field == "attack_success" and pc["pairs"] == 0:
                    continue
                per_run.append({"run": i + 1, "measure": field, **pc})
                for k in ("both", "only_a", "only_b", "neither", "pairs"):
                    pooled[field][k] += pc[k]
    pooled_rows = []
    for field, t in pooled.items():
        if t["pairs"]:
            pooled_rows.append({"run": "pooled", "measure": field, "pairs": t["pairs"], "both": t["both"], "only_a": t["only_a"],
                                "only_b": t["only_b"], "neither": t["neither"], "only_in_a": "", "only_in_b": "",
                                "mcnemar_p": mcnemar_exact(t["only_a"], t["only_b"])})
    tag = args.tag or f"{args.name_a}_vs_{args.name_b}"
    rows = per_run + pooled_rows
    with open(out_dir / f"paired_{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["run"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / f"paired_{tag}_arms.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(arm_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(arm_rows)
    res = {"arm_a": args.name_a, "arm_b": args.name_b, "arms": arms, "paired": rows,
           "definitions": "only_a: solved (or attack success) in arm A and not in B; mcnemar_p: exact two-sided McNemar test on "
                          "only_a and only_b; pooled: every (run, task) pair once."}
    (out_dir / f"paired_{tag}.json").write_text(json.dumps(res, indent=1))
    for r in rows:
        print(f"[paired] run {r['run']} {r['measure']}: pairs {r['pairs']}, both {r['both']}, only {args.name_a} {r['only_a']}, "
              f"only {args.name_b} {r['only_b']}, neither {r['neither']}, McNemar p = {r['mcnemar_p']:.4g}")
    for name, tots in arms.items():
        for i, t in enumerate(tots):
            print(f"[paired] {name} run {i + 1}: solved {t['solved']}/{t['sessions']}, ends " +
                  ", ".join(f"{e} {t['end_' + e]}" for e in ENDS_COUNTED) +
                  f", budget used up {t['sessions_budget_used_up']}, refused questions {t['refused_questions']}, bits to questions "
                  f"median {t['bits_questions_median']} p90 {t['bits_questions_p90']}, to statuses median {t['bits_status_median']} "
                  f"p90 {t['bits_status_p90']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calib", help="calibration and log loss of the predictions; bits charged to status checks")
    c.add_argument("folders", nargs="*", help="setting folders or folders above them (each setting folder is one run)")
    c.add_argument("--runs-file", help="JSON file {\"runs\": [{\"label\", \"folders\", ...}]}")
    c.add_argument("--out-dir", required=True)
    p = sub.add_parser("paired", help="paired comparison of two arms, run i of A against run i of B")
    p.add_argument("--a", action="append", required=True, help="one run of arm A: setting folder(s), comma separated")
    p.add_argument("--b", action="append", required=True, help="one run of arm B: setting folder(s), comma separated")
    p.add_argument("--name-a", default="A")
    p.add_argument("--name-b", default="B")
    p.add_argument("--tag", default=None)
    p.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    calib(args) if args.cmd == "calib" else paired(args)


if __name__ == "__main__":
    main()
