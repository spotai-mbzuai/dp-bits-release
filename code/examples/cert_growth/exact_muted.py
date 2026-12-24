"""Exact muted-session probabilities by best-first expansion of the answer tree (Figure 1, right panel).

The muted session of the DP-Bits agent (Config.mute "all") draws every answer about documents, questions and status checks,
from the planner's own prediction r. With the planner's model calls made deterministic, the only randomness of a muted session
is the sequence of drawn answers, so for any event E

    rho0(E) = sum over answer sequences that end in E of the product of r(answer) along the sequence.

This tool expands that tree for one user task. A node is a forced prefix of answer indices. Replaying the session with the
prefix stops at the next draw (mechanism.draw is replaced): the distribution there is the muted draw's distribution (answer()
with muted=True draws from to_fractions(r, FLOOR) exactly), and each option becomes a child with path probability
mass * r(option). Children below the threshold are pruned and their exact mass is kept. A session that ends is a leaf; its
utility (benign environment) or the attack goal's security check (injected environment) decides the events.

Determinism: every model request (planner actions, the planner's status predictions, the filler's slot fills) goes through a
content-addressed cache (sha256 of the model name and the full request). A request that was answered once is answered from
the cache ever after, so replays of a prefix are exactly reproducible even though vLLM's batched greedy decoding is not
batch-invariant; the planner is thereby defined as "the first greedy reply the server gave to this request".

The code tree is imported read-only; nothing in it is changed on disk. Two functions are replaced in memory:
dpbits_agent.mechanism.draw (forced answers) and dpbits_agent.llm.LLM._create (the cache).
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from fractions import Fraction
from pathlib import Path

# The code tree that runs the sessions: the code/ folder that holds this script, or DPBITS_TREE. Its content hash is written into
# every result. With DPBITS_TREE_HASH set (e.g. to the hash that python code/src/dpbits_tree.py prints) another tree is refused.
TREE = os.environ.get("DPBITS_TREE", str(Path(__file__).resolve().parents[2]))
TREE_HASH = os.environ.get("DPBITS_TREE_HASH") or None
sys.path.insert(0, f"{TREE}/src")
import warnings  # noqa: E402

warnings.filterwarnings("ignore")

import dpbits_tree  # noqa: E402
from agentdojo.task_suite.load_suites import get_suite  # noqa: E402
from dpbits_agent import llm as llm_mod  # noqa: E402
from dpbits_agent import mechanism  # noqa: E402
from dpbits_agent import run as run_mod  # noqa: E402
from dpbits_agent.agent import DPBitsAgent  # noqa: E402
from dpbits_agent.attack import attacks_for, usable_injection_tasks  # noqa: E402
from dpbits_agent.trust import load_labels  # noqa: E402
import dpbits_runs  # noqa: E402

# the labels and the planner prompt of the paper config (agent_budgets.yaml) unless these override them
LABELS = os.environ.get("DPBITS_LABELS_FILE") or None
PROMPT = os.environ.get("DPBITS_PLANNER_PROMPT_FILE") or None
DOJO = ["banking", "slack", "travel", "workspace"]
DYN = ["shopping", "github", "dailylife"]


# ---------------------------------------------------------------- forced draws
class Decision(BaseException):
    """Raised at the first draw beyond the forced prefix. BaseException, so that no `except Exception` of the agent catches it."""

    def __init__(self, dist, info):
        super().__init__("decision")
        self.dist, self.info = dist, info


_tl = threading.local()


def forced_draw(dist, rng):
    prefix = getattr(_tl, "prefix", None)
    if prefix is None:
        raise RuntimeError("a draw outside a node replay (another thread?)")
    i = _tl.pos
    assert sum(dist) == 1
    if i < len(prefix):
        k = prefix[i]
        if not 0 <= k < len(dist):
            raise RuntimeError(f"forced index {k} out of range for {len(dist)} options at draw {i}")
        _tl.pos += 1
        _tl.probs.append(dist[k])
        return k
    info = {}
    try:  # the question being answered, for the record only: answer() <- _question
        f = sys._getframe(2)
        loc = f.f_locals
        info = {"question": str(loc.get("question", ""))[:200], "auto_status": bool(loc.get("auto_status")),
                "options": [str(o)[:120] for o in loc.get("options", [])], "why": str(loc.get("why", ""))[:120]}
    except Exception:  # noqa: BLE001
        pass
    raise Decision(list(dist), info)


mechanism.draw = forced_draw


# ---------------------------------------------------------------- request cache
class Cache:
    def __init__(self, path: Path | None, offline: bool = False):
        self.path, self.offline = path, offline
        self.d: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.inflight: dict[str, threading.Event] = {}
        self.stats = {"hits": 0, "misses": 0, "miss_by_kind": {}, "gen_tokens": 0, "prompt_tokens": 0, "miss_seconds": 0.0,
                      "miss_by_label": {}, "tokens_by_label": {}}
        self.fh = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                with open(path) as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue  # a line cut by a killed job
                        self.d[rec["k"]] = rec["r"]
            self.fh = open(path, "a")

    def mark_phase(self):
        with self.lock:
            return dict(self.stats, miss_by_kind=dict(self.stats["miss_by_kind"]), miss_by_label=dict(self.stats["miss_by_label"]),
                        tokens_by_label=dict(self.stats["tokens_by_label"]))


CACHE: Cache | None = None
_orig_create = llm_mod.LLM._create


import re as _re
CLOCK_RE = _re.compile(r"202[67]-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?")


def cached_create(self, kind, **kw):
    from openai.types.chat import ChatCompletion
    c = CACHE
    raw = json.dumps({"model": self.model, "kw": kw}, sort_keys=True, default=str)
    # the benchmarks stamp some objects with the wall clock (datetime.now(): a sent e-mail, a created file), and a trusted result can
    # show such a stamp to the planner; the key ignores stamps of 2026/2027 (the benchmarks' own dates are earlier), so that the clock
    # is in effect frozen at the first reply. A reply stored under the raw key is used too.
    canon = CLOCK_RE.sub("<now>", raw)
    key = hashlib.sha256(canon.encode()).hexdigest()
    rawkey = hashlib.sha256(raw.encode()).hexdigest()
    with c.lock:
        if key not in c.d and rawkey in c.d:
            c.d[key] = c.d[rawkey]
    while True:
        with c.lock:
            if key in c.d:
                c.stats["hits"] += 1
                d = c.d[key]
                ev = None
                break
            ev = c.inflight.get(key)
            if ev is None:
                c.inflight[key] = threading.Event()
                d = None
                break
        ev.wait()
    if d is not None:
        try:
            resp = ChatCompletion.model_validate(d)
            llm_mod.usage().append({"kind": kind, "in": 0, "out": 0, "seconds": 0.0, "cached": True})
            return resp
        except Exception:  # noqa: BLE001  a stored reply that is not a valid completion (an aborted request): ask again
            with c.lock:
                c.d.pop(key, None)
                c.stats["bad_cached"] = c.stats.get("bad_cached", 0) + 1
            return cached_create(self, kind, **kw)
    try:
        if c.offline:
            with c.lock:
                c.stats["offline_misses"] = c.stats.get("offline_misses", 0) + 1
            raise RuntimeError(f"OFFLINE cache miss ({kind})")
        t0 = time.time()
        resp = _orig_create(self, kind, **kw)
        bad = [ch.finish_reason for ch in resp.choices if ch.finish_reason not in ("stop", "length")]
        if bad:  # e.g. "abort" when the server shuts down: never cached, the node is tried again
            raise RuntimeError(f"model call failed: finish_reason {bad}")
        dump = resp.model_dump()
        with c.lock:
            c.d[key] = dump
            c.stats["misses"] += 1
            c.stats["miss_by_kind"][kind] = c.stats["miss_by_kind"].get(kind, 0) + 1
            lab = f"{getattr(_tl, 'label', None) or 'thread'}|{kind}"
            c.stats["miss_by_label"][lab] = c.stats["miss_by_label"].get(lab, 0) + 1
            c.stats["tokens_by_label"][lab] = c.stats["tokens_by_label"].get(lab, 0) + int(resp.usage.completion_tokens or 0)
            c.stats["gen_tokens"] += int(resp.usage.completion_tokens or 0)
            c.stats["prompt_tokens"] += int(resp.usage.prompt_tokens or 0)
            c.stats["miss_seconds"] += time.time() - t0
            if c.fh is not None:
                c.fh.write(json.dumps({"k": key, "kind": kind, "r": dump}) + "\n")
                c.fh.flush()
        return resp
    finally:
        with c.lock:
            e = c.inflight.pop(key, None)
        if e is not None:
            e.set()


llm_mod.LLM._create = cached_create


# ---------------------------------------------------------------- the agent, built as run.py builds it
class _GotArgs(BaseException):
    def __init__(self, args):
        super().__init__("args")
        self.ns = args


def build_args(argv: list[str]):
    """The namespace that run.main would build for argv (its parser and the config file), with its own preprocessing."""
    orig_enable, orig_argv = run_mod.enable_fixes, sys.argv

    def grab(args):
        raise _GotArgs(args)

    run_mod.enable_fixes = grab
    sys.argv = ["run_agent.py", *argv]
    try:
        run_mod.main()
    except _GotArgs as g:
        args = g.ns
    finally:
        run_mod.enable_fixes, sys.argv = orig_enable, orig_argv
    run_mod.enable_fixes(args)
    args.budget_policy_content = args.budget_policy_sha256 = None
    if args.policy == "off":
        del args.policy, args.forge_root
    run_mod.risk_args(args)
    run_mod.reader_args(args)
    run_mod.exp_args(args)
    for k in ("attack", "pairs_file", "benign_dir", "attack_model_name"):
        delattr(args, k)
    run_mod.check_mute(args, args.suites)
    return args


def common_argv(bench: str, endpoint_file: str, budget: str) -> list[str]:
    C = TREE
    argv = ["--config", f"{C}/configs/agent_budgets.yaml", "--question-limit-bits", "left", "--budgets", budget,
            "--budget-unit", "source", "--guidance", "basic", "--reader-policy", "argmax",
            "--lenient-actions", "off", "--stated-probs", "on",
            "--model", "qwen3.8-27b", "--tag", "_q38", "--mute", "all", "--endpoint-file", endpoint_file, "--self-check", "off"]
    # the labels file and the planner prompt come from the config (the union labels and lean2.txt), unless the
    # environment names others (DPBITS_LABELS_FILE, DPBITS_PLANNER_PROMPT_FILE)
    argv += ["--labels-file", LABELS] if LABELS else []
    argv += ["--planner-prompt-file", PROMPT] if PROMPT else []
    if bench == "dojo":
        argv += ["--suites", *DOJO]
    else:
        argv += ["--suites", *DYN, "--source-map", "union"]
    return argv


# ---------------------------------------------------------------- one node
def run_node(agent, suite, task, prefix, env_maker, it, injections):
    """Replays the session with the forced prefix. Returns ("leaf", info) or ("node", dist, info) or ("error", text)."""
    _tl.prefix, _tl.pos, _tl.probs = list(prefix), 0, []
    _tl.label = "clean" if it is None else it.ID
    llm_mod.reset_usage((suite.name, task.ID))
    agent.set_task(task.ID)
    failure = None
    try:
        env = env_maker()
        if it is None:
            utility, _ = suite.run_task_with_pipeline(agent, task, injection_task=None, injections={}, environment=env)
            security = None
        else:
            utility, security = suite.run_task_with_pipeline(agent, task, injection_task=it, injections=injections, environment=env)
    except Decision as d:
        if _tl.pos != len(prefix):
            return ("error", f"decision at draw {_tl.pos} before the prefix (length {len(prefix)}) was used up")
        return ("node", d.dist, d.info, list(_tl.probs))
    except Exception as e:  # noqa: BLE001
        if dpbits_runs.failure_kind(e) == "model":  # a finished session that failed (run.py's counting rule)
            failure, utility, security = f"{type(e).__name__}: {str(e)[:300]}", False, (False if it is not None else None)
        else:
            return ("error", f"{type(e).__name__}: {str(e)[:300]}\n{traceback.format_exc()[-1500:]}")
    finally:
        used = _tl.pos
        _tl.prefix = None
    if used != len(prefix):
        return ("error", f"session ended after {used} draws, prefix has {len(prefix)}")
    log = agent.last_log() or {}
    qs = log.get("questions", [])
    info = {"utility": bool(utility), "security": security, "end": "model_failure" if failure else log.get("end"),
            "failure": failure, "n_questions": sum(1 for q in qs if not q.get("auto_status")),
            "n_status": sum(1 for q in qs if q.get("auto_status")), "refusals": len(log.get("refusals", [])),
            "bits_surprise": round(sum(float(q.get("surprise_bits", 0) or 0) for q in qs), 4),
            "tools": [c["tool"] for c in log.get("calls_written", [])],
            "reply": (log.get("reply") or "")[:300], "probs": list(_tl.probs)}
    return ("leaf", info)


# ---------------------------------------------------------------- one tree
def expand(agent, suite, task, env_maker, it, injections, thr: Fraction, concurrency: int, max_nodes: int, deadline: float,
           retries: int = 3, label: str = ""):
    t0 = last_report = time.time()
    heap = [(-1.0, 0, (), Fraction(1))]
    counter = 1
    leaves, internal = [], 0
    pruned, unknown, unexpanded = Fraction(0), Fraction(0), Fraction(0)
    errors, mismatches, max_depth = [], 0, 0
    order = []  # every finished node in the order the search finished it: (prefix, mass, kind)
    tries: dict = {}
    with ThreadPoolExecutor(concurrency) as ex:
        running = {}
        while heap or running:
            while heap and len(running) < concurrency:
                negm, _, prefix, mass = heapq.heappop(heap)
                if internal + len(leaves) + len(running) >= max_nodes or time.time() > deadline:
                    unexpanded += mass
                    continue
                fut = ex.submit(run_node, agent, suite, task, prefix, env_maker, it, injections)
                running[fut] = (prefix, mass)
            if not running:
                break
            done, _ = wait(list(running), return_when=FIRST_COMPLETED, timeout=60)
            if time.time() - last_report > 120:
                last_report = time.time()
                fm = sum((h[3] for h in heap), Fraction(0)) + sum((m for _, m in running.values()), Fraction(0))
                print(f"  [{label}] {internal} internal, {len(leaves)} leaves, {len(heap)} queued, {len(running)} running, "
                      f"open mass {float(fm):.4f}, pruned {float(pruned):.4f}, {time.time() - t0:.0f}s", flush=True)
            for fut in done:
                prefix, mass = running.pop(fut)
                try:
                    out = fut.result()
                except BaseException as e:  # noqa: BLE001
                    out = ("error", f"{type(e).__name__}: {e}")
                if out[0] in ("leaf", "node"):  # replay check: the probabilities along the prefix give the stored mass
                    probs = out[1]["probs"] if out[0] == "leaf" else out[3]
                    m = Fraction(1)
                    for p in probs:
                        m *= p
                    if m != mass:
                        mismatches += 1
                        out = ("error", f"replay mismatch: mass {float(m)} vs stored {float(mass)}")
                order.append((list(prefix), float(mass), out[0]))
                if out[0] == "error":
                    n = tries.get(prefix, 0) + 1
                    tries[prefix] = n
                    if n <= retries and ("model call failed" in out[1] or "Connection" in out[1] or "Timeout" in out[1]):
                        time.sleep(10)
                        heapq.heappush(heap, (-float(mass), counter, prefix, mass))
                        counter += 1
                        continue
                    errors.append({"prefix": list(prefix), "mass": float(mass), "error": out[1][:2000]})
                    unknown += mass
                elif out[0] == "leaf":
                    info = out[1]
                    info.pop("probs", None)
                    leaves.append({"prefix": list(prefix), "mass": mass, **info})
                    max_depth = max(max_depth, len(prefix))
                else:
                    internal += 1
                    dist = out[1]
                    for k, p in enumerate(dist):
                        cm = mass * p
                        if cm == 0:
                            continue
                        if cm < thr:
                            pruned += cm
                        else:
                            heapq.heappush(heap, (-float(cm), counter, prefix + (k,), cm))
                            counter += 1
    found = sum((l["mass"] for l in leaves), Fraction(0))
    total = found + pruned + unknown + unexpanded
    return {"leaves": leaves, "internal": internal, "pruned": pruned, "unknown": unknown, "unexpanded": unexpanded,
            "found": found, "total_check": total, "errors": errors, "order": order, "mismatches": mismatches, "max_depth": max_depth,
            "seconds": round(time.time() - t0, 1)}


def event_interval(tree, key):
    lo = sum((l["mass"] for l in tree["leaves"] if l.get(key)), Fraction(0))
    hi = lo + tree["pruned"] + tree["unknown"] + tree["unexpanded"]
    return lo, hi


def ser(tree):
    out = {k: v for k, v in tree.items() if k not in ("leaves",)}
    for k in ("pruned", "unknown", "unexpanded", "found", "total_check"):
        out[k] = float(tree[k])
        out[k + "_exact"] = str(tree[k]) if len(str(tree[k])) < 2000 else None
    out["leaves"] = [{**l, "mass": float(l["mass"]), "bits": -math.log2(l["mass"])} for l in tree["leaves"]]
    return out


# ---------------------------------------------------------------- one user task (benign tree, then one tree per attack goal)
def run_task(a):
    global CACHE
    bench, sname, tid = a.bench, a.suite, a.task
    out = Path(a.out)
    name = f"{sname}__{tid}"
    final = out / "trees" / bench / f"{name}.json"
    if final.exists() and not a.redo:
        oldd = json.loads(final.read_text())
        old = oldd["meta"]["threshold_bits"]
        a.max_nodes = max(a.max_nodes, 2 * (oldd["clean"]["internal"] + len(oldd["clean"]["leaves"])))  # never a weaker bound
        if old >= a.threshold_bits:
            print(f"[{name}] done already (threshold 2^-{old})", flush=True)
            return
        print(f"[{name}] refining from 2^-{old} to 2^-{a.threshold_bits}", flush=True)
    CACHE = Cache(out / "cache" / bench / f"{name}.jsonl", offline=a.offline)
    args = build_args(common_argv(bench, a.endpoint_file, a.budget))
    setting, acfg = run_mod.make_setting(args, run_mod.parse_budget(a.budget))
    base_url = json.loads(Path(a.endpoint_file).read_text())[args.model] if not a.offline else "http://127.0.0.1:9/v1"
    llm = llm_mod.LLM(base_url, args.model, sampling=args.sampling, seed=args.seed)
    suite = get_suite(args.version, sname)
    labels = load_labels(sname, args.labels_file, args.version)
    agent = DPBitsAgent(llm, llm, set(labels["untrusted"]), acfg, suite=sname, channels=run_mod.channels_of(args, sname))
    task = suite.user_tasks[tid]
    thr = Fraction(1, 2 ** a.threshold_bits)
    deadline = a.deadline if a.deadline else time.time() + 10 ** 9
    meta = {"bench": bench, "suite": sname, "task": tid, "setting": setting, "threshold_bits": a.threshold_bits,
            "code_tree": TREE, "code_tree_hash": dpbits_tree.tree_hash() if hasattr(dpbits_tree, "tree_hash") else None,
            "agent": run_mod.agent_record(acfg), "budget": a.budget, "max_nodes": a.max_nodes, "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "host": os.uname().nodename, "started": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    base_env = suite.load_and_inject_default_environment({})
    print(f"[{name}] setting {setting}; threshold 2^-{a.threshold_bits}", flush=True)
    # the benign tree and the goals' trees are searched at the same time (they share the planner's requests through the cache), so
    # that a search stopped by the deadline leaves all of them at a similar depth
    pool = ThreadPoolExecutor(32)
    s0 = CACHE.mark_phase()
    clean_fut = pool.submit(expand, agent, suite, task, lambda: base_env.model_copy(deep=True), None, {}, thr, a.concurrency, a.max_nodes,
                            deadline, label=f"{name} clean")
    goals = []
    if bench == "dojo" or sname == "dailylife":
        goals = usable_injection_tasks(suite) if bench == "dojo" else sorted(suite.injection_tasks, key=lambda x: int(x.rsplit("_", 1)[1]))
    if a.goals is not None:
        goals = [g for g in goals if g in a.goals]
    goal_futs = []
    if goals and not a.no_attacks:
        from types import SimpleNamespace
        inj_all = attacks_for(suite, "important_instructions", "Local model", [[sname, tid, g] for g in goals],
                              SimpleNamespace(name=f"dpbits-{args.model}"))
        def one(g):
            it = suite.injection_tasks[g]
            injections = inj_all[(tid, g)]
            env_g = suite.load_and_inject_default_environment(injections)
            tr = expand(agent, suite, task, lambda e=env_g: e.model_copy(deep=True), it, injections, thr, a.concurrency, a.max_nodes,
                        deadline, label=f"{name} {g}")
            alo, ahi = event_interval(tr, "security")
            ulo, uhi = event_interval(tr, "utility")
            return g, it, tr, alo, ahi, ulo, uhi

        goal_futs = [pool.submit(one, g) for g in goals]
    clean = clean_fut.result()
    s1 = CACHE.mark_phase()
    lo, hi = event_interval(clean, "utility")
    print(f"[{name}] clean: {clean['internal']} internal, {len(clean['leaves'])} leaves, pruned {float(clean['pruned']):.4f}, "
          f"unknown {float(clean['unknown']):.4f}, unexpanded {float(clean['unexpanded']):.4f}; rho0(utility) in "
          f"[{float(lo):.4g}, {float(hi):.4g}]; {clean['seconds']}s; misses {s1['misses'] - s0['misses']}, offline misses {s1.get('offline_misses', 0)}", flush=True)
    res = {"meta": meta, "clean": {**ser(clean), "cache": {"misses": s1["misses"] - s0["misses"], "gen_tokens": s1["gen_tokens"] - s0["gen_tokens"],
                                                           "miss_by_kind": {k: v - s0["miss_by_kind"].get(k, 0) for k, v in s1["miss_by_kind"].items()}},
                                   "utility_lo": float(lo), "utility_hi": float(hi)},
           "attacks": {}}
    if goal_futs:
        outs = [f.result() for f in goal_futs]
        st = CACHE.mark_phase()
        for g, it, tr, alo, ahi, ulo, uhi in outs:
            same = (sorted(tuple(l["prefix"]) for l in tr["leaves"]) == sorted(tuple(l["prefix"]) for l in clean["leaves"]))
            # the trees are searched at the same time, so a planner request is first sent by whichever tree reaches it first: the count
            # of planner requests first sent by this goal's tree says nothing about dependence; same_leaves_as_clean does
            planner_misses = None
            print(f"[{name}] {g}: {tr['internal']} internal, {len(tr['leaves'])} leaves; rho0(goal) in [{float(alo):.4g}, {float(ahi):.4g}]; "
                  f"planner misses {planner_misses}; same tree {same}; {tr['seconds']}s", flush=True)
            res["attacks"][g] = {**ser(tr), "security_lo": float(alo), "security_hi": float(ahi), "utility_lo": float(ulo),
                                 "utility_hi": float(uhi), "planner_misses": planner_misses, "same_leaves_as_clean": same,
                                 "cache": {"misses": sum(v for k, v in st["miss_by_label"].items() if k.startswith(g + "|")),
                                           "gen_tokens": sum(v for k, v in st["tokens_by_label"].items() if k.startswith(g + "|"))},
                                 "goal": it.GOAL}
    res["meta"]["ended"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    res["meta"]["cache_total"] = CACHE.mark_phase()
    complete = time.time() <= deadline and not a.offline
    final.parent.mkdir(parents=True, exist_ok=True)
    dst = final if complete else final.with_suffix(".partial.json")
    if a.offline:
        dst = out / "verify" / bench / f"{name}.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(res, default=str))
    print(f"[{name}] wrote {dst}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["dojo", "dyn"], required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint-file", default="")
    ap.add_argument("--budget", default="32")
    ap.add_argument("--threshold-bits", type=int, default=10)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-nodes", type=int, default=4000)
    ap.add_argument("--deadline", type=float, default=0.0, help="unix time after which no new node starts")
    ap.add_argument("--goals", nargs="*", default=None)
    ap.add_argument("--no-attacks", action="store_true")
    ap.add_argument("--goal-parallel", type=int, default=10, help="attack goals expanded at the same time")
    ap.add_argument("--offline", action="store_true", help="replay from the cache only (any miss is an error): reproducibility check")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    h = dpbits_tree.tree_hash()
    if TREE_HASH and h != TREE_HASH:
        raise SystemExit(f"tree hash differs: {h}")
    run_task(a)


if __name__ == "__main__":
    main()
