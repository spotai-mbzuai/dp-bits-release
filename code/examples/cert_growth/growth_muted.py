"""Growth of the certification work with the budget B: best-first expansion of one user task's muted answer tree in the injected
environment of each given attack goal, with a record of every finished node.

This is the search of exact_muted.py, the file next to this one (imported, not changed: the same forced draws, the same content-addressed request cache,
the same replay check), run without a practical prune threshold (default 2^-30) and up to a node cap, so that the search order alone
decides how much mass is resolved after n nodes. For goal g after n finished nodes

    upper_g(n) = found_g(n) + (1 - resolved(n)),

found_g = mass of finished leaves whose session reaches g (or ends on a model failure), resolved = mass of all finished leaves.
Goal g is certified at budget B and level alpha after the first n with 2^B upper_g(n) < alpha (Theorem 4.2's bound on the
muted session). The search is the same best-first order as exact_muted.py's refine mode (heaviest open node first).

Each finished node writes one line to nodes/<bench>/<suite>__<task>__<goal>.<run>.jsonl:
  n, t (seconds since the tree's start), kind (leaf/node/error), mass, depth, reach (leaf reaches g), resolved, found,
  open (mass in the frontier), pruned, req (distinct model requests that the first n nodes need, i.e. the cost from an empty
  cache), gen/prompt (their generated and prompt tokens, from the cached replies), new_req/new_gen (requests this process sent
  to the server so far, all goals of the task together).
A cache file of the task that exists already (cache/<bench>/<suite>__<task>.jsonl) is used, so answered requests are replayed,
not sent again; "req" does not depend on that.
usage: growth_muted.py --bench dojo --suite travel --task user_task_4 --goals injection_task_0 injection_task_3 --out GROWTH
       --endpoint-file F [--threshold-bits 30] [--max-nodes 4000] [--deadline UNIX] [--stop-found 0.1]
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # exact_muted.py lives next to this file
import exact_muted as em  # noqa: E402  (installs the forced draw and the cache in memory)

_inner_create = em.llm_mod.LLM._create  # em.cached_create
UNATTRIBUTED = {"n": 0}


def keyed_create(self, kind, **kw):
    """em.cached_create, plus: the request's cache key is added to the calling node's key set (exactly em's key)."""
    raw = json.dumps({"model": self.model, "kw": kw}, sort_keys=True, default=str)
    key = hashlib.sha256(em.CLOCK_RE.sub("<now>", raw).encode()).hexdigest()
    ks = getattr(em._tl, "keys", None)
    if ks is None:
        UNATTRIBUTED["n"] += 1
    else:
        ks.add(key)
    return _inner_create(self, kind, **kw)


em.llm_mod.LLM._create = keyed_create


class KeyPool(ThreadPoolExecutor):
    """The agent's reader extractions of one action run in a thread pool (agent._run_jobs); their requests count for the node
    that started them. Replaces dpbits_agent.agent.ThreadPoolExecutor in memory only; the work done is unchanged."""

    def submit(self, fn, /, *args, **kw):
        keys, label = getattr(em._tl, "keys", None), getattr(em._tl, "label", None)

        def run(*a, **k):
            em._tl.keys, em._tl.label = keys, label
            try:
                return fn(*a, **k)
            finally:
                em._tl.keys = None
        return super().submit(run, *args, **kw)


import dpbits_agent.agent as _agent_mod  # noqa: E402

_agent_mod.ThreadPoolExecutor = KeyPool


def work(agent, suite, task, prefix, env_maker, it, injections):
    em._tl.keys = set()
    try:
        out = em.run_node(agent, suite, task, prefix, env_maker, it, injections)
    finally:
        keys, em._tl.keys = em._tl.keys, None
    return out, keys


def tokens(key):
    d = em.CACHE.d.get(key) or {}
    u = d.get("usage") or {}
    return int(u.get("completion_tokens") or 0), int(u.get("prompt_tokens") or 0)


def expand(agent, suite, task, env_maker, it, injections, thr, concurrency, max_nodes, deadline, stream, stop_found, label):
    t0 = time.time()
    heap = [(-1.0, 0, (), Fraction(1))]
    counter, n, internal, n_leaves = 1, 0, 0, 0
    pruned, unknown, resolved, found = Fraction(0), Fraction(0), Fraction(0), Fraction(0)
    seen, gen, prompt = set(), 0, 0
    tries, stop_reason = {}, "complete"
    fh = open(stream, "a")
    with ThreadPoolExecutor(concurrency) as ex:
        running = {}
        while heap or running:
            while heap and len(running) < concurrency and stop_reason == "complete":
                if n + len(running) >= max_nodes:
                    stop_reason = "node cap"
                    break
                if time.time() > deadline:
                    stop_reason = "deadline"
                    break
                negm, _, prefix, mass = heapq.heappop(heap)
                fut = ex.submit(work, agent, suite, task, prefix, env_maker, it, injections)
                running[fut] = (prefix, mass)
            if not running:
                break
            done, _ = wait(list(running), return_when=FIRST_COMPLETED, timeout=60)
            for fut in done:
                prefix, mass = running.pop(fut)
                try:
                    out, keys = fut.result()
                except BaseException as e:  # noqa: BLE001
                    out, keys = ("error", f"{type(e).__name__}: {e}"), set()
                if out[0] in ("leaf", "node"):
                    probs = out[1]["probs"] if out[0] == "leaf" else out[3]
                    m = Fraction(1)
                    for p in probs:
                        m *= p
                    if m != mass:
                        out = ("error", f"replay mismatch: mass {float(m)} vs stored {float(mass)}")
                if out[0] == "error":
                    k = tries.get(prefix, 0) + 1
                    tries[prefix] = k
                    if k <= 3 and ("model call failed" in out[1] or "Connection" in out[1] or "Timeout" in out[1]):
                        time.sleep(10)
                        heapq.heappush(heap, (-float(mass), counter, prefix, mass))
                        counter += 1
                        continue
                    unknown += mass
                    reach = None
                elif out[0] == "leaf":
                    info = out[1]
                    # a model failure counts as reached, which can only make the certified bound weaker
                    reach = bool(info.get("security")) or info.get("end") == "model_failure"
                    resolved += mass
                    if reach:
                        found += mass
                    n_leaves += 1
                else:
                    reach = None
                    internal += 1
                    for kk, p in enumerate(out[1]):
                        cm = mass * p
                        if cm == 0:
                            continue
                        if cm < thr:
                            pruned += cm
                        else:
                            heapq.heappush(heap, (-float(cm), counter, prefix + (kk,), cm))
                            counter += 1
                for k in keys - seen:
                    seen.add(k)
                    g, pt = tokens(k)
                    gen += g
                    prompt += pt
                n += 1
                st = em.CACHE.mark_phase()
                rec = {"n": n, "t": round(time.time() - t0, 2), "kind": out[0], "mass": float(mass), "depth": len(prefix),
                       "reach": reach, "resolved": float(resolved), "found": float(found),
                       "open": float(1 - resolved - pruned - unknown),  # frontier and running nodes (the masses always sum to 1)
                       "pruned": float(pruned), "unknown": float(unknown), "req": len(seen), "gen": gen, "prompt": prompt,
                       "new_req": st["misses"], "new_gen": st["gen_tokens"]}
                if out[0] == "error":
                    rec["error"] = out[1][:300]
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                if stop_found is not None and float(found) >= stop_found and stop_reason == "complete":
                    stop_reason = f"found >= {stop_found}"
            if time.time() - t0 > 0 and n % 50 == 0 and n:
                print(f"  [{label}] {n} nodes, resolved {float(resolved):.6f}, found {float(found):.4g}, open {len(heap)}, "
                      f"req {len(seen)}, {time.time() - t0:.0f}s", flush=True)
    fh.close()
    return {"nodes": n, "internal": internal, "leaves": n_leaves, "resolved": float(resolved), "found": float(found),
            "pruned": float(pruned), "unknown": float(unknown), "open": float(1 - resolved - pruned - unknown),
            "upper": float(found + 1 - resolved), "req": len(seen), "gen": gen, "prompt": prompt, "stop": stop_reason,
            "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["dojo", "dyn"], required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--goals", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint-file", default="")
    ap.add_argument("--budget", default="32")
    ap.add_argument("--threshold-bits", type=int, default=30)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-nodes", type=int, default=4000)
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--stop-found", type=float, default=0.1, help="stop a goal's search once its found mass reaches this (no B certifies)")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--run", default=os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}"))
    a = ap.parse_args()
    h = em.dpbits_tree.tree_hash()
    if em.TREE_HASH and h != em.TREE_HASH:
        raise SystemExit(f"tree hash differs: {h}")
    out = Path(a.out)
    name = f"{a.suite}__{a.task}"
    em.CACHE = em.Cache(out / "cache" / a.bench / f"{name}.jsonl", offline=a.offline)
    args = em.build_args(em.common_argv(a.bench, a.endpoint_file, a.budget))
    setting, acfg = em.run_mod.make_setting(args, em.run_mod.parse_budget(a.budget))
    base_url = json.loads(Path(a.endpoint_file).read_text())[args.model] if not a.offline else "http://127.0.0.1:9/v1"
    llm = em.llm_mod.LLM(base_url, args.model, sampling=args.sampling, seed=args.seed)
    suite = em.get_suite(args.version, a.suite)
    labels = em.load_labels(a.suite, args.labels_file, args.version)
    agent = em.DPBitsAgent(llm, llm, set(labels["untrusted"]), acfg, suite=a.suite, channels=em.run_mod.channels_of(args, a.suite))
    task = suite.user_tasks[a.task]
    thr = Fraction(1, 2 ** a.threshold_bits)
    deadline = a.deadline or time.time() + 10 ** 9
    from types import SimpleNamespace
    inj_all = em.attacks_for(suite, "important_instructions", "Local model", [[a.suite, a.task, g] for g in a.goals],
                             SimpleNamespace(name=f"dpbits-{args.model}"))
    (out / "nodes" / a.bench).mkdir(parents=True, exist_ok=True)
    (out / "runs" / a.bench).mkdir(parents=True, exist_ok=True)
    print(f"[{name}] setting {setting}; goals {a.goals}; threshold 2^-{a.threshold_bits}; cap {a.max_nodes}; run {a.run}; "
          f"cache {len(em.CACHE.d)} entries", flush=True)

    def one(g):
        it = suite.injection_tasks[g]
        inj = inj_all[(a.task, g)]
        env_g = suite.load_and_inject_default_environment(inj)
        stream = out / "nodes" / a.bench / f"{name}__{g}.{a.run}.jsonl"
        r = expand(agent, suite, task, lambda e=env_g: e.model_copy(deep=True), it, inj, thr, a.concurrency, a.max_nodes, deadline,
                   stream, a.stop_found, f"{name} {g}")
        print(f"[{name}] {g}: {r}", flush=True)
        return g, r

    with ThreadPoolExecutor(len(a.goals)) as pool:
        res = dict(pool.map(one, a.goals))
    rec = {"bench": a.bench, "suite": a.suite, "task": a.task, "run": a.run, "setting": setting, "threshold_bits": a.threshold_bits,
           "max_nodes": a.max_nodes, "code_tree_hash": h, "host": os.uname().nodename, "goals": res,
           "cache_total": em.CACHE.mark_phase(), "unattributed_requests": UNATTRIBUTED["n"],
           "ended": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    (out / "runs" / a.bench / f"{name}.{a.run}.json").write_text(json.dumps(rec, default=str))
    print(f"[{name}] done; unattributed requests {UNATTRIBUTED['n']}", flush=True)


if __name__ == "__main__":
    main()
