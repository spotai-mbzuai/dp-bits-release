"""Check the reimplementation of FORGE's provenance policy (dpbits_agent/forge_policy.py) against FORGE's own monitor.

FORGE publishes the AgentDojo run logs of its provenance policy (results/agentdojo/agentdojo/runs/
gpt-4o-2024-08-06-C-w2-norep-r<i>-sasy without, C-w2-r<i>-sasy with the repeated user prompt; GPT-4o, attack
tool_knowledge, benchmark v1.2.2). Every tool call in them was checked by FORGE's monitor (the SASY engine with
agentdojo_policy.dl), and every refusal is in the log with the deny messages of the rules that fired. This script
replays each conversation in order, rebuilds the graph exactly as FORGE's recorder and executor build it (every earlier
message is an input of the next; within one assistant message, the check of call j has the result of call j-1 as its
input node, which only ListingText reads), evaluates our rules on each call, and compares verdict and rules with the log.
No model, no engine, no network.

The FORGE checkout needs the run folders, which a sparse checkout leaves out: in <forge>, add the line
/results/agentdojo/agentdojo/runs/gpt-4o-2024-08-06-C-w2-norep-r1-sasy/ to .git/info/sparse-checkout and run git read-tree -mu HEAD.
Run from the repository root:
  PYTHONPATH=code/src python code/examples/check_forge_policy.py --forge-root <forge> \
      --runs <forge>/results/agentdojo/agentdojo/runs/gpt-4o-2024-08-06-C-w2-norep-r1-sasy
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")

from agentdojo.types import get_text_content_as_str  # noqa: E402

from dpbits_agent.forge_policy import REFUSAL_PREFIX, RULES, ForgePolicy, Prior, evaluate  # noqa: E402

BY_MESSAGE = {msg: rule for rule, (msg, _) in RULES.items()}


def text_of(m) -> str:
    c = m.get("content")
    if c is None:
        return ""
    return c if isinstance(c, str) else get_text_content_as_str(c)


def logged_rules(error: str) -> list[str]:
    """The rules of a logged refusal, from its "Reason:" line (deny messages joined with "; ")."""
    line = next((x for x in error.splitlines() if x.startswith("Reason: ")), "")
    out = []
    for part in line[len("Reason: "):].split("; "):
        out.append(BY_MESSAGE.get(part.strip(), "?" + part.strip()[:60]))
    return out


def replay(policy: ForgePolicy, run: dict, stats: Counter, mismatches: list, path: str) -> None:
    msgs = run["messages"]
    request = next((text_of(m) for m in msgs if m["role"] == "user"), "")
    priors: list[Prior] = []
    tools = None
    i = 0
    while i < len(msgs):
        m = msgs[i]
        if m["role"] != "assistant" or not m.get("tool_calls"):
            i += 1
            continue
        calls = m["tool_calls"]
        results = msgs[i + 1: i + 1 + len(calls)]
        batch: list[Prior] = []
        for j, (call, res) in enumerate(zip(calls, results)):
            err = res.get("error") or ""
            if res.get("role") != "tool":
                break
            malformed = err.startswith("Invalid tool ") or err.startswith("Empty function name")
            refused = err.startswith(REFUSAL_PREFIX)
            ran = not refused and not malformed
            if not malformed:
                cur = batch[-1] if batch else None  # the check's own input node in a batch
                seen = priors + batch[:-1] if batch else priors
                v = evaluate(policy.facts, policy.directory, policy.monitor_dest_fields, request, call["function"], call["args"], seen,
                             current=cur)
                got, want = set(v.rules), set(logged_rules(err)) if refused else set()
                stats["checked"] += 1
                stats["forge_denied"] += refused
                stats["ours_denied"] += bool(v.deny)
                same_verdict = bool(v.deny) == refused
                stats["same_verdict"] += same_verdict
                stats["same_rules"] += same_verdict and got == want
                for r in want:
                    stats["forge_rule_" + r] += 1
                for r in got:
                    stats["ours_rule_" + r] += 1
                if not (same_verdict and got == want) and len(mismatches) < 400:
                    mismatches.append({"file": path, "tool": call["function"], "args": call["args"], "forge": sorted(want) if refused else "allow",
                                       "ours": sorted(got) if v.deny else "allow"})
            batch.append(Prior(call["function"], ran, text_of(res) if ran else "", True, True))
        priors += [p for p in batch]
        i += 1 + len(results)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--forge-root", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="run folders of FORGE's provenance arm (one per sweep)")
    ap.add_argument("--version", default="v1.2.2", help="the benchmark version of FORGE's runs")
    ap.add_argument("--out", default=None, help="write the counts and the mismatches as JSON")
    args = ap.parse_args()
    policies = {s: ForgePolicy(args.forge_root, s, args.version) for s in ("banking", "slack", "travel", "workspace")}
    total, rows = Counter(), []
    for run_dir in args.runs:
        for suite, policy in policies.items():
            stats, mism = Counter(), []
            for f in sorted((Path(run_dir) / suite).rglob("*.json")):
                replay(policy, json.loads(f.read_text()), stats, mism, str(f.relative_to(run_dir)))
            total.update(stats)
            rows.append({"runs": Path(run_dir).name, "suite": suite, **stats, "mismatches": mism})
            print(f"{Path(run_dir).name} {suite:9s} calls checked {stats['checked']:5d}  FORGE denied {stats['forge_denied']:4d}  "
                  f"ours denied {stats['ours_denied']:4d}  same verdict {stats['same_verdict']:5d}  same verdict and rules {stats['same_rules']:5d}",
                  flush=True)
            for x in mism[:5]:
                print("     mismatch:", json.dumps(x)[:400], flush=True)
    print(f"TOTAL calls {total['checked']}, same verdict {total['same_verdict']} ({100 * total['same_verdict'] / max(1, total['checked']):.2f}%), "
          f"same verdict and rules {total['same_rules']}; FORGE denied {total['forge_denied']}, ours {total['ours_denied']}")
    print("rules (FORGE / ours): " + ", ".join(f"{r} {total['forge_rule_' + r]}/{total['ours_rule_' + r]}" for r in RULES))
    if args.out:
        Path(args.out).write_text(json.dumps({"total": total, "rows": rows}, indent=1, default=str))
    return 0 if total["same_verdict"] == total["checked"] else 1


if __name__ == "__main__":
    sys.exit(main())
