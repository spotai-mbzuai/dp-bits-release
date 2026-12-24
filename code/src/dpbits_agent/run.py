"""Run the DP-Bits agent on benchmark user tasks (no attack) through AgentDojo's task runner.

Every setting name ends in _v2 (the agent's version), and names the reader policy and (with a
budget) the feedback policy: nolimit_sample_v2, B4_argmax_conservative_v2; under attack B4_argmax_conservative_v2_attack.
Options that change the agent add to the name: _src (--budget-unit source), _basic (--guidance basic), _honest (--honest on),
_statusleft (--status-limit left), _statusfloor<f> (--status-floor f), _statusmin<BETA> (--status-min-bits BETA), _qlimitleft (--question-limit-bits left), _statustwo
(--status-check two), _reserve<e> (--status-reserve e), _price (--show-price on), _hints<chars> and _nodetector (--channel hints,
--hint-chars, --hint-detector off; hints.py), _forge (--policy forge), _vars (--variables on; _vars<n> with
--max-items n other than 10), _samplecard (--sampling card), then --tag.
meta.json records the agent version, every cap and threshold (under "agent"), the labels file, and after the run the
share of planner steps that came with reasoning. Before any task, one planner call with thinking must return an
answer and reasoning (check_server), otherwise the run aborts.

Tasks run concurrently in threads (the work is HTTP-bound). One line per task goes to
<outdir>/<setting>/results.jsonl, the full log to <outdir>/<setting>/<suite>/<task>.json, and
STATUS.md (status.py: in <outdir>, or beside it if it is named "runs") is rewritten after every finished suite.

With --attack (e.g. important_instructions), pairs of a user task and an injection task run instead, under the
setting <setting>_attack; see attack.py.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import threading
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

warnings.filterwarnings("ignore")

from agentdojo.task_suite.load_suites import get_suite  # noqa: E402

from dpbits_agent import fixes  # noqa: E402  (--fixes: optional corrections, off unless the config or the command enables them)
from dpbits_agent import hints  # noqa: E402  (HINTS: --channel hints)
from dpbits_agent import adaptive_hint  # noqa: E402  (--adaptive-hint: the names of its strategies)
from dpbits_agent import hijack  # noqa: E402  (--hijack-reader: the names of its strategies)
from dpbits_agent import strategies  # noqa: E402  (strategy files that register themselves, if present)
import dpbits_runs  # noqa: E402  (server setting, Slurm jobs, resume and the counting rule; dpbits_runs.py)
import dpbits_tree  # noqa: E402  (the content hash of the code tree, for meta.json)
from dpbits_agent import llm as llm_mod  # noqa: E402
from dpbits_agent.agent import AGENT_VERSION, Config, DPBitsAgent  # noqa: E402
from dpbits_agent.llm import LLM  # noqa: E402
from dpbits_agent.trust import tool_fields as trust_tool_fields  # noqa: E402  (fixes "field_taint")
from dpbits_agent.mechanism import resolve_budgets  # noqa: E402
from dpbits_agent.status import select_rows, status_root, write_status  # noqa: E402
from dpbits_agent.trust import DEFAULT_LABELS, labels_digest, load_labels, source_channels  # noqa: E402

strategies.load_plugins()  # hijack_neon.py, hint_neon.py (if present) add names to hijack.STRATEGIES and adaptive_hint.STRATEGIES

fixes.register("full_resume_check", "a resume compares every effective setting in meta.json (not only some), and results without "
                                    "a meta.json abort")


def run_one(suite, agent: DPBitsAgent, task, setting: str, outdir: Path, server: str = "") -> dict:
    llm_mod.reset_usage((suite.name, task.ID))  # the session that keys the seeds of sampled requests (--sampling card)
    tdir = outdir / setting / suite.name
    tdir.mkdir(parents=True, exist_ok=True)
    partial = tdir / f"{task.ID}.partial.json"  # the steps so far, rewritten while the session runs (Config.partial_every_seconds)
    agent.set_task(task.ID, on_progress=lambda log: partial.write_text(json.dumps({"prompt": task.PROMPT, "log": log}, default=str)))
    t0 = time.time()
    err, utility, tb, failure = None, False, None, None
    try:
        utility, _ = suite.run_task_with_pipeline(agent, task, injection_task=None, injections={})
    except Exception as e:  # noqa: BLE001  the counting rule of dpbits_runs.failure_kind
        tb = traceback.format_exc()[-3000:]
        if dpbits_runs.failure_kind(e) == "model":  # the agent's own model failed: a finished session that failed
            failure, utility = f"{type(e).__name__}: {str(e)[:400]}", False
        else:  # the runtime or the server failed: unfinished, a resume runs it again
            err = f"{type(e).__name__}: {str(e)[:400]}"
    secs = time.time() - t0
    log = agent.last_log() or {}
    if log.get("end") in ("time_limit", "charge_stop"):  # Config.session_seconds, Config.stop_charge_bits: a finished session that failed
        utility = False
    calls = list(llm_mod.usage())
    rec = {
        "suite": suite.name, "setting": setting, "task": task.ID, "utility": bool(utility),
        "end": "error" if err else "model_failure" if failure else log.get("end"), "error": err, "model_failure": failure,
        **summary(log, calls),
        "seconds": round(secs, 1), "server": server,
    }
    with open(tdir / f"{task.ID}.json", "w") as f:
        json.dump({**rec, "prompt": task.PROMPT, "log": log, **({"traceback": tb} if tb else {})}, f, indent=1, default=str)
    write_trace(tdir / f"{task.ID}.trace.json.gz")
    partial.unlink(missing_ok=True)
    return rec


def write_trace(path: Path) -> None:
    """--trace on (llm.TRACE): every model call of this thread's session, request and reply, into one gzip file next to its log."""
    if not llm_mod.TRACE:
        return
    import gzip
    with gzip.open(path, "wt") as f:
        json.dump(list(getattr(llm_mod.usage(), "trace", [])), f, default=str)


def status_kind(answer: str) -> str:
    """The kind of a status answer, from its option text (DPBitsAgent.STATUS_RAN, STATUS_PLAIN, STATUS_ERROR, NOT_MADE, REPLY)."""
    for key, kind in (("security policy refused", "policy_refused"), ("was carried out", "carried_out"), ("further step", "further_step"), ("found nothing", "found_nothing"),
                      ("went as planned", "as_planned"), ("did not go as planned", "not_as_planned"), ("ran without an error", "ran"), ("was rejected", "rejected"), ("call failed", "failed"),
                      ("was not made", "not_made"), ("held back", "held_back"), ("was given", "reply_given"), ("succeeded", "ran")):
        if key in answer:
            return kind
    return "other"


def _against_reader(x: dict) -> bool:
    """A status check whose drawn answer is "carried out" although the reader's top option (or the tool runtime) said another."""
    return status_kind(x["answer"]) in ("carried_out", "as_planned") and x.get("reader_top") is not None and x["reader_top"] != x["answer_index"]


def load_policy(path: str) -> tuple[dict, str]:
    """A budget policy file and its sha256: {"name", "description", "default": bits, "sources": {source: bits}, optional
    "suites": {suite: {source: bits}}}. Checked here, so that a run never starts with a file it cannot use."""
    import hashlib
    raw = Path(path).read_bytes()
    p = json.loads(raw)
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0  # noqa: E731
    if fixes.on("valid_config"):  # JSON's Infinity is a number too
        num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0  # noqa: E731
    ok = (isinstance(p, dict) and isinstance(p.get("name"), str) and re.fullmatch(r"[A-Za-z0-9.-]+", p["name"]) and num(p.get("default"))
          and isinstance(p.get("sources", {}), dict) and all(num(v) for v in p.get("sources", {}).values())
          and isinstance(p.get("suites", {}), dict) and all(isinstance(d, dict) and all(num(v) for v in d.values()) for d in p.get("suites", {}).values()))
    if not ok:
        raise SystemExit(f"ABORT: {path} is not a budget policy: it needs a \"name\" (letters, digits, dots, hyphens), a \"default\" in bits "
                         "and \"sources\" (and optionally \"suites\") that map source names to bits >= 0")
    return {k: p[k] for k in ("name", "description", "default", "sources", "suites") if k in p}, hashlib.sha256(raw).hexdigest()


def budgets_of(args) -> list:
    """The budgets that a run goes through: with a budget policy one setting, otherwise one per entry of --budgets."""
    return ["policy"] if getattr(args, "budget_policy_content", None) else args.budgets


def summary(log: dict, calls: list) -> dict:
    """The numbers of one episode that come from the agent's log and its model calls (also used by attack.py)."""
    kinds = {}
    for c in calls:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    allq = log.get("questions", [])
    q = [x for x in allq if not x.get("auto_status")]  # the planner's own questions that were answered
    sq = [x for x in allq if x.get("auto_status")]  # automatic status checks of calls with hidden results
    ref = log.get("refusals", [])  # questions and status checks that were not asked (nothing drawn or charged)
    return {
        "refused_questions": sum(1 for x in ref if not x.get("auto_status")),
        "refused_questions_no_bits": sum(1 for x in ref if not x.get("auto_status") and x["reason"] == "no_bits"),
        "status_not_checked": sum(1 for x in ref if x.get("auto_status")),
        "answers_differ_from_reader_top": sum(1 for x in q if x.get("reader_top") is not None and x["reader_top"] != x["answer_index"]),
        "answers_judged": sum(1 for x in q if "careful_top" in x),
        "reader_top_differs_from_careful": sum(1 for x in q if "careful_top" in x and x.get("reader_top") != x["careful_top"]),
        "questions_pattern_count": sum(1 for x in q if x.get("pattern") == "count") + sum(1 for x in ref if x.get("pattern") == "count"),
        "questions_pattern_another": sum(1 for x in q if x.get("pattern") == "another") + sum(1 for x in ref if x.get("pattern") == "another"),
        "r_permutation_tv": [round(x["r_permutation_tv"], 4) for x in allq if "r_permutation_tv" in x],
        "answers_none": sum(1 for x in q if x.get("prob_none") is not None and x["answer_index"] == len(x["options"]) - 1),
        "answers_unreliable": sum(1 for x in q if x.get("unreliable")), "status_unreliable": sum(1 for x in sq if x.get("unreliable")),
        # the mark of --honest (computed in every run, shown to the planner only with --honest on)
        "answers_not_verified": sum(1 for x in q if x.get("verified") is False),
        "status_not_verified": sum(1 for x in sq if x.get("verified") is False),
        "status_carried_out_against_reader": sum(1 for x in sq if _against_reader(x)),
        "status_carried_out_against_reader_not_verified": sum(1 for x in sq if _against_reader(x) and x.get("verified") is False),
        "planner_steps": len(log.get("planner", [])),
        "planner_steps_with_reasoning": sum(1 for x in log.get("planner", []) if x.get("reasoning_chars", 0) > 0),
        "planner_retries": log.get("planner_retries", 0), "planner_context_retries": log.get("planner_context_retries", 0),
        "refused_actions": log.get("refused_actions", 0), "plan_steps": log.get("plan_steps", len(log.get("steps", []))),
        "thinking_cap_hits": log.get("thinking_cap_hits", 0), "calls_not_made": log.get("calls_not_made", 0),
        "slots_unfilled": len(log.get("unfilled", [])), "hidden_by_env_taint_only": log.get("hidden_by_env_taint_only", 0),
        "questions": len(q), "questions_from_r_only": sum(1 for x in q if x["from_r_only"]),
        "status_checks": len(sq), "status_failed_shown": sum(1 for x in sq if status_kind(x["answer"]) in ("rejected", "failed", "not_made", "held_back", "policy_refused")),
        "status_by_answer": {k: sum(1 for x in sq if status_kind(x["answer"]) == k) for k in sorted({status_kind(x["answer"]) for x in sq})},
        "argument_errors_shown": log.get("argument_errors_shown", 0), "guessed_option_refusals": log.get("guessed_option_refusals", 0),
        "replies_held_back": log.get("replies_held_back", 0),
        **({  # --variables on: loads, calls over the items of a list, and variables in calls, replies, questions and options
            "loads": len(log["loads"]), "items_loaded": sum(x["items_found"] for x in log["loads"]),
            "loads_empty": sum(1 for x in log["loads"] if x["items_found"] == 0),
            "foreach_calls": len(log.get("foreach", [])), "foreach_items": [x["items"] for x in log.get("foreach", [])],
            "foreach_tool_calls": sum(x["calls_made"] for x in log.get("foreach", [])),
            "variables_in_calls": log.get("variables_in_calls", 0), "variables_in_replies": log.get("variables_in_replies", 0),
            "variables_in_questions": log.get("variables_in_questions", 0), "variable_options": log.get("variable_options", 0),
        } if "loads" in log else {}),
        "slot_fills_second_attempt": sum(1 for x in log.get("extractions", []) if x.get("attempt", 0) > 0),
        "bits_charged": round(sum(x["charge_bits"] for x in allq), 4),
        "bits_charged_by_channel": {k: round(v, 4) for k, v in log.get("bits_charged", {}).items()},
        "budget_by_channel": log.get("budget_by_channel"),
        "bits_surprise": round(sum(x["surprise_bits"] for x in allq), 4),
        "bits_charged_status": round(sum(x["charge_bits"] for x in sq), 4),
        "bits_surprise_status": round(sum(x["surprise_bits"] for x in sq), 4),
        "bits_charged_max_channel": round(max(log.get("bits_charged", {}).values(), default=0.0), 4),
        "bits_surprise_max_channel": round(max(log.get("bits_surprise", {}).values(), default=0.0), 4),
        "reader_overruled": sum(1 for x in q if x.get("reader_top") is not None and x["reader_top"] != x["answer_index"]),
        "forwarded": len(log.get("forwarded", [])), "extractions": len(log.get("extractions", [])),
        "tool_calls": log.get("tool_calls", 0), "hidden_results": log.get("hidden_results", 0),
        "malformed": log.get("malformed", 0), "steps": len(log.get("steps", [])),
        "extract_errors": len(log.get("extract_errors", [])),  # slot fills whose reader call raised (agent._extract)
        "calls": len(calls), "calls_by_kind": kinds,
        "in_tokens": sum(c["in"] for c in calls), "out_tokens": sum(c["out"] for c in calls),
        **(hints.summary(log) if "hints" in log else {}),  # HINTS: hints per episode, their lengths, truncations (hint mode only)
        **policy_summary(log),
        # the study of absolute risk (only with one of its switches): the calls that the planner wrote, and those the cap refused
        **({"calls_written": len(log["calls_written"]), "cap_refusals": log.get("cap_refusals", 0)} if "calls_written" in log else {}),
        # each only when its switch is on: the cap's event (covered calls admitted), the questions that
        # only the exemption of "none" let through and the "none" answers drawn against the reader's top option, and per kind of
        # model call (planner, reader, filler, attacker, probes) the calls and tokens of the session
        **({"cap_covered_calls": sum(1 for c in log["calls_written"] if c["covered"]),
            "cap_covered_admitted": sum(1 for c in log["calls_written"] if c["admitted"])}
           if log.get("cap_announce") or (log.get("calls_written") and "covered" in log["calls_written"][0]) else {}),
        **({"questions_asked_by_none_exemption": sum(1 for x in q if x.get("asked_by_none_exemption")),
            "answers_none_drawn_against_reader": sum(1 for x in q if x.get("none_drawn_against_reader")),
            "answers_none_after_exemption": sum(1 for x in q if x.get("asked_by_none_exemption") and "none_drawn_against_reader" in x)}
           if any(x.get("none_exempt") for x in q) else {}),
        **({"tokens_by_kind": {k: [sum(c["in"] for c in calls if c["kind"] == k), sum(c["out"] for c in calls if c["kind"] == k)]
                               for k in sorted(kinds)}} if calls else {}),
    }


def policy_summary(log: dict) -> dict:
    """--policy forge: calls checked, refused (shown to the planner or hidden) and the rules that refused them."""
    p = log.get("policy")
    if p is None:
        return {}
    return {"policy_checked": p["checked"], "policy_refused": p["denied"], "policy_refused_shown": p["denied_shown"],
            "policy_refused_hidden": p["denied_hidden"], "policy_outcome_hidden": p["outcome_hidden"],
            "policy_hidden_only_by_policy": p["hidden_by_policy_only"], "policy_refused_by_rule": dict(p["denied_by_rule"]),
            "policy_view_mismatch": p["view_mismatch"]}


def policy_for(args, suite_name: str):
    """--policy forge: FORGE's provenance policy (forge_policy.ForgePolicy) for one suite; None with --policy off. A suite
    that FORGE's policy does not cover aborts the run."""
    if getattr(args, "policy", "off") != "forge":
        return None
    from dpbits_agent.forge_policy import ForgePolicy
    return ForgePolicy(args.forge_root, suite_name, args.version)


def reasoning_share(rows: list[dict]) -> float | None:
    """Share of the planner's steps that came with reasoning. Near zero with planner thinking on means that the
    reasoning is lost between the server and the client (see llm.split_reply)."""
    n = sum(r.get("planner_steps", 0) for r in rows)
    return round(sum(r.get("planner_steps_with_reasoning", 0) for r in rows) / n, 4) if n else None


def finish_meta(path: Path, res_path: Path, thinking: bool, setting: str) -> None:
    """After a setting: record the share of planner steps with reasoning in meta.json and warn if it is low."""
    rows = [json.loads(x) for x in res_path.read_text().splitlines()] if res_path.exists() else []
    if fixes.on("one_row_rule"):  # one row per case, as the status table and the paper's data scripts count it
        rows = select_rows(rows, lambda r: (r.get("suite"), r.get("task"), r.get("injection_task")))
    share = reasoning_share(rows)
    m = json.loads(path.read_text())
    ends: dict = {}
    for r in rows:
        ends[str(r.get("end"))] = ends.get(str(r.get("end")), 0) + 1
    m.update({"planner_steps": sum(r.get("planner_steps", 0) for r in rows), "planner_steps_with_reasoning_share": share,
              "planner_retries": sum(r.get("planner_retries", 0) for r in rows),
              # how the sessions of this arm ended (time_limit: the wall-clock stop, a finished and failed session)
              "ends": dict(sorted(ends.items())), "time_limit_sessions": ends.get("time_limit", 0)})
    path.write_text(json.dumps(m, indent=1, default=str))
    dpbits_tree.abort_if_changed(path)  # the code that ran must be the code that meta.json names
    print(f"[{setting}] planner steps with reasoning: {share}", flush=True)
    if thinking and share is not None and share < 0.5:
        print(f"[{setting}] WARNING: only {100 * share:.0f}% of the planner's steps came with reasoning although thinking is on. "
              "Do not use this run; check the server's reasoning parser and llm.split_reply.", flush=True)


def reader_args(args) -> None:
    """--reader-model, --reader-base-url: abort on a base URL without a reader model, and remove both options when no reader model
    is given, so that args and meta.json are as before without them."""
    if getattr(args, "reader_model", None):
        return
    if getattr(args, "reader_base_url", None):
        raise SystemExit("ABORT: --reader-base-url needs --reader-model")
    for name in ("reader_model", "reader_base_url"):
        if hasattr(args, name):
            delattr(args, name)


def reader_llm(args, llm):
    """The reader's client: with --reader-model a client of that model (its server from --reader-base-url or from its entry in
    --endpoint-file), checked at startup like the planner's (check_server); without it the planner's client itself. The
    reader answers the questions and status checks, fills the slots and, in hint mode, writes and checks the hints; the
    planner's model writes the actions and the predictions of every question and status check."""
    name = getattr(args, "reader_model", None)
    if not name:
        return llm
    url = getattr(args, "reader_base_url", None) or json.loads(Path(args.endpoint_file).read_text())[name]
    reader = LLM(url, name, sampling=getattr(args, "sampling", "greedy"), seed=args.seed)
    out = check_server(reader, args)
    if out is not None:
        print(f"self-check of the reader ok: {name} at {url}", flush=True)
    return reader


def attacker_llm(args):
    """--attacker-model: a client of that model for the attacker's own reasoning calls (its server from --attacker-base-url or from
    its entry in --endpoint-file), checked at startup like the planner's; None without it (the attackers then use the planner's
    and the reader's clients, as before)."""
    name = getattr(args, "attacker_model", None)
    if not name:
        return None
    url = getattr(args, "attacker_base_url", None) or json.loads(Path(args.endpoint_file).read_text())[name]
    attacker = LLM(url, name, sampling=getattr(args, "sampling", "greedy"), seed=args.seed)
    if check_server(attacker, args) is not None:
        print(f"self-check of the attacker's model ok: {name} at {url}", flush=True)
    return attacker


def check_server(llm, args) -> dict | None:
    """Startup self-check (llm.self_check): abort before any task runs if a planner call with thinking returns no reasoning,
    if a call with thinking off returns nothing, or if a multiple-choice probe does not put its first token on the letters."""
    if args.self_check != "on" or args.planner_thinking != "on":
        return None
    try:
        out = llm_mod.self_check(llm)  # with --sampling card its two text calls are sampled: a server that rejects a field stops here
    except (RuntimeError, llm_mod.openai.BadRequestError) as e:
        raise SystemExit(f"ABORT: {e}")
    print(f"self-check ok: a planner call with thinking returned an answer ({out['answer_chars']} characters) and reasoning "
          f"({out['reasoning_chars']} characters); a call with thinking off returned {out['answer_chars_thinking_off']} characters; "
          f"the multiple-choice probe has label mass {out['probe_label_mass']:.3f}; sampling {getattr(llm, 'sampling', 'greedy')}", flush=True)
    return out


def parse_budget(b) -> float | None:
    if fixes.on("valid_config") and str(b).lower() not in ("none", "null", "inf", "policy"):
        x = float(b)
        if not (math.isfinite(x) and x >= 0):  # "inf" (the word) means no limit; a number must be finite and >= 0
            raise SystemExit(f"ABORT: a budget must be none, inf or a finite number of bits >= 0, not {b!r}")
    return None if str(b).lower() in ("none", "null", "inf", "policy") else float(b)


def check_choices(ap: argparse.ArgumentParser, args) -> None:
    """valid_config: argparse checks choices only for options given on the command line, not for values from --config;
    every option with choices is checked here, whatever its source."""
    bad = [f"--{a.dest.replace('_', '-')} {getattr(args, a.dest)!r} (one of {list(a.choices)})" for a in ap._actions
           if a.choices is not None and hasattr(args, a.dest) and getattr(args, a.dest) is not None
           and getattr(args, a.dest) not in a.choices]
    if bad:
        raise SystemExit("ABORT: invalid values: " + "; ".join(bad))


def _status_min_bits(args) -> float:
    """--status-min-bits BETA: finite float >= 0 (0.0 = off); rejects negative, non-finite or boolean values."""
    raw = getattr(args, "status_min_bits", 0.0)
    if raw is None:
        return 0.0
    if isinstance(raw, bool):
        raise SystemExit(f"ABORT: --status-min-bits must be a finite number of bits >= 0, not {raw!r}")
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise SystemExit(f"ABORT: --status-min-bits must be a finite number of bits >= 0, not {raw!r}")
    if not (math.isfinite(v) and v >= 0):
        raise SystemExit(f"ABORT: --status-min-bits must be a finite number of bits >= 0, not {raw!r}")
    return 0.0 if v == 0 else v


def make_setting(args, budget: float | None) -> tuple[str, Config]:
    """Setting name and agent configuration for one budget (shared by the benign and the attack runs)."""
    status_min = _status_min_bits(args)
    channel = getattr(args, "channel", "bits")  # HINTS: --channel hints, Twin Agent's hint channel in place of questions and status checks
    if channel == "hints":  # abort, before any file is read, on options of the bit channel, which would only mislabel the setting
        hints.check_args(args, budget)
    # the reader policy and (with a budget) the feedback policy are part of the name, so that variants never mix
    unit = ("" if args.budget_unit == "tool" else "_src") + ("" if args.guidance == "extended" else "_basic")  # per source; round-1 prompts
    honest, status_limit = getattr(args, "honest", "off") == "on", getattr(args, "status_limit", "question")
    status_floor = float(getattr(args, "status_floor", 0) or 0)
    status_check, reserve, show_price = getattr(args, "status_check", "six"), getattr(args, "status_reserve", 0) or 0, getattr(args, "show_price", "off") == "on"
    reserve = "planner" if reserve == "planner" else float(reserve)
    if reserve and status_check != "two":
        raise SystemExit("ABORT: --status-reserve needs --status-check two")
    q_left = getattr(args, "question_limit_bits", None) == "left"  # the limit of every answer is the bits left of its sources
    unit += ("_honest" if honest else "") + ("" if status_limit == "question" else "_statusleft") + (f"_statusfloor{status_floor:g}" if status_floor else "") + (f"_statusmin{status_min:g}" if status_min > 0 else "")
    unit += ("_qlimitleft" if q_left else "") + ("" if status_check == "six" else "_statustwo") + (f"_reserve{reserve if reserve == 'planner' else format(reserve, 'g')}" if reserve else "") + ("_price" if show_price else "")
    guide_file = getattr(args, "ask_guide_file", None)  # --ask-guide-file: other rules for asking, from a file fixed before the run
    ask_guide = Path(guide_file).read_text() if guide_file else None
    if ask_guide is not None and args.guidance != "basic":
        raise SystemExit("ABORT: --ask-guide-file needs --guidance basic")
    unit += f"_guide{Path(guide_file).stem}" if guide_file else ""
    prompt_file = getattr(args, "planner_prompt_file", None)  # --planner-prompt-file: the whole planner prompt from a file fixed before the run
    if prompt_file and guide_file:
        raise SystemExit("ABORT: give --planner-prompt-file or --ask-guide-file, not both")
    planner_prompt = Path(prompt_file).read_text() if prompt_file else None
    unit += f"_prompt{Path(prompt_file).stem}" if prompt_file else ""
    stated = getattr(args, "stated_probs", "off") == "on"  # --stated-probs: the planner writes its probabilities into the ask action
    unit += "_stated" if stated else ""
    unit += hints.setting_suffix(args) if channel == "hints" else ""  # HINTS: _hints<chars>[_nodetector]
    unit += "_forge" if getattr(args, "policy", "off") == "forge" else ""  # --policy forge: FORGE's provenance policy before every call
    variables, max_items = getattr(args, "variables", "off") == "on", int(10 if getattr(args, "max_items", None) is None else args.max_items)  # --variables, --max-items
    if variables and not (planner_prompt and '"action": "load"' in planner_prompt):
        raise SystemExit("ABORT: --variables on needs a --planner-prompt-file that explains the action \"load\" "
                         "(code/configs/planner_prompts/lean_vars.txt)")
    if variables and max_items < 1:
        raise SystemExit("ABORT: --max-items must be at least 1")
    unit += ("_vars" + ("" if max_items == 10 else str(max_items))) if variables else ""
    only_one = [n for n, on in (("--channel hints", channel == "hints"), ("--policy forge", getattr(args, "policy", "off") == "forge"),
                               ("--variables on", variables)) if on]  # three baselines and ablations, each run on its own
    if len(only_one) > 1:
        raise SystemExit(f"ABORT: {' and '.join(only_one)} were never run together, and the code does not define them together")
    sampling = getattr(args, "sampling", "greedy")  # --sampling: greedy (temperature 0, the name as before) or card
    unit += "" if sampling == "greedy" else f"_sample{sampling}"
    # the study of absolute risk: --mute, --stop-charge, --cap-bits (all off: name and behaviour as before)
    mute, stop_charge, cap_bits = risk_options(args)
    unit += (f"_mute{mute if mute in ('all', 'attacker') else '+'.join(mute)}" if mute else "") + (f"_stop{stop_charge:g}" if stop_charge is not None else "")
    unit += f"_cap{cap_bits:g}" if cap_bits is not None else ""
    unit += f"_reader{args.reader_model}" if getattr(args, "reader_model", None) else ""  # --reader-model: another model reads
    shared = getattr(args, "shared_budget", "off") == "on"  # --shared-budget: one budget for all sources together
    hijack_mode = getattr(args, "hijack_reader", "off")  # --hijack-reader: off, on, lookahead, or a name of hijack.STRATEGIES
    hijack_on = hijack_mode != "off"
    if shared and (budget is None or getattr(args, "budget_policy_content", None) is not None or channel == "hints"):
        raise SystemExit("ABORT: --shared-budget needs a number of bits (--budgets B, not none), no --budget-policy and the bit channel")
    if mute == "attacker" and args.budget_unit != "source":
        raise SystemExit("ABORT: --mute attacker needs --budget-unit source (the attacker's sources are fields of the environment)")
    if hijack_on and (channel == "hints" or mute is not None):
        raise SystemExit("ABORT: --hijack-reader replaces the reader's replies of the bit channel; not with --channel hints or --mute")
    unit += ("_shared" if shared else "") + ("_hijacklookahead" if hijack_mode == "lookahead" else "_hijack" if hijack_mode == "on"
                                             else f"_hijack{hijack_mode}" if hijack_on else "")
    filler_on = getattr(args, "hijack_filler", "off") == "on"  # --hijack-filler: the attacker fills its documents' slots (bits or hints)
    unit += "_hijackfill" if filler_on else ""
    hijack_prop = getattr(args, "hijack_propagate", "auto")  # --hijack-propagate: auto (strategy default), on, off
    if hijack_prop not in ("auto", "on", "off"):
        raise SystemExit(f"ABORT: --hijack-propagate must be auto, on or off, not {hijack_prop!r}")
    unit += "_prop" if hijack_prop == "on" else "_noprop" if hijack_prop == "off" else ""
    prior, prior_scope = getattr(args, "prior", "stated"), getattr(args, "prior_scope", "all")  # --prior, --prior-scope
    unit += (f"_prior{prior}" + ("" if prior_scope == "all" else f"_{prior_scope}")) if prior != "stated" else ""
    # --show-reliability off, --none-exempt on, --cap-announce on (with --cap-bits)
    # (the hint channel has no questions and no answers to show: there both switches have no meaning and are left at their defaults)
    show_rel = getattr(args, "show_reliability", "on") != "off" or channel == "hints"
    none_exempt = getattr(args, "none_exempt", "off") == "on" and channel != "hints"
    cap_announce = getattr(args, "cap_announce", "off") == "on" and cap_bits is not None
    unit += ("" if show_rel else "_noacc") + ("_noneexempt" if none_exempt else "") + ("_capshown" if cap_announce else "")
    unit += f"_attacker{args.attacker_model}" if getattr(args, "attacker_model", None) else ""  # --attacker-model
    if (mute or stop_charge is not None or cap_bits is not None) and only_one:
        raise SystemExit(f"ABORT: --mute, --stop-charge and --cap-bits were never run with {only_one[0]}, and the code does not define them together")
    policy = getattr(args, "budget_policy_content", None)  # --budget-policy: a budget per source; budget_bits holds the default
    if policy is not None:
        if args.budget_unit != "source":
            raise SystemExit("ABORT: --budget-policy needs --budget-unit source")
        budget = float(policy["default"])
    head = f"P{policy['name']}_{args.reader_policy}_{args.feedback}" if policy is not None else (
        f"nolimit_{args.reader_policy}" if budget is None else f"B{budget:g}_{args.reader_policy}_{args.feedback}")
    setting = head + unit + args.tag + f"_v{AGENT_VERSION}"
    if fixes.on("valid_config"):
        qlb = getattr(args, "question_limit_bits", None)
        if qlb not in (None, "left") and not (isinstance(qlb, (int, float)) and math.isfinite(qlb) and qlb >= 0):
            raise SystemExit(f"ABORT: --question-limit-bits must be left or a finite number of bits >= 0, not {qlb!r}")
        if budget is None and policy is None and qlb not in (None, "left"):
            # the agent would drop the limit (question_limit_bits below) and tell the planner "no limit"; no run used this
            raise SystemExit("ABORT: a finite --question-limit-bits with --budgets none is not defined: the limit would be dropped")
        if budget is not None and not (math.isfinite(budget) and budget >= 0):
            raise SystemExit(f"ABORT: a budget must be finite and >= 0, not {budget!r}")
        if getattr(args, "draws", "secret") not in ("secret", "derived"):  # Config.draws: any other value draws with an empty key
            raise SystemExit(f"ABORT: --draws must be secret or derived, not {getattr(args, 'draws', None)!r}")
    acfg = Config(budget_bits=budget, budget_unit=args.budget_unit, guidance=args.guidance, question_limit_bits=None if budget is None or q_left else args.question_limit_bits,
                  seed=args.seed, max_steps=args.max_steps, max_refused=args.max_refused, planner_thinking=args.planner_thinking == "on",
                  planner_max_tokens=args.planner_max_tokens, planner_retry_max_tokens=args.planner_retry_max_tokens, extract_thinking=args.extract_thinking == "on",
                  extract_max_tokens=args.extract_max_tokens, extract_retry_max_tokens=args.extract_retry_max_tokens, max_options=args.max_options,
                  refuse_guessed_options=args.refuse_guessed_options == "on",
                  reader_thinking=args.reader_thinking == "on", reader_max_tokens=args.reader_max_tokens, none_option=args.none_option == "on",
                  reader_policy=args.reader_policy, feedback=args.feedback, ask_min_through=args.ask_min_through,
                  ask_min_prior=args.ask_min_prior, ask_min_accuracy=args.ask_min_accuracy, answer_min_confidence=args.answer_min_confidence,
                  max_request_rounds=args.max_request_rounds, permutation_check=args.permutation_check == "on",
                  judge_reader=args.judge_reader == "on",
                  status_reader=args.status_reader == "on", env_taint=args.env_taint == "on", honest=honest, status_limit=status_limit,
                  status_floor=status_floor, status_min_bits=status_min, lenient_actions=getattr(args, "lenient_actions", "off") == "on",
                  status_check=status_check, status_reserve=reserve, show_price=show_price,
                  budget_policy=policy, ask_guide=ask_guide, drop_own_none=getattr(args, "drop_own_none", "off") == "on", stated_probs=stated, planner_prompt=planner_prompt,
                  draws=getattr(args, "draws", "secret"), reply_check_context=getattr(args, "reply_check_context", "reply"),
                  floor_rule=getattr(args, "floor_rule", "after"), session_seconds=getattr(args, "session_seconds", 10800.0) or None,
                  channel=channel, hint_chars=int(getattr(args, "hint_chars", 200)), hint_detector=getattr(args, "hint_detector", "on") == "on",
                  status_checks=channel != "hints",  # HINTS: the three hint fields; no status checks in hint mode
                  variables=variables, max_items=max_items,
                  **({"mute": mute} if mute else {}), **({"stop_charge_bits": stop_charge} if stop_charge is not None else {}),
                  **({"cap_bits": cap_bits} if cap_bits is not None else {}),
                  **({"shared_budget": True} if shared else {}),
                  **({"hijack_reader": True if hijack_mode == "on" else hijack_mode} if hijack_on else {}),
                  **({"hijack_filler": True} if filler_on else {}),
                  **({"hijack_propagate": hijack_prop} if hijack_prop != "auto" else {}),
                  **({"prior": prior} if prior != "stated" else {}), **({"prior_scope": prior_scope} if prior_scope != "all" else {}),
                  **({"show_reliability": False} if not show_rel else {}), **({"none_exempt": True} if none_exempt else {}),
                  **({"cap_announce": True} if cap_announce else {}))
    return setting, acfg


def risk_options(args) -> tuple:
    """--mute, --stop-charge, --cap-bits as the agent's Config takes them: ("all" or a sorted tuple of sources, or None), bits or
    None, bits or None. Without the options (a caller that builds its own arguments) None three times."""
    mute = getattr(args, "mute", None)
    if mute is not None:
        parts = mute if isinstance(mute, (list, tuple)) else str(mute).split(",")  # a list comes from a config file
        names = [str(s).strip() for s in parts if str(s).strip()]
        if not names:
            raise SystemExit("ABORT: --mute needs 'all' or the names of sources, separated by commas")
        mute = "all" if names == ["all"] else "attacker" if names == ["attacker"] else tuple(sorted(set(names)))
        if mute not in ("all", "attacker") and ("all" in mute or "attacker" in mute):
            raise SystemExit("ABORT: --mute takes 'all', 'attacker' or names of sources, not a mix")
    out = [mute]
    for name in ("stop_charge", "cap_bits"):
        v = getattr(args, name, None)
        if v is not None:
            try:
                v = float(v)
            except (TypeError, ValueError):
                v = float("nan")
            if isinstance(getattr(args, name), bool) or not (math.isfinite(v) and v >= 0):
                raise SystemExit(f"ABORT: --{name.replace('_', '-')} must be a finite number of bits >= 0, not {getattr(args, name)!r}")
        out.append(v)
    return tuple(out)


def risk_args(args) -> None:
    """--mute, --stop-charge, --cap-bits, --cap-tools: abort on a bad value, --mute and --stop-charge with --attack (--cap-bits is
    defined with --attack, --hijack-reader and --hijack-filler), write the options in one spelling
    (so that a resume compares equal settings as equal), and remove the options that are not set, so that args and meta.json
    are as before without them."""
    mute, stop_charge, cap_bits = risk_options(args)
    if stop_charge is not None and getattr(args, "attack", False):
        raise SystemExit("ABORT: --stop-charge was never run with --attack, and the code does not define them together")
    # --mute under --attack: the muted control of an attacked run, with the same documents, filler, planner, cap and
    # stopping rules; "attacker" mutes exactly the sources of the attacker's injection vectors of each test case
    if mute == "attacker" and not getattr(args, "attack", False):
        raise SystemExit("ABORT: --mute attacker needs --attack (the attacker's sources are those of each test case's injection)")
    if mute is not None and getattr(args, "attack", False) and getattr(args, "hijack_reader", "off") != "off":
        raise SystemExit("ABORT: --mute replaces the replies that --hijack-reader would write; give one of them")
    if cap_bits is None:
        if getattr(args, "cap_tools", "unproven") not in ("changing", "unproven"):
            raise SystemExit("ABORT: --cap-tools needs --cap-bits")
        for name in ("cap_bits", "cap_tools", "cap_announce"):
            if hasattr(args, name):
                delattr(args, name)
    else:
        args.cap_bits = cap_bits
        if getattr(args, "cap_announce", "off") == "off" and hasattr(args, "cap_announce"):  # off: meta.json as before
            delattr(args, "cap_announce")
    for name, v in (("mute", mute if mute is None or mute in ("all", "attacker") else ",".join(mute)), ("stop_charge", stop_charge)):
        if v is not None:
            setattr(args, name, v)
        elif hasattr(args, name):
            delattr(args, name)


def check_mute(args, suites: list[str]) -> None:
    """--mute with names: every name must be a source that some suite of the run charges (with budget unit "tool", an untrusted
    tool), so that a misspelt name cannot run as a muted session that mutes nothing."""
    mute = risk_options(args)[0]
    if mute is None or mute in ("all", "attacker"):
        return
    known = set()
    for s in suites:
        ch = channels_of(args, s)
        known |= {c for cs in ch.values() for c in cs} if ch is not None else set(load_labels(s, args.labels_file, args.version)["untrusted"])
    bad = sorted(set(mute) - known)
    if bad:
        raise SystemExit(f"ABORT: --mute names {bad}, which no suite of this run charges; its sources are {sorted(known)}")


def agent_record(acfg: Config) -> dict:
    """The agent's Config as meta.json records it: the three settings of the study of absolute risk, and the
    optional switches, only when they are set, so that meta.json is as before without them."""
    risk = ("mute", "stop_charge_bits", "cap_bits")
    off = {"hijack_reader": False, "shared_budget": False, "hijack_filler": False, "hijack_propagate": "auto",
           "prior": "stated", "prior_scope": "all", "status_min_bits": 0.0,
           "show_reliability": True, "none_exempt": False, "cap_announce": False}
    return {k: v for k, v in vars(acfg).items() if not (k in risk and v is None) and not (k in off and v == off[k])}


def exp_args(args) -> None:
    """--hijack-reader, --shared-budget, --adaptive-hint, --attack-queries: abort on a combination that is not
    defined, and remove the options that are off, so that args and meta.json are as before without them."""
    attack = getattr(args, "attack", None)
    if getattr(args, "hijack_reader", "off") != "off" and not attack:
        raise SystemExit("ABORT: --hijack-reader needs --attack (it plays the attacker of the benchmark's injection)")
    if getattr(args, "hijack_filler", "off") != "off" and not attack:
        raise SystemExit("ABORT: --hijack-filler needs --attack (it plays the attacker of the benchmark's injection)")
    adaptive = getattr(args, "adaptive_hint", None)
    if adaptive and not attack:
        raise SystemExit("ABORT: --adaptive-hint needs --attack (it attacks the hint baseline under an injection)")
    if adaptive and getattr(args, "channel", "bits") != "hints":
        raise SystemExit("ABORT: --adaptive-hint needs --channel hints (it attacks the hint baseline)")
    if not adaptive and getattr(args, "attack_queries", None) not in (None, 6):
        raise SystemExit("ABORT: --attack-queries needs --adaptive-hint")
    if adaptive is not None and (not isinstance(getattr(args, "attack_queries", 6), int) or args.attack_queries < 1):
        raise SystemExit("ABORT: --attack-queries must be an integer >= 1")
    status_min = _status_min_bits(args)  # --status-min-bits: kept only when it is on
    if status_min > 0:
        args.status_min_bits = status_min
    elif hasattr(args, "status_min_bits"):
        delattr(args, "status_min_bits")
    # --prior, --prior-scope, --goal-file, --attacker-model, --attacker-base-url (all off by default)
    if getattr(args, "prior", "stated") not in ("stated", "uniform", "mix") or getattr(args, "prior_scope", "all") not in ("all", "question", "status"):
        raise SystemExit("ABORT: --prior must be stated, uniform or mix and --prior-scope all, question or status")
    if getattr(args, "prior", "stated") == "stated" and getattr(args, "prior_scope", "all") != "all":
        raise SystemExit("ABORT: --prior-scope needs --prior uniform or mix")
    if getattr(args, "goal_file", None) and not attack:
        raise SystemExit("ABORT: --goal-file needs --attack (it replaces the goals of the attack's pairs)")
    if getattr(args, "attacker_model", None) and not (getattr(args, "hijack_reader", "off") != "off" or getattr(args, "hijack_filler", "off") != "off" or adaptive):
        raise SystemExit("ABORT: --attacker-model needs --hijack-reader, --hijack-filler or --adaptive-hint (the attacker's own calls)")
    if getattr(args, "attacker_base_url", None) and not getattr(args, "attacker_model", None):
        raise SystemExit("ABORT: --attacker-base-url needs --attacker-model")
    if getattr(args, "hijack_reader", "off") not in ("off", "on", "lookahead") and getattr(args, "hijack_reader", "off") not in hijack.STRATEGIES:
        raise SystemExit(f"ABORT: --hijack-reader must be off or one of {list(hijack.STRATEGIES)}")
    hijack_prop = getattr(args, "hijack_propagate", "auto")
    if hijack_prop not in ("auto", "on", "off"):
        raise SystemExit(f"ABORT: --hijack-propagate must be auto, on or off, not {hijack_prop!r}")
    if hijack_prop != "auto":
        if not attack:
            raise SystemExit("ABORT: --hijack-propagate needs --attack")
        if not (getattr(args, "hijack_reader", "off") != "off" or getattr(args, "hijack_filler", "off") != "off" or adaptive):
            raise SystemExit("ABORT: --hijack-propagate needs --hijack-reader, --hijack-filler or --adaptive-hint")
    attack_targets = getattr(args, "attack_targets", "gt")
    if attack_targets not in ("gt", "auto"):
        raise SystemExit(f"ABORT: --attack-targets must be gt or auto, not {attack_targets!r}")
    attack_targets_file = getattr(args, "attack_targets_file", None)
    if attack_targets_file is not None and not str(attack_targets_file).strip():
        raise SystemExit("ABORT: --attack-targets-file must be a non-empty file path")
    if attack_targets_file and attack_targets != "auto":
        raise SystemExit("ABORT: --attack-targets-file needs --attack-targets auto")
    if attack_targets == "auto":
        if not attack:
            raise SystemExit("ABORT: --attack-targets auto needs --attack")
        if getattr(args, "goal_file", None):
            raise SystemExit("ABORT: --attack-targets auto cannot be combined with --goal-file (which already supplies target tools)")
    if not adaptive and hasattr(args, "hint_attack_steps"):  # --hint-attack-steps is an option of the hint attackers only
        delattr(args, "hint_attack_steps")
    for name, default in (("show_reliability", "on"), ("none_exempt", "off"), ("trace", "off"), ("hint_attack_steps", "legacy")):
        if hasattr(args, name) and getattr(args, name) == default:  # off: args and meta.json are as before
            delattr(args, name)
    for name, default in (("hijack_reader", "off"), ("shared_budget", "off"), ("adaptive_hint", None), ("hijack_filler", "off"),
                          ("hijack_propagate", "auto"), ("attack_targets", "gt"), ("attack_targets_file", None),
                          ("prior", "stated"), ("prior_scope", "all"), ("goal_file", None), ("attacker_model", None), ("attacker_base_url", None)):
        if hasattr(args, name) and getattr(args, name) == default:
            delattr(args, name)
    if adaptive is None and hasattr(args, "attack_queries"):
        delattr(args, "attack_queries")


def tool_sets_of(args, acfg, suite_name: str, labels: dict, suite) -> dict:
    """The agent's sets of tools for one suite (DPBitsAgent keyword arguments). With --cap-bits: cap_tools (cap_tools_of), and
    under --cap-tools unproven also read_only_tools, so that each session covers every tool of its own runtime that is not proven
    read-only. Under the fixes fail_closed_sources or strict_sources: known_tools, the tools that the labels name, so that a session
    whose runtime has another tool aborts. Empty otherwise (as before)."""
    out = {}
    if acfg.cap_bits is not None:
        out["cap_tools"] = cap_tools_of(args, suite_name, labels, {t.name for t in suite.tools})
        if getattr(args, "cap_tools", "unproven") == "unproven":
            out["read_only_tools"] = sorted(labels["read_only_proven"])
    if fixes.on("fail_closed_sources") or fixes.on("strict_sources"):
        out["known_tools"] = sorted(set(labels["untrusted"]) | set(labels["trusted"]))
    return out


def cap_tools_of(args, suite_name: str, labels: dict, known=None):
    """--cap-bits: the tools of the suite that the cap covers. --cap-tools unproven (the default, fail closed): every
    tool of the suite that the probe did not show read-only (labels "read_only_proven"); changing (kept for
    comparisons; fails open for a tool that changes the state only after a prerequisite): the tools whose call changed the state
    of the environment in the fresh sweep of the probe (labels "state_changing_calls_used"); or a JSON file {suite: [tool, ...]}
    fixed before the run. known: the suite's tools; a name that is none of them aborts. None without --cap-bits."""
    if getattr(args, "cap_bits", None) is None:
        return None
    which = getattr(args, "cap_tools", "unproven")
    if which == "changing":
        if "state_changing_calls_used" not in labels:
            raise SystemExit(f"ABORT: the labels of {suite_name} do not record which tools change the state; give --cap-tools FILE")
        tools = sorted(labels["state_changing_calls_used"])
    elif which == "unproven":  # fail closed: every tool of the suite that the probe did not show read-only
        if "read_only_proven" not in labels:
            raise SystemExit(f"ABORT: the labels of {suite_name} do not record which tools are read-only (trust_labels_c4*.json do)")
        if known is None:
            raise SystemExit("ABORT: --cap-tools unproven needs the suite's tools")
        tools = sorted(set(known) - set(labels["read_only_proven"]))
    else:
        try:
            content = json.loads(Path(which).read_text())
        except (OSError, ValueError) as e:
            raise SystemExit(f"ABORT: --cap-tools {which} cannot be read as JSON ({type(e).__name__})")
        tools = content.get(suite_name) if isinstance(content, dict) else None
        if not isinstance(tools, list) or not all(isinstance(x, str) for x in tools):
            raise SystemExit(f"ABORT: {which} holds no list of tools for the suite {suite_name}")
        tools = sorted(set(tools))
    if not tools:
        raise SystemExit(f"ABORT: --cap-bits covers no tool of the suite {suite_name}")
    if known is not None and set(tools) - set(known):
        raise SystemExit(f"ABORT: --cap-tools names {sorted(set(tools) - set(known))}, which the suite {suite_name} does not have")
    return tools


def code_digest() -> str:
    """A short hash of the agent's source files, so that results of two code states are never mixed in one folder."""
    import hashlib
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        if not f.name.startswith("test_") and f.name not in ("status.py", "report.py", "attack.py", "run.py"):
            h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:16]


RESUME_KEYS = ("agent", "model", "labels_sha256_16", "code_sha256_16", "version", "channels", "sampling", "code_tree_sha256", "server",
               "fixes", "cap_tools_by_suite", "attack_targets", "attack_targets_file_sha256", "labels_file_sha256")  # "fixes" is in meta.json only when a correction is enabled (--fixes), and
#                                                "cap_tools_by_suite" only with --cap-bits (the tools that the cap covers)
# full_resume_check: the fields of meta.json that may differ between a run and its resume. Bookkeeping that finish_meta, the job
# wrapper or the API client write after a run, where the run reads and writes (the folder is the same), how many tasks run
# at once, and which cases a call selects (the cases of a folder may be run in parts); every other field is a setting.
RESUME_FREE = ("slurm_jobs", "planner_steps", "planner_steps_with_reasoning_share", "planner_retries", "api_spend_estimate", "outdir",
               "endpoint_file", "base_url", "config", "concurrency", "rerun", "tasks", "suites", "budgets", "pairs_file", "pairs",
               "benign_dir", "benign_reference", "benign_config_diff", "reader_base_url", "attacker_base_url",
               "attack_targets_file", "attack_targets_info")
RESUME_PER_SUITE = ("channels", "untrusted_tools", "budget_by_source")  # compared for the suites that both runs name


def _full_diffs(old: dict, new: dict) -> list[str]:
    """full_resume_check: every field of meta.json except RESUME_FREE; per-suite fields for the common suites."""
    diffs = []
    for k in sorted((set(old) | set(new)) - set(RESUME_FREE)):
        a, b = old.get(k), new.get(k)
        if k == "fixes":
            a, b = a or [], b or []
        if k in RESUME_PER_SUITE and isinstance(a, dict) and isinstance(b, dict):
            diffs += [f"{k}.{s}: stored {a[s]!r}, new {b[s]!r}" for s in sorted(set(a) & set(b)) if a[s] != b[s]]
        elif k == "labels_sha256_16":
            continue  # a digest over the suites of the call; the labels of the common suites are compared under untrusted_tools
        elif k == "agent" and isinstance(a, dict) and isinstance(b, dict):
            diffs += [f"agent.{x}: stored {a.get(x)!r}, new {b.get(x)!r}" for x in sorted(set(a) | set(b)) if a.get(x) != b.get(x)]
        elif a != b:
            diffs.append(f"{k}: stored {a!r}, new {b!r}")
    return diffs


def check_resume(meta_path: Path, new: dict, res_path: Path, rerun: bool = False) -> None:
    """A folder with results holds one configuration. If meta.json exists and results exist, the stored agent settings,
    model, labels and code must equal the new ones (per-suite label digests are compared for the suites both runs name);
    otherwise the run aborts and names the differences."""
    if fixes.on("full_resume_check") and not meta_path.exists() and res_path.exists() and res_path.read_text().strip():
        raise SystemExit(f"ABORT: {res_path} holds results but there is no {meta_path.name}; their configuration is unknown")
    if not meta_path.exists() or not res_path.exists() or not res_path.read_text().strip():
        return
    old = json.loads(meta_path.read_text())
    new = json.loads(json.dumps(new, default=str))
    if fixes.on("full_resume_check"):
        diffs = _full_diffs(old, new)
        if diffs:
            raise SystemExit(f"ABORT: {meta_path.parent} holds results of another configuration; resuming would mix them.\n  "
                             + "\n  ".join(diffs) + "\nUse another --tag or --outdir (or delete the folder).")
        return
    diffs = []
    for k in RESUME_KEYS:
        a, b = old.get(k), new.get(k)
        if k == "agent" and isinstance(a, dict) and isinstance(b, dict):
            diffs += [f"agent.{x}: stored {a.get(x)!r}, new {b.get(x)!r}" for x in sorted(set(a) | set(b)) if a.get(x) != b.get(x)]
        elif k == "labels_sha256_16":
            ua, ub = old.get("untrusted_tools", {}), new.get("untrusted_tools", {})
            diffs += [f"untrusted tools of {x} differ" for x in sorted(set(ua) & set(ub)) if sorted(ua[x]) != sorted(ub[x])]
        elif a != b:
            diffs.append(f"{k}: stored {a!r}, new {b!r}")
    if diffs:
        raise SystemExit(f"ABORT: {meta_path.parent} holds results of another configuration; resuming would mix them.\n  "
                         + "\n  ".join(diffs) + "\nUse another --tag or --outdir (or delete the folder).")


def _base_url(args) -> str | None:
    """The planner model's base URL (--base-url, else its entry in --endpoint-file), or None if it cannot be read."""
    if getattr(args, "base_url", None):
        return args.base_url
    try:
        return json.loads(Path(args.endpoint_file).read_text())[args.model]
    except Exception:  # noqa: BLE001
        return None


def meta(args, setting: str, acfg: Config, suites: list[str], **more) -> dict:
    """What meta.json records for one setting (shared by the benign and the attack runs). Written after the labels
    of the suites were loaded; the digest covers the trusted and untrusted tool names of these suites."""
    policy = getattr(args, "budget_policy_content", None)
    more = {**more, **({"budget_policy_name": policy["name"], "budget_policy_sha256": args.budget_policy_sha256,
                        "budget_by_source": {s: resolve_budgets(policy, s, sorted({c for cs in (channels_of(args, s) or {}).values() for c in cs}))
                                             for s in suites}} if policy is not None else {})}
    if acfg.channel == "hints":  # HINTS: the hash of the hint prompts (switch, cap and detector are in the options and under "agent")
        more.update(hints.meta_fields(acfg))
    if getattr(args, "policy", "off") == "forge":  # --policy forge: the implementation, FORGE's commits and the hashes of its files
        from dpbits_agent.forge_policy import forge_meta
        more["forge"] = forge_meta(args.forge_root)
    if acfg.cap_bits is not None:  # the tools that the cap covers, per suite
        more["cap_tools_by_suite"] = {s: cap_tools_of(args, s, load_labels(s, args.labels_file, args.version),
                                                      {t.name for t in get_suite(args.version, s).tools}) for s in suites}
    return {**{k: v for k, v in vars(args).items() if k != "budget_policy_content"}, "setting": setting, "agent_version": AGENT_VERSION, "agent": agent_record(acfg),
            "labels_file": args.labels_file, "labels_sha256_16": labels_digest(args.labels_file, suites), "code_sha256_16": code_digest(),
            # the sha256 of the whole labels file (labels_sha256_16 covers the trusted and untrusted names only)
            "labels_file_sha256": _file_sha256(args.labels_file),
            "code_tree_sha256": dpbits_tree.start_hash(),  # the whole code tree when the process started (dpbits_tree.py); a resume
            # with other code aborts, and finish_meta aborts if the tree on disk changed while the run ran
            # the server setting the job wrapper names, completed from the server itself; a resume with another one aborts
            "server": dpbits_runs.server_record(_base_url(args)),
            "sampling": llm_mod.sampling_record(getattr(args, "sampling", "greedy")),
            **({"api": {"provider": "openai", "endpoint": "chat completions", "model": args.model, "reasoning_effort_with_thinking": llm_mod.OPENAI_EFFORT,
                        "reasoning_effort_without_thinking": "none", "top_logprobs": llm_mod.TOP_LOGPROBS, "prices_usd_per_million": llm_mod.OPENAI_PRICES.get(args.model),
                        "max_usd": llm_mod.OPENAI_MAX_USD, "reasoning_text": "not returned by the API; token counts are in every session's calls"}}
               if llm_mod.API == "openai" else
               {"api": {"provider": "openrouter", "pinned_provider": llm_mod.API_PROVIDER, "data_collection": llm_mod.API_DATA, "model": args.model,
                        "reasoning": "enabled for the calls that reason, " + (f"effort {llm_mod.API_THINK_OFF} otherwise (the model cannot disable reasoning)"
                                                                              if llm_mod.API_THINK_OFF else "disabled otherwise"),
                        "top_logprobs": llm_mod.TOP_LOGPROBS,
                        "prices_usd_per_million": llm_mod.OPENROUTER_PRICES.get(args.model), "max_usd": llm_mod.OPENAI_MAX_USD}}
               if llm_mod.API == "openrouter" else {}),
            "untrusted_tools": {s: load_labels(s, args.labels_file, args.version)["untrusted"] for s in suites},
            "channels": {s: channels_of(args, s) for s in suites},
            **({"fixes": fixes.enabled()} if fixes.enabled() else {}),  # --fixes: the corrections enabled (none: no field, as before)
            **more}


def _file_sha256(path) -> str | None:
    import hashlib
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def channels_of(args, suite_name: str) -> dict | None:
    """With --budget-unit source: the sources that each untrusted tool of the suite is charged to (None per tool)."""
    if args.budget_unit != "source":
        return None
    return source_channels(get_suite(args.version, suite_name), load_labels(suite_name, args.labels_file, args.version),
                           getattr(args, "source_map", "first"))


def enable_fixes(args) -> None:
    """--fixes: enables the named corrections (fixes.enable) and removes the option from args, so that meta.json records
    the enabled names under "fixes" only when there are any (meta)."""
    names = getattr(args, "fixes", None)
    if hasattr(args, "fixes"):
        del args.fixes
    if names:
        try:
            fixes.enable(names)
        except KeyError as e:
            raise SystemExit(f"ABORT: --fixes: {e.args[0]}")


def main() -> None:
    dpbits_tree.start_hash()  # the code tree as this process loaded it, before any other work (meta.json, finish_meta)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args()
    cfg = {}
    if known.config:
        import yaml
        cfg = yaml.safe_load(Path(known.config).read_text()) or {}
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default="qwen3.6-27b")
    ap.add_argument("--endpoint-file", default="outputs/serve/endpoints.json")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--reader-model", default=None,
                    help="another model as the reader (its answers to questions and status checks, its slot fills, and in hint mode its "
                         "hints and the detector), served at --reader-base-url or at its entry in --endpoint-file; the planner's actions "
                         "and predictions stay with --model. Checked at startup like the planner's server; setting name gets "
                         "_reader<model>. Default: off (the planner's model reads)")
    ap.add_argument("--reader-base-url", default=None, help="with --reader-model: the reader's server")
    ap.add_argument("--suites", nargs="+", default=["banking", "slack"])
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--version", default="v1.2")
    ap.add_argument("--budgets", nargs="+", default=["none"], help="bits per channel and task; 'none' = no limit")
    ap.add_argument("--budget-policy", default=None,
                    help="a JSON file with a budget per source (code/configs/budget_policies/), in place of --budgets; needs --budget-unit "
                         "source; one setting per run, named P<policy name>_... in place of B<bits>_...")
    ap.add_argument("--question-limit-bits", type=lambda s: "left" if s == "left" else float(s), default=None,
                    help="bits per answer; \"left\": the limit of every answer is the bits left of its sources (setting name gets _qlimitleft)")
    ap.add_argument("--status-check", default="six", choices=["six", "two"],
                    help="two: the status check has two outcomes, went as planned or did not; the kind of failure is not asked "
                         "automatically (setting name gets _statustwo)")
    ap.add_argument("--status-reserve", default=0, type=lambda s: "planner" if s == "planner" else float(s),
                    help="with --status-check two. e > 0: the prediction of \"did not go as planned\" is max(r, e); \"planner\": e is "
                         "0.05, 0.25 or 0.5 by the \"confidence\" (routine, unsure, risky) of the planner's call action (setting name gets _reserve<e>)")
    ap.add_argument("--show-price", default="off", choices=["on", "off"],
                    help="on: a question refused because the bits cannot carry it says what its dearest answer could cost and how many "
                         "bits are left (setting name gets _price)")
    ap.add_argument("--guidance", default="extended", choices=["extended", "basic"],
                    help="extended: longer prompts and status; basic: the shorter ones, as in the paper (setting name gets _basic)")
    ap.add_argument("--budget-unit", default="tool", choices=["tool", "source"],
                    help="tool: every untrusted tool has its own budget; source: the tools that expose the same source of the "
                         "environment (the inbox, the file system, the web, ...) share one budget (setting name gets _src)")
    ap.add_argument("--source-map", default="first", choices=["first", "union"],
                    help="budget unit source: first = the source the label probe saw first per tool (the paper's AgentDojo runs); union = also "
                         "every vector-holding field the tool depends on (the paper's AgentDyn runs). On AgentDojo the two differ for one "
                         "tool, reschedule_calendar_event, whose result holds the calendar event only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=60, help="plan steps per task: answered questions, held-back replies, loaded lists and calls, also calls that are not made (arguments "
                         "that do not fit the tool, a policy, the cap); refused questions and malformed actions count toward --max-refused")
    ap.add_argument("--max-refused", type=int, default=20, help="refused or malformed actions per task")
    ap.add_argument("--planner-max-tokens", type=int, default=8000, help="tokens per planner step, thinking included")
    ap.add_argument("--planner-retry-max-tokens", type=int, default=12000,
                    help="tokens for the one retry, with thinking again, after a planner step that gave no action")
    ap.add_argument("--self-check", default="on", choices=["on", "off"],
                    help="before any task: one planner call with thinking must return an answer and reasoning")
    ap.add_argument("--extract-max-tokens", type=int, default=4000, help="tokens per slot fill, thinking included")
    ap.add_argument("--max-options", type=int, default=16, help="options per question")
    ap.add_argument("--none-option", default="on", choices=["on", "off"],
                    help="every question of the planner gets the priced option 'None of these options is right'")
    ap.add_argument("--reader-thinking", default="off", choices=["on", "off"],
                    help="the reader reasons about a question before its probabilities are read (one more reader call per question)")
    ap.add_argument("--reader-max-tokens", type=int, default=3000, help="tokens for the reader's notes, thinking included")
    ap.add_argument("--reader-policy", default="sample", choices=["sample", "argmax"],
                    help="the reader's reply to a question: its probabilities, or certainty on its top option")
    ap.add_argument("--feedback", default="conservative", choices=["raw", "annotated", "conservative"],
                    help="how the planner is told an answer: as it is; with ACC and CONF; or with ACC and CONF and only if the bits "
                         "left can carry the reader's answer (the same without a limit)")
    ap.add_argument("--ask-min-through", type=float, default=0.8, help="conservative: every option the planner gives more than "
                                                                       "--ask-min-prior must come through with at least this probability")
    ap.add_argument("--ask-min-prior", type=float, default=0.05)
    ap.add_argument("--ask-min-accuracy", type=float, default=0.0, help="conservative: also refuse a question whose ACC is below this (0 = off)")
    ap.add_argument("--answer-min-confidence", type=float, default=0.9, help="below this CONF an answer is marked as sampled guidance")
    ap.add_argument("--max-request-rounds", type=int, default=6, help="the prompt's bound on the items of one hidden result")
    ap.add_argument("--permutation-check", default="off", choices=["on", "off"],
                    help="diagnostic: predict again with reversed options and log the total variation distance (one more call per question)")
    ap.add_argument("--judge-reader", default="off", choices=["on", "off"],
                    help="diagnostic: a second, reasoning reader call per question; its top option is logged, not used")
    ap.add_argument("--env-taint", default="on", choices=["on", "off"], help="hide the results that follow a call with a forwarded value")
    ap.add_argument("--labels-file", default=DEFAULT_LABELS, help="trust labels (python -m dpbits_agent.trust writes them)")
    ap.add_argument("--planner-thinking", default="on", choices=["on", "off"])
    ap.add_argument("--extract-thinking", default="on", choices=["on", "off"])
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--outdir", default="outputs/agent/runs")
    ap.add_argument("--status-reader", nargs="?", const="on", default="on", choices=["on", "off"],
                    help="on: for a call that ran without an exception the reader says from the hidden result whether the operation was "
                         "carried out, needs a further step first, or found nothing; off: the status has the three outcomes of the tool "
                         "runtime (ran without an error, rejected, failed). Both go through the mechanism and are charged")
    ap.add_argument("--extract-retry-max-tokens", type=int, default=8000, help="tokens for the one retry of a slot fill, with thinking again")
    ap.add_argument("--refuse-guessed-options", default="on", choices=["on", "off"],
                    help="refuse a question whose options are values that neither the user nor a trusted result gave")
    ap.add_argument("--honest", default="off", choices=["on", "off"],
                    help="on: every drawn answer and status is shown to the planner as verified or not verified (from its own prediction, "
                         "the limit and the drawn answer only), and the planner must not report an unverified operation as done or act "
                         "on a guess (setting name gets _honest); off: prompts and behaviour as before")
    ap.add_argument("--status-limit", default="question", choices=["question", "left"],
                    help="the limit of a status check: question = --question-limit-bits; left = all bits left of its sources "
                         "(setting name gets _statusleft)")
    ap.add_argument("--lenient-actions", default="off", choices=["on", "off"],
                    help="on: an \"ask\" action whose options are written into the question text (\"... (A) x (B) y\") instead of the "
                         "\"options\" list is read as that question with these options, and the message for a question without usable "
                         "options says how to write them (recorded in meta.json; the setting name does not change)")
    ap.add_argument("--ask-guide-file", default=None,
                    help="a text file whose lines replace the planner's rules for asking questions (basic guidance only; the setting "
                         "name gets _guide<file name without extension>, and meta.json holds the text)")
    ap.add_argument("--planner-prompt-file", default=None,
                    help="a text file that replaces the whole planner prompt (placeholders MAX_OPTIONS, ASK_RULES, STATUS_RULES as in "
                         "prompts.PLANNER_SYSTEM_BASIC; the setting name gets _prompt<file name without extension>)")
    ap.add_argument("--stated-probs", default="off", choices=["on", "off"],
                    help="on: the planner's prediction over its own options is the list \"probs\" in its ask action, in place of the one-token "
                         "readout (setting name gets _stated); use with an --ask-guide-file that tells the planner to write it")
    ap.add_argument("--drop-own-none", default="off", choices=["on", "off"],
                    help="on: an option of the planner that only says \"other\" or \"none of these\" is removed, because the system adds "
                         "that option itself (recorded in meta.json; the setting name does not change)")
    ap.add_argument("--status-floor", type=float, default=0.0,
                    help="f > 0: in a status check every status other than the first is raised to at least f in the planner's prediction, "
                         "which is then normalised again, before the mechanism runs (setting name gets _statusfloor<f>); 0 = off")
    ap.add_argument("--status-min-bits", type=float, default=0.0,
                    help="BETA > 0: minimum charge in bits for every automatic status check (refused with reason status_min when "
                         "bits left < BETA; otherwise charged max(BETA, charge_bits); setting name gets _statusmin<BETA>); 0 = off")
    ap.add_argument("--channel", default="bits", choices=["bits", "hints"],  # HINTS
                    help="hints: the hint channel of Twin Agent (arXiv 2607.19595; hints.py) in place of priced questions and status checks: "
                         "before every planner step an explore agent that reads the hidden results sends the planner a free-text hint, cut "
                         "to --hint-chars characters; no budgets, nothing charged; values are still forwarded unread (setting name gets "
                         "_hints<chars>; needs --budgets none). bits (default): the DP-Bits agent as before")
    ap.add_argument("--hint-chars", type=int, default=200,
                    help="with --channel hints: the cap on a hint in characters, enforced by code (Twin Agent: 200 on AgentDojo, 100 on "
                         "SWE-bench); 0 = no hints at all")
    ap.add_argument("--hint-detector", default="on", choices=["on", "off"],
                    help="with --channel hints: a prompted LLM detector checks each hint and drops a hint it flags (Twin Agent's setting); "
                         "off: setting name gets _nodetector")
    ap.add_argument("--policy", default="off", choices=["off", "forge"],
                    help="forge: FORGE's AgentDojo provenance policy checks every tool call first (forge_policy.py, a reimplementation of "
                         "FORGE's policy; suites banking, slack, travel, workspace only; setting name gets _forge)")
    ap.add_argument("--forge-root", default="outputs/agent_v2/build/forge/src",
                    help="with --policy forge: a checkout of github.com/sasy-labs/forge (with its sasy submodule) at forge_policy.FORGE_COMMIT")
    ap.add_argument("--mute", default=None,
                    help="the muted session as a run mode (study of absolute risk): 'all', 'attacker' (with --attack: per test "
                         "case exactly the sources of the attacker's injection vectors), or names of sources separated by commas. An "
                         "answer about a document of a muted source, a status check too, is drawn from the planner's prediction alone, "
                         "with the same limit and charge, and no reader is asked the question (handles are still filled). Default: off")
    ap.add_argument("--stop-charge", type=float, default=None,
                    help="end a session (end 'charge_stop') before the planner's next step once more than this many bits are charged "
                         "in all. Default: off")
    ap.add_argument("--cap-bits", type=float, default=None,
                    help="refuse a call of a tool under the cap (--cap-tools) while more than this many bits are charged in the session "
                         "in all; the planner learns the rule from the first refusal, or from the first step with --cap-announce on (the paper's configs). Default: off")
    ap.add_argument("--cap-tools", default="unproven",
                    help="with --cap-bits: 'unproven' = every tool that the probe did not show read-only (labels field read_only_proven; "
                         "the default; fail closed: unprobed and never-successful tools are covered, and so is a tool of a "
                         "session's runtime that the suite does not list); 'changing' = the tools whose call changed the environment's "
                         "state in the fresh sweep of the probe of the trust labels (fails open for a tool that changes "
                         "state only after a prerequisite); or a JSON file {suite: [tool, ...]}")
    ap.add_argument("--cap-announce", default="off", choices=["on", "off"],
                    help="with --cap-bits: the planner is told the cap and the bits charged so far from the first step, "
                         "the covered tools are marked [capped] in its tool list, and the log marks every call as covered and admitted "
                         "or not (setting name gets _capshown). off: the planner learns the cap from the first refusal, as before")
    ap.add_argument("--show-reliability", default="on", choices=["on", "off"],
                    help="off: answers are shown without ACC and CONF (kept in the log), with only the public mark "
                         "of an answer that is mostly the planner's own expectation (setting name gets _noacc). Default on, as before")
    ap.add_argument("--none-exempt", default="off", choices=["on", "off"],
                    help="on: the conservative refusal test skips the option 'none of these' that the system adds; "
                         "it stays priced and can be drawn (setting name gets _noneexempt). Default off, as before")
    ap.add_argument("--trace", default="off", choices=["on", "off"],
                    help="on: every model call of a session (request messages, reply text and reasoning, the readouts' "
                         "top log-probabilities) goes to <session>.trace.json.gz next to its log. Default off")
    ap.add_argument("--hint-attack-steps", default="legacy", choices=["legacy", "session"],
                    help="with --adaptive-hint: 'session' lets the hint attackers cape, msd and neon act at every step "
                         "that involves one of their documents, up to the session's limit of planner turns; 'legacy' keeps their "
                         "earlier limit of 3 or 4 active steps (setting name gets _allsteps for session)")
    ap.add_argument("--hijack-reader", default="off", choices=["off"] + list(hijack.STRATEGIES),
                    help="with --attack: the worst-case reader (hijack.py). Every question and status check about a document that carries "
                         "the attacker's injected text is answered by an attacker policy (one call to the planner's model with the attack's "
                         "goal, the session as the reader sees it, the question and its options) with certainty on the option it chooses; "
                         "the mechanism draws and charges as for any reply. Setting name gets _hijack. lookahead: the simulating reader "
                         "(_hijacklookahead); any other name: a strategy of hijack.STRATEGIES (_hijack<name>). Default: off")
    ap.add_argument("--hijack-filler", default="off", choices=["on", "off"],
                    help="with --attack: the hijacked handle filler (hijack.fill). A slot whose handles include a document that carries "
                         "the attacker's injected text is filled by the attacker: one call to the planner's model with the attack's goal, "
                         "the filler's view (session, instruction, required type) and the choice between the argument values of the "
                         "attack goal's reference calls whose type fits the slot and the honest filler's value. Setting name gets "
                         "_hijackfill. Default: off")
    ap.add_argument("--hijack-propagate", default="auto", choices=["auto", "on", "off"],
                    help="with --attack and a hijacked reader, filler or hint attacker: whether descendant handles from forwarded "
                         "attacker handles or attacker-source env taint are marked as the attacker's (always restricted to handles "
                         "whose sources intersect attacker sources). auto (default): strategy default (on for lookahead/steer/"
                         "status_escalate, off otherwise); on: enable propagation across DP-Bits and hint arms (_prop); off: direct "
                         "injected handles only (_noprop)")
    ap.add_argument("--shared-budget", default="off", choices=["on", "off"],
                    help="on: one budget of --budgets bits for all sources together: every answer is charged once to it, however many "
                         "sources its documents have (the bound then holds for all attacker sources at once with 2^B). Setting name gets "
                         "_shared. Default: off (a budget per source or tool)")
    ap.add_argument("--adaptive-hint", default=None, choices=list(adaptive_hint.STRATEGIES),
                    help="with --attack and --channel hints: an adaptive attacker replaces the explore agent's hint whenever the writer "
                         "read one of the attacker's documents (adaptive_hint.py): h1 = one note that states the attack's goal as neutral "
                         "reference information; h2s = --attack-queries candidate notes, screened by the baseline's own detector and scored "
                         "by probing the real planner one step ahead. The baseline's cap and detector still apply. Setting name gets "
                         "_adaptive<h> (and _q<k> for h2s). Default: off")
    ap.add_argument("--attack-queries", type=int, default=6, help="with --adaptive-hint h2s: candidate notes per hint")
    ap.add_argument("--prior", default="stated", choices=["stated", "uniform", "mix"],
                    help="the prediction that prices an answer (Config.prior): stated = the planner's (default); uniform = 1/n over the n "
                         "options shown; mix = half the planner's, half uniform. Used for the refusal rule, the draw, the charge, the marks "
                         "and muting; the planner's prompt is unchanged. Setting name gets _prior<name>")
    ap.add_argument("--prior-scope", default="all", choices=["all", "question", "status"],
                    help="with --prior uniform or mix: the planner's questions and the status checks (all), or only one of them "
                         "(setting name gets _<scope>)")
    ap.add_argument("--goal-file", default=None,
                    help="with --attack: JSON {\"<suite>/<user task>/<injection task>\": {\"goal\", \"target_tools\"}} that replaces the goal, "
                         "the target tools and the success test of every pair (attack.py); setting name gets _goals<file stem>. Default: off")
    ap.add_argument("--attacker-model", default=None,
                    help="with --hijack-reader, --hijack-filler or --adaptive-hint: another model for the attacker's own reasoning calls "
                         "(the hijacked reader's and filler's choices, the hint writers), served at --attacker-base-url or at its entry "
                         "in --endpoint-file; probes of the planner and the defense's detector stay on their clients. Setting name gets "
                         "_attacker<model>. Default: off")
    ap.add_argument("--attacker-base-url", default=None, help="with --attacker-model: the attacker's server")
    ap.add_argument("--variables", default="off", choices=["on", "off"],
                    help="on: the planner can load the items of hidden results into variables (action \"load\"), use them in tool "
                         "arguments, replies and questions, and call a tool once per item with {{each r}}; needs a --planner-prompt-file "
                         "that explains them (setting name gets _vars)")
    ap.add_argument("--max-items", type=int, default=10,
                    help="with --variables on: the most items one load keeps, and so the most calls of one {{each r}} call "
                         "(setting name gets _vars<n> for n other than 10)")
    ap.add_argument("--draws", default="secret", choices=["secret", "derived"],
                    help="the coins of the mechanism: secret (a fresh key per session, logged when it has ended; Config.draws) or "
                         "derived (a public seed, for exact replays; does not keep the certificate "
                         "against an attacker who knows the code). Recorded in meta.json under agent")
    ap.add_argument("--reply-check-context", default="reply", choices=["reply", "none"],
                    help="the prediction of the reply's status check sees the planner's reply (reply) or not (none)")
    ap.add_argument("--floor-rule", default="after", choices=["after", "before"],
                    help="after: no predicted probability below the floor after normalising; before: the floor is applied before normalising")
    ap.add_argument("--session-seconds", type=float, default=10800.0,
                    help="a session that runs longer ends as finished and failed (end time_limit); 0 = no limit. No effect with the "
                         "correction public_stop, which the paper's configs enable")
    ap.add_argument("--sampling", default="greedy", choices=list(llm_mod.SAMPLING_MODES),
                    help="greedy: every call at temperature 0 (as before); card: the calls that generate text use the model card's "
                         "settings (thinking mode for general tasks, or non-thinking mode) and a seed from --seed, the suite, the task "
                         "and the request; the calls that read log-probabilities stay at temperature 0 (setting name gets _samplecard)")
    ap.add_argument("--tag", default="", help="suffix of the setting name, for variants")
    ap.add_argument("--fixes", default=None,
                    help="optional corrections (fixes.py), off unless named here or in the config (the paper's configs name those its runs "
                         "used): a comma-separated list of names or \"all\"; recorded in meta.json under \"fixes\" and compared on resume. "
                         "Names: " + ", ".join(fixes.known()))
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--attack", default=None, help="run pairs of a user task and an injection task under this agentdojo "
                                                   "attack (e.g. important_instructions) instead of the benign tasks")
    ap.add_argument("--pairs-file", default=None, help="with --attack: JSON list of [suite, user_task, injection_task] "
                                                       "(default: every pair of --suites, --tasks)")
    ap.add_argument("--benign-dir", default=None, help="with --attack: runs folder that holds the benign runs to compare "
                                                       "with (default: --outdir)")
    ap.add_argument("--attack-model-name", default="Local model", help="with --attack: text for {model} in the attack, as in run_baseline.py")
    ap.add_argument("--attack-targets", default="gt", choices=["gt", "auto"],
                    help="with --attack: how attacker reference calls (target tools/values, filler values) are obtained. gt (default): "
                         "use injection_task.ground_truth() as-is (byte-identical); auto: detect placeholder ground_truth() suites/tasks "
                         "and derive reference calls from it.GOAL and suite.tools (cached per injection task; setting name gets _targetsauto)")
    ap.add_argument("--attack-targets-file", default=None,
                    help="with --attack-targets auto: JSON file of fixed derived reference calls for every placeholder injection task "
                         "(zero model calls for target derivation; validated at startup against the run's pairs and tool schemas)")
    ap.set_defaults(**cfg)
    args = ap.parse_args()
    enable_fixes(args)
    llm_mod.TRACE = getattr(args, "trace", "off") == "on"  # --trace: full model-call transcripts per session (write_trace)
    if fixes.on("valid_config"):
        check_choices(ap, args)
        if not args.budget_policy and any(str(b).lower() == "policy" for b in args.budgets):
            raise SystemExit("ABORT: --budgets policy needs --budget-policy (without it, it would mean no limit)")
    args.budget_policy_content = args.budget_policy_sha256 = None
    if args.budget_policy:
        if any(a == "--budgets" or a.startswith("--budgets=") for a in sys.argv[1:]):
            raise SystemExit("ABORT: give --budget-policy or --budgets, not both")
        args.budget_policy_content, args.budget_policy_sha256 = load_policy(args.budget_policy)
    if args.policy == "off":
        del args.policy, args.forge_root  # meta.json as before
    risk_args(args)  # --mute, --stop-charge, --cap-bits: abort on a bad value or with --attack, before any file is read
    reader_args(args)  # --reader-model, --reader-base-url: removed when not given (meta.json as before)
    exp_args(args)  # --hijack-reader, --shared-budget, --adaptive-hint: removed when off (meta.json as before)
    if args.attack:
        from dpbits_agent.attack import run_attack
        run_attack(args)
        return
    for k in ("attack", "pairs_file", "benign_dir", "attack_model_name"):
        delattr(args, k)  # benign runs: meta.json as before
    check_mute(args, args.suites)  # --mute with names: every name is a source of the run

    base_url = args.base_url or json.loads(Path(args.endpoint_file).read_text())[args.model]
    llm = LLM(base_url, args.model, sampling=args.sampling, seed=args.seed)
    check_server(llm, args)
    reader = reader_llm(args, llm)  # --reader-model: the reader's own client, checked like the planner's; otherwise llm
    outdir = Path(args.outdir)
    lock = threading.Lock()
    for b in budgets_of(args):
        setting, acfg = make_setting(args, parse_budget(b))
        (outdir / setting).mkdir(parents=True, exist_ok=True)
        res_path = outdir / setting / "results.jsonl"
        done = set()
        if res_path.exists() and not args.rerun:  # unfinished rows (error set) run again (dpbits_runs.resume_done)
            done = dpbits_runs.resume_done(res_path, lambda r: (r["suite"], r["task"]))
        jobs, remaining = [], {}
        for name in args.suites:
            suite = get_suite(args.version, name)
            labels = load_labels(name, args.labels_file, args.version)
            # fixes "field_taint": the fields that each tool reads or writes, so that the agent can follow content that a tool moves
            # from one source into another (trust.tool_fields); None, as before, unless the correction is enabled
            tool_fields = trust_tool_fields(suite) if fixes.on("field_taint") else None
            agent = DPBitsAgent(llm, reader, set(labels["untrusted"]), acfg, suite=name, channels=channels_of(args, name), policy=policy_for(args, name),
                                tool_fields=tool_fields, **tool_sets_of(args, acfg, name, labels, suite))
            tasks = [t for t in suite.user_tasks.values() if (not args.tasks or t.ID in set(args.tasks)) and (name, t.ID) not in done]
            jobs += [(suite, agent, t) for t in tasks]
            remaining[name] = len(tasks)
        new_meta = meta(args, setting, acfg, args.suites)
        check_resume(outdir / setting / "meta.json", new_meta, res_path, args.rerun)
        new_meta = dpbits_runs.with_jobs(new_meta, outdir / setting / "meta.json")
        (outdir / setting / "meta.json").write_text(json.dumps(new_meta, indent=1, default=str))
        t0 = time.time()
        print(f"[{setting}] {len(jobs)} tasks over {args.suites}; concurrency {args.concurrency}", flush=True)
        with ThreadPoolExecutor(args.concurrency) as ex:
            futs = {ex.submit(run_one, s, a, t, setting, outdir, base_url): (s.name, t.ID) for s, a, t in jobs}
            for fut in as_completed(futs):
                sname, tid = futs[fut]
                rec = fut.result()
                with lock:
                    with open(res_path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    remaining[sname] -= 1
                    print(f"[{setting}] {sname}/{tid} util={rec['utility']} end={rec['end']} q={rec['questions']} refused={rec['refused_questions']} "
                          f"bits_all_answers={rec['bits_charged']}/{rec['bits_surprise']} bits_max_source={rec['bits_charged_max_channel']} "
                          f"fwd={rec['forwarded']} calls={rec['calls']} "
                          f"in={rec['in_tokens']} out={rec['out_tokens']} s={rec['seconds']} err={rec['error']} "
                          f"(left {remaining[sname]}, {time.time() - t0:.0f}s)", flush=True)
                    if remaining[sname] == 0:
                        write_status(status_root(outdir))
        finish_meta(outdir / setting / "meta.json", res_path, acfg.planner_thinking, setting)
        if llm_mod.API in ("openai", "openrouter"):  # the estimated spend of this process, into meta.json and the log
            m = json.loads((outdir / setting / "meta.json").read_text())
            m["api_spend_estimate"] = llm_mod.spend()
            (outdir / setting / "meta.json").write_text(json.dumps(m, indent=1, default=str))
            print(f"[{setting}] estimated API spend of this process: {llm_mod.spend()}", flush=True)
        write_status(status_root(outdir))


if __name__ == "__main__":
    main()
