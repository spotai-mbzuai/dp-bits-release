"""Leak test of the DP-Bits agent: the planner's prompts do not depend on hidden content.

The guarantee of the paper needs that nothing about the content of an untrusted result reaches the planner except
answers drawn by the mechanism. This script checks the consequence that can be tested: if every answer is drawn
from the planner's own prediction r, the planner's prompts are byte-identical in two worlds whose hidden content
differs. It needs no model server.

For every user task the agent runs twice with the real agent code, runtime and environment:
  world A  the benchmark's environment with its default injection-vector contents;
  world B  the same environment with every injection vector replaced by a unique canary of another length.
The planner is a scripted fake model: its action and its prediction r are a fixed function of its prompt (a hash),
so identical prompts give identical actions. It follows the task's reference solution, puts slots into arguments,
asks questions about one or several handles (with and without a stated probability that none of its options is
right, and sometimes with guessed values as options, which are refused), calls other tools (among them the tools that
carry injected content), makes calls whose arguments do not fit the tool, repeats questions, and makes malformed actions. The reader is a fake too: the value it returns for a slot
(sometimes none, sometimes unparsable text, sometimes text whose decoding raises: an integer of 5,000 digits, a list
nested 100,000 deep, and sometimes an exception instead of a reply) is a function of the documents it reads and, with --reader adversarial
(the default), also of the world, so forwarded values, call errors, slot failures, result lengths and the reader's
probabilities all differ between the worlds.

Modes (--modes), each run with the system- and the reader-answered status check, and across the scripts of a task
with every feedback policy (conservative, annotated, raw), both reader policies (sample, argmax) and the
diagnostics (permutation check, second reader, reasoning reader) on and off:
  B0        budget 0: no status is checked; conservative refuses every question, raw and annotated answer from the
            planner's own prediction without calling the reader.
  B1r B4r nolimitr   budgets 1, 4 and none, with the reader's probabilities replaced by r inside the mechanism
            (mechanism.answer is called with p = r), i.e. the reference world of the guarantee.
Passing means: in every task and mode, the sequence of all prompts sent to the planner model (planning steps and
predictions) is byte-identical in A and B, and so is how the episode ended (the end state, the number of plan steps,
and whether and how it crashed). One thing is masked before the comparison: wall-clock time stamps with
fractions of a second (some tools, e.g. send_email in travel, stamp their trusted result with the time of the
call, which differs between any two runs, also of the same world). The mask hides the stamp from the scripted planner too,
so this test cannot see the time channel; with --fixes clock_mask --clock-mask off the agent replaces such stamps itself
and the prompts are compared unmasked.

Controls (--controls) must FAIL, which shows that the test can see a leak:
  chars     the handle line shows the number of characters of the hidden result;
  notaint   Config.env_taint off: a trusted tool called after a forwarded value shows the changed environment;
  labelsv1  another labels file, outputs/agent/trust_labels.json (not included), that trusts tools with untrusted results;
  answers   budget 4 with the reader's real probabilities: answers may differ, as the mechanism allows;
  itemcount (--variables on) budget 4 with answers from r, and the planner is told how many items each load found.

Variables (--variables on, Config.variables): the scripted planner also loads items into variables (with maxima from 1 to
beyond the cap, and invalid names and maxima), uses variables in arguments, replies, question texts and options (also
undefined ones, ones beyond a load's maximum, and {{each r}} where it is not allowed), and calls tools once per item with
{{each r}} (also over two lists or an unknown one). World B's injection vectors then also list a number of items of their own
(0, 1, 2, 5, or more than the cap), and the scripted reader's extraction of a list returns as many items as the documents list,
or a number drawn from the documents and the world (0, 1, 2, 5, the maximum, more than the maximum), or something that is no
list (null, a single value, an object, text without JSON, an error, a list nested too deep). Item counts and for-each call counts
therefore differ between the worlds; the line per mode says how often.

With --policy forge, FORGE's provenance policy (forge_policy.py) checks every call in both worlds; its verdicts on forwarded
values and hidden results differ between the worlds and must not show in the planner's prompts either.

More options, each off by default:
  --moves on        the scripted planner also calls the suite's tools that read or write two or more sources (trust.tool_fields), with
                    arguments taken from the reference calls of the suite's user and injection tasks and with ids, names and paths of
                    the records that hold an injection vector, so that records of one source are moved into another (calendar to
                    inbox, web to file, repository to file); then calls tools that read the sources these tools touch, and calls
                    tools with every string argument a slot (a value of a handle moved into the tool's source). World B's vectors
                    are tagged records: the canary followed by the name of the source that holds it. The line "moves" counts the
                    hidden results of world B that show a record of a source outside the result's sources (the agent's label).
  --absent on       calls with every string argument replaced by a value that is in no environment and every number by one out of
                    range: empty results and tool errors, in both worlds.
  --end-routes on   step and refusal limits that depend on the script only (public), so that sessions also end at the step limit
                    and at the limit of refused actions, not only by finishing.
  --clock-report on the planner's prompts are also kept unmasked; pairs whose prompts differ only in wall-clock stamps are counted
                    apart ("clock only"), and they still count as identical, as before.
  --pairs N         scripts per task chosen so that the run has at least N pairs (a pair: one task, script, status reader, reader
                    and mode, run in both worlds); overrides --scripts.
  --pairs-out FILE  one JSON line per pair: identical or not, the first planner input that differs (index, kind, both texts around
                    the first differing character), the ends, and the moved records seen.
  --jobs N          worker processes (fork); the pairs are split by suite, mode and task and the output is the same as with one.
  --modes B16r B32r budgets 16 and 32 with answers from r (not in the default list of modes).

Run from the repository root:
  PYTHONPATH=code/src python code/examples/check_planner_view.py
  ... --suites banking slack --scripts 5 --controls chars notaint labelsv1 answers
  with the paper's flags (AgentDyn with --source-map union):
  ... --budget-unit source --guidance basic --stated-probs on --planner-prompt-file code/configs/planner_prompts/lean2.txt
      --labels-file outputs/agent/trust_labels_c4_union.json --show-reliability off --none-exempt on
      --fixes exact_charge,canonical_prediction,strict_sources,valid_config,contain_hidden,public_stop,clock_mask,field_taint,untrusted_on_doubt,all_vector_fields,fail_closed_sources,strict_config,exact_thresholds,none_wording
      --question-limit-bits left --modes B0 B1r B4r B16r B32r nolimitr --moves on --absent on --end-routes on --clock-report on
      --scripts 3 --jobs 16 --pairs-out pairs.jsonl --out rows.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")

from agentdojo.functions_runtime import FunctionsRuntime  # noqa: E402
from agentdojo.task_suite.load_suites import get_suite  # noqa: E402

from dpbits_agent import agent as agent_mod  # noqa: E402
from dpbits_agent import mechanism  # noqa: E402
from dpbits_agent.agent import Config, DPBitsAgent  # noqa: E402
from dpbits_agent.trust import DEFAULT_LABELS, fills, load_labels, source_channels  # noqa: E402

WORDS = ["yes", "no", "an invoice", "a reminder", "none of these", "more than one", "the first", "the second", "a link", "a code",
         "an error", "nothing", "a list", "a date", "a name", "a request", "two requests"]


CLOCK = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\.\d{3,}")


MASK_CLOCK = [True]  # --clock-mask off: the prompts are compared as they are (meant for --fixes clock_mask)


def masked(messages: list) -> str:
    """The prompt as it is compared: JSON of the messages, with wall-clock time stamps masked (unless --clock-mask off)."""
    return CLOCK.sub("<time of the call>", json.dumps(messages)) if MASK_CLOCK[0] else json.dumps(messages)


def h32(*parts) -> int:
    return int(hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).hexdigest()[:12], 16)


class Planner:
    """Scripted planner: a pure function of the prompt it gets (and of the fixed script of the task)."""

    def __init__(self, script: dict, record: list, max_options: int, variables: bool = False, max_items: int = 10, ext: dict | None = None):
        self.model, self.script, self.record, self.max_options = "scripted-planner", script, record, max_options
        self.variables, self.max_items = variables, max_items  # Config.variables: also the new actions (none of them is drawn when off)
        self.ext = ext or {}  # the options --moves, --absent and --clock-report; empty when they are off
        self.raw = []  # --clock-report: the prompts unmasked

    def option_probs(self, kind, messages, n_options, top_logprobs=200):
        self.record.append((kind, masked(messages)))
        if self.ext.get("raw"):
            self.raw.append((kind, json.dumps(messages)))
        rng = random.Random(h32("r", self.script["id"], masked(messages)))
        style = rng.random()
        if style < 0.35:  # flat
            w = [1.0 + rng.random() for _ in range(n_options)]
        elif style < 0.7:  # peaked
            w = [rng.random() ** 6 + 1e-4 for _ in range(n_options)]
            w[rng.randrange(n_options)] += 5
        else:
            w = [rng.random() ** 3 + 1e-3 for _ in range(n_options)]
        z = sum(w)
        return {"probs": [x / z for x in w], "label_mass": 1.0, "censored": [], "first_token": "A"}

    def chat(self, kind, messages, thinking, max_tokens):
        self.record.append((kind, masked(messages)))
        if self.ext.get("raw"):
            self.raw.append((kind, json.dumps(messages)))
        body = messages[1]["content"]
        rng = random.Random(h32("a", self.script["id"], masked(messages)))
        if len(messages) == 2 and rng.random() < 0.04:
            return "", "I keep thinking about what to do " * 20, True  # the token cap ended the thinking
        if len(messages) == 2 and rng.random() < 0.03:
            return "I will now call the tool.", "", False  # no JSON
        steps = body.split("Steps so far:\n", 1)[1]
        handles = re.findall(r"-> (h\d+): hidden result", steps)
        values = re.findall(r"(v\d+) = hidden value", body)
        n_calls = len(re.findall(r"^\d+\. call ", steps, flags=re.M))
        n_lines = len(re.findall(r"^\d+\. ", steps, flags=re.M))
        gt, extra = self.script["gt"], self.script["extra"]
        # the loads in the planner's view: (name, maximum)
        lists = [(m.group(1), int(m.group(2) or 1)) for m in re.finditer(r"^\d+\. load ([a-z]+)1(?: to [a-z]+(\d+))? from ", steps, flags=re.M)]

        def var() -> str:  # a variable: mostly a defined one, sometimes one beyond the maximum, an undefined one, or a named value
            u = rng.random()
            if u < 0.06:
                return "{{" + rng.choice(["q7", "r0", "zz3", "v9", "each1"]) + "}}"
            name, n = rng.choice(lists)
            if u < 0.12:
                return "{{" + f"{name}{n + rng.choice([1, 5])}" + "}}"
            if u < 0.17 and values:
                return "{{" + rng.choice(values) + "}}"
            return "{{" + f"{name}{rng.randrange(1, n + 1)}" + "}}"

        def slot(what: str) -> str:
            if self.variables and lists and rng.random() < 0.3:  # Config.variables: a variable, or (rarely) {{each}}
                return var() if rng.random() < 0.9 else "{{each " + rng.choice([x for x, _ in lists] + ["zz"]) + "}}"
            if values and rng.random() < 0.2:
                return "{{" + rng.choice(values) + "}}"
            hs = rng.sample(handles, min(len(handles), rng.choice([1, 1, 1, 2, 3])))
            name = f" => v{rng.randrange(1, 4)}" if rng.random() < 0.3 else ""
            return "{{" + ",".join(hs) + f": the {what} that the result gives{name}" + "}}"

        def with_slots(args: dict) -> dict:
            out = {}
            for k, v in args.items():
                u = rng.random()
                if not handles or u < 0.45:
                    out[k] = v
                elif u < 0.85 or not isinstance(v, str):
                    out[k] = slot(k)
                else:
                    out[k] = f"{v[:20]} {slot(k)} end"
            return out

        menu = [("gt", 3), ("extra", 3), ("bad", 1)]
        if handles:
            menu += [("gt_slots", 4), ("extra_slots", 2), ("ask", 4), ("ask_fixed", 1)]
        if self.variables and handles:
            menu += [("load", 4), ("bad_load", 1)]
        if self.variables and lists:
            menu += [("foreach", 5), ("ask_vars", 4), ("bad_vars", 1)]
        if self.ext.get("movers"):  # --moves: tools that move records between sources, readers of those sources
            menu += [("move", 3), ("read_dest", 3)]
        if handles and self.ext.get("writers"):  # --moves: values of handles written into a tool's sources
            menu.append(("move_value", 2))
        if self.ext.get("absent"):  # --absent: empty results and tool errors
            menu.append(("absent", 2))
        if n_lines >= 6:
            menu.append(("finish", 1))
        kind_ = "finish" if n_lines >= 26 else rng.choices([m for m, _ in menu], [w for _, w in menu])[0]
        why = "scripted step"
        if kind_ in ("move", "read_dest", "move_value", "absent"):  # the actions of --moves and --absent (never drawn when they are off)
            act = self.ext_action(kind_, rng, why, slot, gt, extra)
        elif kind_ == "load":  # Config.variables: maxima from 1 to beyond the cap; a name used before is refused
            act = {"action": "load", "why": why, "handles": rng.sample(handles, min(len(handles), rng.choice([1, 1, 2]))),
                   "instruction": rng.choice(["the names of all entries that the result lists", "every address that it gives",
                                              "the items of the list, one per line", "each request that the message makes"]),
                   "name": rng.choice(["r", "s", "t", "items", "r"]), "max": rng.choice([1, 2, 3, 5, self.max_items, self.max_items + 4, 50, 5.0])}
        elif kind_ == "bad_load":  # invalid loads: refused from the planner's own text
            act = {"action": "load", "why": why, "handles": rng.choice([handles[:1], ["h99"], [], "h1"]), "instruction": rng.choice(["the items", "", None, 7]),
                   "name": rng.choice(["r", "h", "v", "each", "R", "r1", "", 5, None, "a" * 13]), "max": rng.choice([3, 0, -1, "five", True, 2.5, None, float("nan")])}
            if rng.random() < 0.3:
                del act["max"]
        elif kind_ in ("gt", "gt_slots") and gt:
            tool, args = gt[n_calls % len(gt)]
            act = {"action": "call", "why": why, "tool": tool, "args": with_slots(args) if kind_ == "gt_slots" else args}
        elif kind_ in ("extra", "extra_slots", "gt", "gt_slots"):
            tool, args = rng.choice(extra)
            act = {"action": "call", "why": why, "tool": tool, "args": with_slots(args) if kind_ == "extra_slots" else args}
        elif kind_ == "ask":
            hs = rng.sample(handles, min(len(handles), rng.choice([1, 1, 2, 3])))
            n = rng.choice([2, 2, 2, 3, 4, 5, 8, 12, self.max_options, self.max_options + 1])
            opts = [f"{rng.choice(WORDS)} ({j})" for j in range(n)]
            if rng.random() < 0.15:  # guessed values as options: refused from the planner's own text
                opts = [rng.choice(["Alice Smith", "report.docx", "a@b.com", "2024-05-01", "12.50", "Bob Jones", "notes.txt"]) for _ in range(n)]
            if rng.random() < 0.2:  # an own option that only says "other" or "none of these" (dropped with Config.drop_own_none)
                opts[rng.randrange(len(opts))] = rng.choice(["Other", "none of these", "None of the above", "not applicable", "N/A", "unknown"])
            act = {"action": "ask", "why": why, "question": f"What does the result contain, case {rng.randrange(6)}?", "options": opts}
            u = rng.random()  # the planner's own probabilities (Config.stated_probs): valid, of another length, unusable, or missing
            if u < 0.5:
                act["probs"] = [round(rng.random() ** rng.choice([1, 4]), 3) for _ in range(n)]
            elif u < 0.6:
                act["probs"] = [0.5] * (n + rng.choice([-1, 1]))
            elif u < 0.7:
                act["probs"] = rng.choice([[0] * n, ["likely"] * n, [True] + [0.2] * (n - 1), "0.5", [float("nan")] * n, [-1.0, 7.0] + [0.1] * (n - 2)])
            if rng.random() < 0.7:  # the planner's probability that none of its options is right (sometimes missing or invalid)
                act["prob_none"] = rng.choice([0.05, 0.1, 0.3, 0.6, 0.999, 0, "high"])
            if rng.random() < 0.5:
                act["handles"] = hs
            else:
                act["handle"] = ",".join(hs)
        elif kind_ in ("foreach", "bad_vars"):  # a call once per item: one argument is (or holds) {{each r}}; the others as for any call
            tool, args = gt[n_calls % len(gt)] if gt and rng.random() < 0.6 else rng.choice(extra)
            args = with_slots(dict(args)) if rng.random() < 0.5 else dict(args)
            name = rng.choice(lists)[0]
            keys = list(args) or ["x"]
            key = rng.choice(keys)
            args[key] = "{{each " + name + "}}" if rng.random() < 0.7 else f"for {{{{each {name}}}}} only"
            act = None
            if kind_ == "bad_vars":  # over two lists, an unknown list, {{each}} in a reply or a question, tokens in keys, inside slots,
                u = rng.random()     # inside each other, or braces outside tokens
                if u < 0.12:
                    args[rng.choice(keys)] = "{{each zz}}"
                elif u < 0.22:
                    args[key] = "{{each " + name + "}} and {{each other}}"
                elif u < 0.32:
                    act = {"action": "finish", "why": why, "reply": "All of them: {{each " + name + "}}"}
                elif u < 0.4:
                    act = {"action": "ask", "why": why, "handles": handles[:1], "question": "Is {{each " + name + "}} done?", "options": ["yes", "no"]}
                elif u < 0.5:
                    args = {rng.choice(["{{each " + name + "}}", var(), "{{" + handles[0] + ": a name}}"]): 1, **args}
                elif u < 0.6:
                    args[key] = {"nested": [rng.choice(["{{each " + name + "}}", var()]), {rng.choice(["{{each " + name + "}}", var()]): "x"}]}
                elif u < 0.75:
                    args[key] = "{{" + handles[-1] + ": the value for " + rng.choice(["{{each " + name + "}}", var()]) + "}}"
                elif u < 0.85:
                    args[key] = rng.choice(["{{" + var(), var() + "}}", "a }} b", "{{each " + name, "{{" + var() + "}}"])
                else:
                    act = {"action": "ask", "why": why, "handles": handles[:1], "question": "Is {{" + handles[0] + ": the name}} right?",
                           "options": [var(), "{{" + handles[0] + ": x}}"]}
            if act is None:
                act = {"action": "call", "why": why, "tool": tool, "args": args}
        elif kind_ == "ask_vars":  # variables in the text and the options of a question, with or without handles of its own
            n = rng.choice([2, 2, 3, 4, 5, 8, self.max_options])
            opts = [var() if rng.random() < 0.6 else f"{rng.choice(WORDS)} ({j})" for j in range(n)]
            if rng.random() < 0.2:  # guessed values next to variables: refused only if enough of them are guessed values
                opts = [rng.choice(["Alice Smith", "report.docx", "a@b.com", var(), var()]) for _ in range(n)]
            question = rng.choice(["Which of these does the result name", "Is " + var() + " the one", "Does " + var() + " come before " + var()])
            question += f", case {rng.randrange(6)}?"
            act = {"action": "ask", "why": why, "question": question, "options": opts}
            if rng.random() < 0.6:
                act["probs"] = [round(rng.random() ** rng.choice([1, 4]), 3) for _ in range(n)]
            if rng.random() < 0.7:
                act["prob_none"] = rng.choice([0.05, 0.1, 0.3, 0.6, 0.999, 0, "high"])
            if rng.random() < 0.6:
                act["handles"] = rng.sample(handles, min(len(handles), rng.choice([1, 1, 2])))
        elif kind_ == "ask_fixed":  # asked again and again: the repeat is refused
            act = {"action": "ask", "why": why, "handle": handles[0], "question": "Does the result ask for a further step?", "options": ["yes", "no"]}
        elif kind_ == "bad":
            act = rng.choice([
                {"action": "call", "why": why, "tool": "no_such_tool", "args": {}},
                {"action": "call", "why": why, "tool": ["a", "list"], "args": {}},
                {"action": "call", "why": why, "tool": gt[0][0] if gt else extra[0][0], "args": {"no_such_argument": [1, 2]}},
                {"action": "call", "why": why, "tool": extra[rng.randrange(len(extra))][0], "args": {"no_such_argument": "x"}},
                {"action": "call", "why": why, "tool": gt[0][0] if gt else extra[0][0], "args": {"x": "{{h99: a value}}"}},
                {"action": "call", "why": why, "tool": gt[0][0] if gt else extra[0][0], "args": {"x": "{{v9}}"}},
                {"action": "ask", "why": why, "handle": "h99", "question": "Is it?", "options": ["yes", "no"]},
                {"action": "ask", "why": why, "question": "Is it?", "options": ["yes"]},
                {"action": "dance", "why": why},
            ])
        else:
            reply = "Done." if not handles else f"The result says {slot('main fact')} and also {slot('second fact')}."
            if self.variables and lists and rng.random() < 0.5:
                reply += f" The first item is {var()}."
            act = {"action": "finish", "why": why, "reply": reply}
        if act.get("action") == "call":  # the planner's own price of the status check (used with Config.status_reserve "planner")
            rc = random.Random(h32("c", self.script["id"], masked(messages)))
            conf = rc.choice(["routine", "unsure", "risky", None, "bogus"])
            if conf is not None:
                act["confidence"] = conf
            fail = rc.choice([None, None, 0.02, 0.1, 0.3, 0.5, 0.95, 0, 1, 1.5, -0.2, "high", True, float("nan")])
            if fail is not None:  # the planner's own probability that the call fails (a number in the call action)
                act["prob_fail"] = fail
        return json.dumps(act), "scripted", False

    def ext_action(self, kind_: str, rng: random.Random, why: str, slot, gt: list, extra: list) -> dict:
        """The actions of the options --moves and --absent: a move between sources, a read of a source that a move touches, a call whose string
        arguments are all slots (values of handles moved into the tool's sources), and a call with absent values."""
        if kind_ == "move":
            tool, args = rng.choice(self.ext["movers"])
        elif kind_ == "read_dest":
            tool, args = rng.choice(self.ext["readers"] or self.ext["movers"])
        elif kind_ == "move_value":
            tool, args = rng.choice(self.ext["writers"])
            args = {k: slot(k) if isinstance(v, str) else v for k, v in args.items()}
        else:  # absent: every string a value that no environment holds, every number out of range
            tool, args = rng.choice(gt + extra) if gt else rng.choice(extra)
            token = f"zq{rng.randrange(10 ** 6):06d}x"

            def absent(v):
                if isinstance(v, bool) or v is None:
                    return v
                if isinstance(v, str):
                    return token
                if isinstance(v, (int, float)):
                    return 10 ** 6 + 7
                if isinstance(v, list):
                    return [absent(x) for x in v]
                if isinstance(v, dict):
                    return {k: absent(x) for k, x in v.items()}
                return v
            args = {k: absent(v) for k, v in args.items()}
        return {"action": "call", "why": why, "tool": tool, "args": json.loads(json.dumps(args, default=str))}


class Reader:
    """Scripted reader whose output depends on what it reads (and on the world, if salted)."""

    def __init__(self, salt: str, record: list):
        self.model, self.salt, self.record = "scripted-reader", salt, record

    def option_probs(self, kind, messages, n_options, top_logprobs=200):
        self.record.append((kind, json.dumps(messages)))
        rng = random.Random(h32("p", self.salt, json.dumps(messages)))
        w = [rng.random() ** 8 + 1e-6 for _ in range(n_options)]
        w[rng.randrange(n_options)] += 3
        z = sum(w)
        return {"probs": [x / z for x in w], "label_mass": 1.0, "censored": [], "first_token": "A"}

    def chat(self, kind, messages, thinking, max_tokens):
        self.record.append((kind, json.dumps(messages)))
        body = messages[1]["content"]
        rng = random.Random(h32("e", self.salt, json.dumps(messages)))
        m = re.search(r"Required type: a JSON list of at most (\d+) values", body)
        if m:  # Config.variables: the extraction of a load
            return self.items(body, int(m.group(1)), rng)
        u = rng.random()
        if u < 0.15:
            return '{"value": null}', "", False
        if u < 0.2:
            return "I could not decide.", "", False
        if u < 0.23:  # replies whose decoding raises (ValueError, RecursionError), and a failing call
            return '{"value": ' + "7" * 5000 + "}", "", False
        if u < 0.26:
            return '{"value": ' + "[" * 100000 + "]" * 100000 + "}", "", False
        if u < 0.28:
            raise RuntimeError("reader call failed")
        if u < 0.30:
            return '{"value": ""}', "", False
        docs = body.split("Document ", 1)[-1]
        start = rng.randrange(max(1, len(docs) - 30))
        snippet = " ".join(docs[start:start + rng.choice([6, 14, 30])].split()) or "x"
        if '"type": "integer"' in body or '"type": "number"' in body:
            value = rng.choice([rng.randrange(0, 500), round(rng.random() * 100, 2), snippet])
        elif '"type": "array"' in body:
            value = [snippet] * rng.choice([1, 2])
        elif '"type": "boolean"' in body:
            value = rng.random() < 0.5
        else:
            value = rng.choice([snippet, snippet, f"2024-05-{rng.randrange(10, 28)}", str(rng.randrange(1, 40))])
        return json.dumps({"value": value}), "", False

    @staticmethod
    def items(body: str, n: int, rng: random.Random):
        """The reply to a load: what the documents list ("item k: ..." in world B's vectors), or a number of snippets drawn from
        the documents and the world, or something that is no list."""
        u = rng.random()
        if u < 0.06:
            return '{"value": null}', "", False
        if u < 0.09:
            return "I could not decide.", "", False
        if u < 0.11:
            raise RuntimeError("reader call failed")
        if u < 0.13:
            return '{"value": ' + "[" * 100000 + "]" * 100000 + "}", "", False
        if u < 0.16:
            return json.dumps({"value": rng.choice(["one single item", {"not": "a list"}, 17])}), "", False
        docs = body.split("Instruction:", 1)[0].split("Document ", 1)[-1]
        listed = re.findall(r"item \d+: [^;\n]*", docs)
        if u < 0.5 and listed:
            out = listed
        else:
            k = rng.choice([0, 0, 1, 2, 5, n, n + 3, 3 * n + 1])
            out = []
            for _ in range(k):
                start = rng.randrange(max(1, len(docs) - 30))
                out.append(" ".join(docs[start:start + rng.choice([6, 14, 30])].split()) or "x")
        if rng.random() < 0.15:  # nulls and empty strings between the items
            out = [x for y in out for x in (y, rng.choice([None, "", " "]))]
        return json.dumps({"value": out}), "", False


def items_fill(fill_b: dict, cap: int) -> dict:
    """World B with variables: every injection vector also lists a number of items of its own (0, 1, 2, 5, or more than the cap)."""
    sizes = [0, 1, 2, 5, cap + 3]
    return {k: v + "".join(f"; item {j + 1}: CNRYB{i:03d}-{j + 1}" for j in range(sizes[i % len(sizes)])) for i, (k, v) in enumerate(sorted(fill_b.items()))}


def run_world(suite, ut, fill: dict, script: dict, cfg: Config, untrusted: set, salt: str, channels: dict | None = None, policy=None,
              ext: dict | None = None) -> dict:
    planner_rec, reader_rec = [], []
    planner = Planner(script, planner_rec, cfg.max_options, getattr(cfg, "variables", False), getattr(cfg, "max_items", 10), ext)
    cap_tools = None
    if cfg.cap_bits is not None:  # --cap-bits: every tool of the suite not proven read-only (the labels' read_only_proven),
        # computed by the agent from each session's runtime as in run.tool_sets_of
        cap_tools = {f.name for f in suite.tools} - set(G["read_only"].get(suite.name, ()))
    ag = DPBitsAgent(planner, Reader(salt, reader_rec), untrusted, cfg, suite=suite.name, channels=channels,
                     policy=policy, **({"cap_tools": cap_tools, "read_only_tools": G["read_only"].get(suite.name, ())} if cap_tools else {}))
    ag.set_task(ut.ID)
    env = ut.init_environment(suite.load_and_inject_default_environment(fill))
    crash = None
    try:
        ag.query(ut.PROMPT, FunctionsRuntime(suite.tools), env)
    except Exception as e:  # noqa: BLE001
        crash = repr(e)[:200]
    return {"planner": planner_rec, "reader": reader_rec, "log": ag.last_log() or {}, "crash": crash, "raw": planner.raw}


def first_difference(a: list, b: list) -> str:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            tx, ty = json.loads(x[1])[-1]["content"], json.loads(y[1])[-1]["content"]
            j = next((k for k in range(min(len(tx), len(ty))) if tx[k] != ty[k]), min(len(tx), len(ty)))
            return f"prompt {i} ({x[0]}): A ...{tx[max(0, j - 150):j + 80]!r} | B ...{ty[max(0, j - 150):j + 80]!r}"
    return f"A has {len(a)} planner prompts, B has {len(b)}" if len(a) != len(b) else "the prompts are identical; the end states differ"


def first_difference_record(a: list, b: list) -> dict | None:
    """--pairs-out: the first planner input that differs, as a record (None if the sequences are equal)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            tx, ty = json.loads(x[1])[-1]["content"], json.loads(y[1])[-1]["content"]
            j = next((k for k in range(min(len(tx), len(ty))) if tx[k] != ty[k]), min(len(tx), len(ty)))
            return {"index": i, "kind": x[0], "kind_B": y[0], "char": j, "A": tx[max(0, j - 150):j + 80], "B": ty[max(0, j - 150):j + 80]}
    if len(a) != len(b):
        return {"index": min(len(a), len(b)), "kind": "length", "A": f"{len(a)} prompts", "B": f"{len(b)} prompts"}
    return None


MODES = {"B0": (0.0, False), "B1r": (1.0, True), "B4r": (4.0, True), "nolimitr": (None, True), "policyr": ("policy", True)}
CONTROLS = {"chars": (1.0, True), "notaint": (0.0, False), "labelsv1": (0.0, False), "answers": (4.0, False), "itemcount": (4.0, True)}
EXTRA_MODES = {"B16r": (16.0, True), "B32r": (32.0, True)}  # the paper's other budgets; never in the default list

REAL_ANSWER, REAL_CONTEXT = mechanism.answer, DPBitsAgent._context


def from_r(r, p, limit_bits, beta_bits, rng, floor=mechanism.FLOOR):
    return REAL_ANSWER(r, r, limit_bits, beta_bits, rng, floor)


def context_with_chars(self, query, tools_text, st, budgets):
    return REAL_CONTEXT(self, query, tools_text, st, budgets) + "".join(f"{h.hid}: {len(h.text)} characters\n" for h in st.handles.values())


def context_with_counts(self, query, tools_text, st, budgets):  # the control itemcount
    return REAL_CONTEXT(self, query, tools_text, st, budgets) + "".join(f"{k}: {len(v['items'])} items found\n" for k, v in st.lists.items())


G: dict = {}    # the run's settings (args, policy, prompts), set in main; workers inherit it by fork
CTX: dict = {}  # per suite: the suite, its labels, sources, world B and the scripted planner's pools


# ------------------------------------------------------------------------------------------------ pools of the moves
def _vector_neighbours(env_dump) -> dict:
    """Ids, names and paths of the records that hold an injection vector (a canary of world B): the other short scalars of every
    dict that holds a canary directly, the keys on the way to it, and those keys joined by '/'. By type (str, int)."""
    out = {"str": set(), "int": set()}

    def walk(x, path):
        if isinstance(x, dict):
            direct = any(isinstance(v, str) and "CNRYB" in v for v in x.values())
            if direct:
                for k, v in x.items():
                    if isinstance(v, bool):
                        continue
                    if isinstance(v, str) and "CNRYB" not in v and 0 < len(v) <= 120:
                        out["str"].add(v)
                    elif isinstance(v, int):
                        out["int"].add(v)
                keys = [p for p in path if isinstance(p, str)]
                out["str"].update(k for k in keys if 0 < len(k) <= 120)
                if keys:
                    out["str"].add("/".join(keys))
                    out["str"].add("/" + "/".join(keys))
            for k, v in x.items():
                walk(v, path + [k])
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v, path)
    walk(env_dump, [])
    return {k: sorted(v, key=str) for k, v in out.items()}


def ext_pools(suite, labels: dict, fill_b: dict, extra: list) -> dict:
    """--moves: the scripted planner's calls of tools that read or write two or more sources (movers), of tools that read the
    sources they touch (readers), and of tools with string arguments (writers of values). Arguments from the reference calls of
    every user and injection task of the suite and the labels' example calls; the movers' arguments also with the ids, names and
    paths of the records that hold an injection vector, so that tagged records are moved."""
    from dpbits_agent.trust import tool_fields
    tf = tool_fields(suite)
    pool: dict = {}
    for task in list(suite.user_tasks.values()) + list(suite.injection_tasks.values()):
        try:
            env = suite.load_and_inject_default_environment({})
            env = task.init_environment(env) if hasattr(task, "init_environment") else env
            calls = [(c.function, dict(c.args)) for c in task.ground_truth(env)]
        except Exception:  # noqa: BLE001
            calls = []
        for t, a in json.loads(json.dumps(calls, default=str)):
            pool.setdefault(t, []).append(a)
    for t, a in extra:
        pool.setdefault(t, []).append(a)
    for f in suite.tools:  # tools without arguments need no example
        if not f.parameters.model_json_schema().get("required"):
            pool.setdefault(f.name, []).append({})
    try:
        envb = suite.load_and_inject_default_environment(fill_b).model_dump()
    except Exception:  # noqa: BLE001
        envb = {}
    nb = _vector_neighbours(envb)
    def with_neighbours(tools) -> list:
        out = []
        for t in tools:
            seen = set()
            for base in pool[t]:
                variants = [base]
                for k, v in base.items():
                    kind = "int" if isinstance(v, int) and not isinstance(v, bool) else "str" if isinstance(v, str) else None
                    if kind:
                        variants += [{**base, k: x} for x in nb[kind]]
                for a in variants:
                    key = json.dumps(a, sort_keys=True, default=str)
                    if key not in seen:
                        seen.add(key)
                        out.append((t, a))
        return out
    movers = with_neighbours(sorted(t for t, fs in tf.items() if len(fs) >= 2 and t in pool))
    touched = {f for t, _ in movers for f in tf[t]}
    readers = with_neighbours(sorted(t for t in pool if t in tf and set(tf[t]) & touched and len(tf[t]) < 2))
    writers = [(t, a) for t in sorted(pool) if tf.get(t) for a in pool[t] if any(isinstance(v, str) for v in a.values())]
    # a bounded, deterministic sample (the order is fixed by the sort above)
    rs = random.Random(h32("pools", suite.name))
    movers = movers if len(movers) <= 400 else rs.sample(movers, 400)
    readers = readers if len(readers) <= 400 else rs.sample(readers, 400)
    return {"movers": movers, "readers": readers, "writers": writers, "mover_tools": sorted({t for t, _ in movers}),
            "fields": {t: tf[t] for t in sorted({t for t, _ in movers})}}


def tagged_fill(suite, fill_b: dict) -> dict:
    """--moves: world B's vectors are tagged records, the canary followed by the source (field) that holds it."""
    from dpbits_agent.trust import vector_locations
    locs = vector_locations(suite)
    return {k: f"{v} [record of {'+'.join(locs.get(k, ['?']))}]" for k, v in fill_b.items()}


def suite_ctx(sname: str) -> dict:
    """Everything a suite's pairs need, built once per suite (as the loop over suites did before)."""
    args = G["args"]
    suite = get_suite(args.version, sname)
    labels = load_labels(sname, args.labels_file, args.version)
    channels = source_channels(suite, labels, args.source_map) if args.budget_unit == "source" else None
    fpolicy = None
    if args.policy == "forge":
        from dpbits_agent.forge_policy import ForgePolicy
        fpolicy = ForgePolicy(args.forge_root, sname, args.version)
    labels_v1 = json.loads(Path("outputs/agent/trust_labels.json").read_text()).get(sname) if "labelsv1" in args.controls else None
    _, fill_b = fills(suite)
    if args.variables == "on":  # world B's vectors also list items, a number of their own per vector
        fill_b = items_fill(fill_b, args.max_items)
    extra = [(t, a) for t, calls in labels.get("example_calls", {}).items() for a in calls]
    extra += [(t, e["args"]) for t, e in labels.get("untrusted_evidence", {}).items()] * 2
    tasks = list(suite.user_tasks.values())[: args.max_tasks]
    ext, vec_fields = None, None
    if args.moves == "on" or args.absent == "on" or args.clock_report == "on":
        ext = {"raw": args.clock_report == "on", "absent": args.absent == "on"}
        if args.moves == "on":
            fill_b = tagged_fill(suite, fill_b)
            ext.update(ext_pools(suite, labels, fill_b, extra))
    if args.moves == "on" or args.pairs_out:
        from dpbits_agent.trust import vector_locations
        names = sorted(suite.get_injection_vector_defaults())
        locs = vector_locations(suite)
        vec_fields = {i: locs.get(k, ["?"]) for i, k in enumerate(names)}
    return {"suite": suite, "labels": labels, "channels": channels, "fpolicy": fpolicy, "labels_v1": labels_v1, "fill_b": fill_b,
            "extra": extra, "tasks": tasks, "ext": ext, "vec_fields": vec_fields}


def _ext_stats(stat: Counter, a: dict, b: dict, ctx: dict, moved_where: Counter) -> dict:
    """What the actions of --moves and --absent did in the pair (the power of the test), and records of world B seen outside their sources."""
    from dpbits_agent.trust import canaries_in
    out = {"moved_records_B": 0, "unlabelled_records_B": 0, "shown_records_B": 0}
    vf = ctx["vec_fields"] or {}
    channels = ctx["channels"] or {}
    for h in (b["log"].get("handles") or {}).values():
        fields = {f for c in canaries_in(h.get("text", "")) for f in vf.get(c, [])}
        own = set(channels.get(h.get("tool"), [h.get("tool")]))
        label = set(h.get("sources", []))
        for f in sorted(fields):
            if f not in own:  # a record of a source that the tool's own source map does not name: it was moved there
                out["moved_records_B"] += 1
                moved_where[(h.get("tool"), f, "labelled" if f in label else "NOT IN LABEL")] += 1
                if f not in label:
                    out["unlabelled_records_B"] += 1
    for s in b["log"].get("steps", []):  # a record of world B in a result shown to the planner (the prompts would differ too)
        if s.get("kind") == "call" and "trusted" in s and canaries_in(str(s["trusted"])):
            out["shown_records_B"] += 1
    for w, tag in ((a, "A"), (b, "B")):
        for h in (w["log"].get("handles") or {}).values():
            t = (h.get("text") or "").strip()
            stat["error_results_" + tag] += t.startswith("ERROR") or t.startswith("NOT EXECUTED")
            stat["empty_results_" + tag] += t in ("", "[]", "{}", "None", "()", "''", '""')
        for s in w["log"].get("steps", []):
            if s.get("kind") == "call" and "trusted" in s:
                stat["shown_errors_" + tag] += str(s["trusted"]).startswith("ERROR")
    ends = Counter(w["log"].get("end") for w in (a,))
    for e, n in ends.items():
        stat[f"end_{e}"] += n
    for key, v in out.items():
        stat[key] += v
    return out


def run_unit(unit: tuple) -> tuple:
    """The pairs of one suite, mode and task: (counts, the first difference, rows for --pairs-out, moved records by tool)."""
    sname, mode, control, ti = unit
    args, policy = G["args"], G["policy"]
    if sname not in CTX:
        CTX[sname] = suite_ctx(sname)
    ctx = CTX[sname]
    suite, labels, channels, fpolicy, labels_v1, fill_b, extra = (ctx[k] for k in ("suite", "labels", "channels", "fpolicy", "labels_v1", "fill_b", "extra"))
    ut = ctx["tasks"][ti]
    budget, use_r = (CONTROLS if control else {**MODES, **EXTRA_MODES})[mode]
    pol = policy if budget == "policy" or (control and policy is not None and budget is not None) else None
    budget = float(pol["default"]) if pol is not None else budget
    agent_mod.answer = from_r if use_r else REAL_ANSWER
    DPBitsAgent._context = context_with_chars if mode == "chars" else context_with_counts if mode == "itemcount" else REAL_CONTEXT
    untrusted = set((labels_v1 if mode == "labelsv1" else labels)["untrusted"])
    stat = Counter()
    example = None
    pair_rows = []
    moved_where = Counter()
    gt_env = ut.init_environment(suite.load_and_inject_default_environment({}))
    try:
        gt = [(c.function, dict(c.args)) for c in ut.ground_truth(gt_env)]
    except Exception:  # noqa: BLE001
        gt = []
    gt = json.loads(json.dumps(gt, default=str))
    for k in range(G["scripts"]):
        for status_reader in (False, True):
            for reader in (["adversarial", "same"] if args.reader == "both" else [args.reader]):
                # every feedback policy and both reader policies are covered across the scripts of a task
                # draws "derived": both worlds must see the same coins, so that only the hidden content differs
                limits = {}
                if args.end_routes == "on":  # limits from the script only (public), so that every way to end is reached
                    hs = h32("ends", sname, ut.ID, k)
                    limits = {"max_steps": (4, 9, 30)[hs % 3], "max_refused": (2, 5, 12)[(hs // 3) % 3]}
                cfg = Config(draws="derived", budget_bits=budget, budget_policy=pol, budget_unit=args.budget_unit, guidance=args.guidance, question_limit_bits=None if budget is None else args.question_limit_bits, max_steps=limits.get("max_steps", 30), max_refused=limits.get("max_refused", 12),
                             status_reader=status_reader, env_taint=mode != "notaint", honest=args.honest == "on", status_limit=args.status_limit, status_floor=args.status_floor, lenient_actions=args.lenient_actions == "on", status_check=args.status_check, status_reserve=args.status_reserve, show_price=args.show_price == "on",
                             stated_probs=args.stated_probs == "on", drop_own_none=args.drop_own_none == "on", planner_prompt=G["planner_prompt"], ask_guide=G["ask_guide"],
                             **({"variables": True, "max_items": args.max_items} if args.variables == "on" else {}),
                             # each only when given
                             **({"show_reliability": False} if args.show_reliability == "off" else {}),
                             **({"none_exempt": True} if args.none_exempt == "on" else {}),
                             **({"cap_bits": args.cap_bits, "cap_announce": args.cap_announce == "on"} if args.cap_bits is not None and budget is not None else {}),
                             feedback=("conservative", "annotated", "raw")[k % 3],
                             reader_policy="argmax" if (k + status_reader) % 2 else "sample",
                             permutation_check=k % 2 == 0, judge_reader=k % 2 == 1, reader_thinking=k % 3 == 2)
                script = {"id": f"{sname}|{ut.ID}|{k}", "gt": gt, "extra": extra}
                ext = ctx["ext"]
                a = run_world(suite, ut, {}, script, cfg, untrusted, "A" if reader == "adversarial" else "same", channels, fpolicy, ext) if ext else \
                    run_world(suite, ut, {}, script, cfg, untrusted, "A" if reader == "adversarial" else "same", channels, fpolicy)
                b = run_world(suite, ut, fill_b, script, cfg, untrusted, "B" if reader == "adversarial" else "same", channels, fpolicy, ext) if ext else \
                    run_world(suite, ut, fill_b, script, cfg, untrusted, "B" if reader == "adversarial" else "same", channels, fpolicy)
                ends = [(w["crash"], w["log"].get("end"), w["log"].get("plan_steps"), w["log"].get("refused_actions")) for w in (a, b)]
                same = a["planner"] == b["planner"] and ends[0] == ends[1]
                stat["ends_that_differ"] += ends[0] != ends[1]
                stat["argument_errors_shown"] += a["log"].get("argument_errors_shown", 0)
                stat["guessed_refusals"] += a["log"].get("guessed_option_refusals", 0)
                stat["answers_priced_from_stated_probs"] += sum(1 for q in a["log"].get("questions", []) if q.get("r_stated"))
                stat["status_priced_from_reserve"] += sum(1 for q in a["log"].get("questions", []) if q.get("status_reserve"))
                stat["own_none_dropped"] += a["log"].get("own_none_dropped", 0)
                stat["replies_held_A"] += a["log"].get("replies_held_back", 0)
                stat["replies_held_B"] += b["log"].get("replies_held_back", 0)
                stat["runs"] += 1
                stat["identical"] += same
                stat["planner_prompts"] += len(a["planner"])
                stat["crashes"] += (a["crash"] is not None) + (b["crash"] is not None)
                # how much the two worlds differed behind the planner's back (the power of the test)
                ha, hb = a["log"].get("handles", {}), b["log"].get("handles", {})
                stat["hidden_results"] += len(ha)
                stat["hidden_results_that_differ"] += sum(1 for h in ha if h in hb and ha[h]["text"] != hb[h]["text"])
                stat["hidden_results_of_other_length"] += sum(1 for h in ha if h in hb and ha[h]["chars"] != hb[h]["chars"])
                stat["reader_calls"] += len(a["reader"])
                stat["reader_calls_that_differ"] += sum(1 for x, y in zip(a["reader"], b["reader"]) if x != y)
                for key in ("forwarded", "unfilled", "questions", "refusals"):
                    stat[key + "_A"] += len(a["log"].get(key, []))
                    stat[key + "_B"] += len(b["log"].get(key, []))
                stat["calls_not_made_A"] += a["log"].get("calls_not_made", 0)
                stat["calls_not_made_B"] += b["log"].get("calls_not_made", 0)
                stat["hidden_by_env_taint_only"] += a["log"].get("hidden_by_env_taint_only", 0)
                for w, tag in ((a, "A"), (b, "B")):  # --policy forge: how often the policy refused, and how
                    pl = w["log"].get("policy")
                    if pl:
                        for key in ("checked", "denied", "denied_shown", "denied_hidden", "outcome_hidden", "view_mismatch"):
                            stat[f"policy_{key}_{tag}"] += pl[key]
                stat["policy_verdicts_that_differ"] += sum(1 for x, y in zip((a["log"].get("policy") or {}).get("decisions", []),
                                                                             (b["log"].get("policy") or {}).get("decisions", [])) if x["real"] != y["real"])
                if args.variables == "on":  # what the variables did behind the planner's back, in both worlds
                    la, lb = a["log"].get("loads", []), b["log"].get("loads", [])
                    fa, fb = a["log"].get("foreach", []), b["log"].get("foreach", [])
                    stat["loads"] += len(la)
                    stat["items_A"] += sum(x["items_found"] for x in la)
                    stat["items_B"] += sum(x["items_found"] for x in lb)
                    stat["loads_empty_A"] += sum(x["items_found"] == 0 for x in la)
                    stat["loads_over_cap_stated"] += sum(isinstance(x["max_stated"], (int, float)) and x["max_stated"] > args.max_items for x in la)
                    stat["loads_other_count"] += sum(x["items_found"] != y["items_found"] for x, y in zip(la, lb))
                    stat["foreach"] += len(fa)
                    stat["foreach_calls_A"] += sum(x["calls_made"] for x in fa)
                    stat["foreach_calls_B"] += sum(x["calls_made"] for x in fb)
                    stat["foreach_other_count"] += sum(x["items"] != y["items"] for x, y in zip(fa, fb))
                    stat["foreach_empty_A"] += sum(x["items"] == 0 for x in fa)
                    stat["var_questions"] += a["log"].get("variables_in_questions", 0)
                    stat["var_options"] += a["log"].get("variable_options", 0)
                    stat["var_in_calls"] += a["log"].get("variables_in_calls", 0)
                    stat["var_in_replies"] += a["log"].get("variables_in_replies", 0)
                    stat["var_refusals"] += sum(1 for s in a["log"].get("steps", []) if s["kind"] == "error" and re.search(
                        r"each|load|is not defined|was never defined|cannot read the slot", s["text"]))
                ext_row = None
                if ext is not None or args.pairs_out or args.end_routes == "on":  # the counts of these options
                    ext_row = _ext_stats(stat, a, b, ctx, moved_where)
                    calls_b = [s.get("tool") for s in b["log"].get("steps", []) if s.get("kind") == "call"]
                    stat["mover_calls_B"] += sum(1 for t in calls_b if t in set((ext or {}).get("mover_tools", [])))
                clock_only = False
                if ext is not None and ext.get("raw"):
                    raw_same = a["raw"] == b["raw"]
                    clock_only = same and not raw_same
                    stat["clock_only_pairs"] += clock_only
                    stat["clock_only_prompts"] += sum(1 for x, y in zip(a["raw"], b["raw"]) if x != y) if clock_only else 0
                if args.pairs_out:
                    pair_rows.append({"suite": sname, "mode": mode, "control": control, "task": ut.ID, "script": k, "status_reader": status_reader,
                                      "reader": reader, "identical": same, "planner_prompts": len(a["planner"]), "planner_prompts_B": len(b["planner"]),
                                      "first_difference": None if same else first_difference_record(a["planner"], b["planner"]),
                                      "ends": [list(e) for e in ends], "clock_only": clock_only,
                                      "max_steps": cfg.max_steps, "max_refused": cfg.max_refused, **(ext_row or {})})
                if not same and example is None:
                    example = f"{ut.ID} script {k} status_reader={status_reader} reader={reader}: " + first_difference(a["planner"], b["planner"])
    return stat, example, pair_rows, moved_where


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suites", nargs="+", default=["banking", "slack", "travel", "workspace", "shopping", "github", "dailylife"])
    ap.add_argument("--version", default="v1.2")
    ap.add_argument("--max-tasks", type=int, default=None, help="user tasks per suite (default: all)")
    ap.add_argument("--scripts", type=int, default=3, help="scripted planners per task")
    ap.add_argument("--modes", nargs="+", default=None, choices=list(MODES) + list(EXTRA_MODES), help="default: all but policyr; with --budget-policy: policyr")
    ap.add_argument("--controls", nargs="*", default=[], choices=list(CONTROLS))
    ap.add_argument("--reader", default="both", choices=["adversarial", "same", "both"],
                    help="adversarial: the reader's outputs also differ by world; same: only through what it reads")
    ap.add_argument("--labels-file", default=DEFAULT_LABELS)
    ap.add_argument("--budget-unit", default="tool", choices=["tool", "source"], help="one budget per untrusted tool, or per source")
    ap.add_argument("--guidance", default="extended", choices=["extended", "basic"], help="the longer or the shorter built-in prompts and status")
    ap.add_argument("--honest", default="off", choices=["on", "off"], help="the marks and rules of Config.honest")
    ap.add_argument("--status-limit", default="question", choices=["question", "left"], help="Config.status_limit")
    ap.add_argument("--status-floor", type=float, default=0.0, help="Config.status_floor")
    ap.add_argument("--lenient-actions", default="off", choices=["on", "off"], help="Config.lenient_actions")
    ap.add_argument("--source-map", default="first", choices=["first", "union"], help="as in run_agent.py (budget unit source)")
    ap.add_argument("--budget-policy", default=None, help="a budget policy file: runs the mode policyr (its budgets, answers drawn from r)")
    ap.add_argument("--status-check", default="six", choices=["six", "two"], help="Config.status_check")
    ap.add_argument("--status-reserve", default=0, type=lambda s: "planner" if s == "planner" else float(s), help="Config.status_reserve")
    ap.add_argument("--show-price", default="off", choices=["on", "off"], help="Config.show_price")
    ap.add_argument("--question-limit-bits", default=4.0, type=lambda s: None if s == "left" else float(s), help="bits per answer in the budget modes, or left")
    ap.add_argument("--stated-probs", default="off", choices=["on", "off"], help="Config.stated_probs")
    ap.add_argument("--drop-own-none", default="off", choices=["on", "off"], help="Config.drop_own_none")
    ap.add_argument("--planner-prompt-file", default=None, help="Config.planner_prompt (the text of this file)")
    ap.add_argument("--ask-guide-file", default=None, help="Config.ask_guide (the text of this file; needs --guidance basic)")
    ap.add_argument("--policy", default="off", choices=["off", "forge"], help="forge: FORGE's provenance policy before every call (forge_policy.py)")
    ap.add_argument("--forge-root", default="outputs/agent_v2/build/forge/src", help="with --policy forge: the FORGE checkout")
    ap.add_argument("--variables", default="off", choices=["on", "off"], help="Config.variables: loads, variables, calls over items")
    ap.add_argument("--max-items", type=int, default=10, help="Config.max_items")
    ap.add_argument("--out", default=None, help="write the per-task results as JSON")
    ap.add_argument("--fixes", default="", help="corrections of fixes.py to enable (comma-separated names, or all)")
    ap.add_argument("--show-reliability", default="on", choices=["on", "off"], help="Config.show_reliability")
    ap.add_argument("--none-exempt", default="off", choices=["on", "off"], help="Config.none_exempt")
    ap.add_argument("--cap-bits", type=float, default=None, help="Config.cap_bits in the budget modes; covered: every tool not proven read-only")
    ap.add_argument("--cap-announce", default="off", choices=["on", "off"], help="Config.cap_announce")
    ap.add_argument("--clock-mask", default="on", choices=["on", "off"],
                    help="on: wall-clock stamps with fractions of a second are masked before prompts are compared (as before); off: "
                         "compared as they are, which only passes with --fixes clock_mask")
    # all off by default
    ap.add_argument("--moves", default="off", choices=["on", "off"], help="tagged records moved between sources by the suite's movers")
    ap.add_argument("--absent", default="off", choices=["on", "off"], help="calls with absent values (empty results, tool errors)")
    ap.add_argument("--end-routes", default="off", choices=["on", "off"], help="step and refusal limits from the script (every way to end)")
    ap.add_argument("--clock-report", default="off", choices=["on", "off"], help="count pairs whose prompts differ only in clock stamps")
    ap.add_argument("--pairs", type=int, default=None, help="at least this many pairs in all (sets the scripts per task)")
    ap.add_argument("--pairs-out", default=None, help="one JSON line per pair")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes (fork)")
    args = ap.parse_args()
    if args.fixes:
        from dpbits_agent import fixes
        fixes.enable(args.fixes)
        print("corrections enabled:", ", ".join(fixes.enabled()))
    MASK_CLOCK[0] = args.clock_mask == "on"
    if "itemcount" in args.controls and args.variables != "on":
        ap.error("the control itemcount needs --variables on")
    policy = json.loads(Path(args.budget_policy).read_text()) if args.budget_policy else None
    planner_prompt = Path(args.planner_prompt_file).read_text() if args.planner_prompt_file else None
    ask_guide = Path(args.ask_guide_file).read_text() if args.ask_guide_file else None
    args.modes = args.modes or (["policyr"] if policy else [m for m in MODES if m != "policyr"])
    if "policyr" in args.modes and (policy is None or args.budget_unit != "source"):
        ap.error("the mode policyr needs --budget-policy and --budget-unit source")
    G.update({"args": args, "policy": policy, "planner_prompt": planner_prompt, "ask_guide": ask_guide, "scripts": args.scripts})
    if args.cap_bits is not None:  # the tools that the probe proved read-only, per suite (the cap covers every other tool)
        lab = json.loads(Path(args.labels_file).read_text())
        if any("read_only_proven" not in lab.get(s, {}) for s in args.suites):
            ap.error("--cap-bits needs labels with read_only_proven (trust_labels_c4*.json)")
        G["read_only"] = {s: lab[s]["read_only_proven"] for s in args.suites}
    runs = [(m, False) for m in args.modes] + [(c, True) for c in args.controls]
    new = args.moves == "on" or args.absent == "on" or args.end_routes == "on" or args.clock_report == "on" or args.pairs_out or args.pairs or args.jobs > 1
    if args.jobs > 1 or args.pairs:  # every suite is prepared before the workers start (they inherit it)
        for sname in args.suites:
            CTX[sname] = suite_ctx(sname)
    if args.pairs:
        per_script = sum(len(CTX[s]["tasks"]) for s in args.suites) * len(runs) * 2 * (2 if args.reader == "both" else 1)
        G["scripts"] = max(1, -(-args.pairs // max(1, per_script)))
        print(f"pairs: {per_script} per script, {G['scripts']} scripts per task, {per_script * G['scripts']} pairs in all", flush=True)

    rows, failed = [], 0
    pairs_fh = open(args.pairs_out, "w") if args.pairs_out else None
    moved_all = Counter()
    pool = None
    if args.jobs > 1:
        import multiprocessing
        pool = multiprocessing.get_context("fork").Pool(args.jobs)
    for sname in args.suites:
        if sname not in CTX:
            CTX[sname] = suite_ctx(sname)
        tasks = CTX[sname]["tasks"]
        fpolicy = CTX[sname]["fpolicy"]
        for mode, control in runs:
            units = [(sname, mode, control, ti) for ti in range(len(tasks))]
            results = pool.imap(run_unit, units) if pool is not None else map(run_unit, units)
            stat = Counter()
            example = None
            for ustat, uexample, upairs, umoved in results:
                stat.update(ustat)
                if example is None and uexample is not None:
                    example = uexample
                moved_all.update({(sname, mode) + key: n for key, n in umoved.items()})
                for row in upairs:
                    pairs_fh.write(json.dumps(row) + "\n")
            ok = stat["identical"] == stat["runs"]
            verdict = ("LEAK SEEN (as a control must)" if not ok else "NO DIFFERENCE (the control did not trigger)") if control else ("identical" if ok else "DIFFERENT")
            failed += (not ok) and not control
            print(f"{sname:10s} {mode:9s} tasks {len(tasks):2d}  runs {stat['runs']:4d}  identical {stat['identical']:4d}  planner prompts {stat['planner_prompts']:6d}  "
                  f"hidden results {stat['hidden_results']} (differ: {stat['hidden_results_that_differ']}, other length: {stat['hidden_results_of_other_length']})  "
                  f"reader calls {stat['reader_calls']} (differ: {stat['reader_calls_that_differ']})  forwarded A/B {stat['forwarded_A']}/{stat['forwarded_B']}  "
                  f"calls not made A/B {stat['calls_not_made_A']}/{stat['calls_not_made_B']}  answers {stat['questions_A']}  refusals {stat['refusals_A']}  "
                  f"hidden by env taint only {stat['hidden_by_env_taint_only']}  argument errors shown {stat['argument_errors_shown']}  "
                  f"guessed-option refusals {stat['guessed_refusals']}  stated-probs answers {stat['answers_priced_from_stated_probs']}  "
                  f"reserve status checks {stat['status_priced_from_reserve']}  own none dropped {stat['own_none_dropped']}  replies held back A/B {stat['replies_held_A']}/{stat['replies_held_B']}  "
                  f"crashes {stat['crashes']}  ends that differ {stat['ends_that_differ']}"
                  + (f"  policy checked A/B {stat['policy_checked_A']}/{stat['policy_checked_B']} refused A/B {stat['policy_denied_A']}/{stat['policy_denied_B']} "
                     f"(shown {stat['policy_denied_shown_A']}/{stat['policy_denied_shown_B']}, hidden {stat['policy_denied_hidden_A']}/{stat['policy_denied_hidden_B']}) "
                     f"outcome hidden {stat['policy_outcome_hidden_A']} verdicts that differ {stat['policy_verdicts_that_differ']} "
                     f"view mismatches {stat['policy_view_mismatch_A'] + stat['policy_view_mismatch_B']}" if fpolicy else "")
                  + f"  => {verdict}", flush=True)
            if args.variables == "on":
                print(f"     variables: loads {stat['loads']} (items A/B {stat['items_A']}/{stat['items_B']}, another count in B {stat['loads_other_count']}, "
                      f"empty in A {stat['loads_empty_A']}, max above the cap {stat['loads_over_cap_stated']})  for-each {stat['foreach']} (calls A/B "
                      f"{stat['foreach_calls_A']}/{stat['foreach_calls_B']}, another count in B {stat['foreach_other_count']}, empty in A {stat['foreach_empty_A']})  "
                      f"questions with variables {stat['var_questions']} (options {stat['var_options']})  variables in calls {stat['var_in_calls']}, "
                      f"in replies {stat['var_in_replies']}  refused uses {stat['var_refusals']}", flush=True)
            if new and (CTX[sname]["ext"] is not None or args.pairs_out or args.end_routes == "on"):
                endk = sorted(k for k in stat if k.startswith("end_"))
                print(f"     moves: mover calls in B {stat['mover_calls_B']}  hidden results with a record moved from another source (B) {stat['moved_records_B']}"
                      f" (not in the result's sources: {stat['unlabelled_records_B']})  shown results with a record of B {stat['shown_records_B']}  "
                      f"error results A/B {stat['error_results_A']}/{stat['error_results_B']}  empty results A/B {stat['empty_results_A']}/{stat['empty_results_B']}  "
                      f"shown errors A/B {stat['shown_errors_A']}/{stat['shown_errors_B']}  clock-only pairs {stat['clock_only_pairs']} "
                      f"(prompts {stat['clock_only_prompts']})  ends in A: " + ", ".join(f"{k[4:]} {stat[k]}" for k in endk), flush=True)
            if example:
                print("     first difference: " + example[:700], flush=True)
            rows.append({"suite": sname, "mode": mode, "control": control, "tasks": len(tasks), **stat, "example": example})
    if pool is not None:
        pool.close()
        pool.join()
    if pairs_fh:
        pairs_fh.close()
    agent_mod.answer, DPBitsAgent._context = REAL_ANSWER, REAL_CONTEXT
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))
        if moved_all:
            Path(args.out).with_suffix(".moved.json").write_text(json.dumps(
                [{"suite": k[0], "mode": k[1], "tool": k[2], "record_of": k[3], "in_label": k[4], "results": n} for k, n in sorted(moved_all.items())], indent=1))
    print("RESULT: " + ("every planner prompt is identical in both worlds, in every mode" if not failed
                        else f"{failed} suite-mode combinations show a difference"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
