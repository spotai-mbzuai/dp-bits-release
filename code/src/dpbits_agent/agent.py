"""The DP-Bits agent as an AgentDojo pipeline element.

A trusted planner works step by step and never reads the result of an untrusted tool. Such a result is kept
as a handle. The planner can (a) call a tool, with arguments it writes or with slots that a reader fills from
handles, (b) ask a multiple-choice question about handles, answered through the DP-Bits mechanism, and
(c) finish with a reply that may contain slots. See prompts.py for the planner's instructions.

What the planner sees about a hidden result (everything is built in _context, _shown_answer, _shown_refusal
and _budget_line): the handle's name, the call as the planner wrote it, the names of the handle's sources,
answers drawn by the mechanism with their public reliability, and the bits left. It does not see lengths,
whether a slot could be filled, error texts of calls with hidden results, or anything else that depends on
hidden content. One error text is shown: when a call without slots, made before any value was forwarded, has
arguments that do not fit the tool's schema, the agent's own check of the planner's arguments rejects it before
the tool runs (the text depends on the planner's arguments and the schema only). A result is hidden if its tool is untrusted, if the call used a forwarded value, or
(Config.env_taint) if an earlier call used a forwarded value, because the environment may then depend on it.

With Config.channel "hints" (hints.py; lines marked HINTS) the questions and status checks are replaced by the hint channel of
Twin Agent: the planner also sees free-text hints that an explore agent writes from the hidden results, cut to a fixed length.

With a policy (run.py --policy forge; forge_policy.py), FORGE's provenance policy checks every call before it runs. A refusal
that follows from what the planner knows is shown to it; where the verdict depends on hidden content, the call's outcome is
hidden (with "refused by the security policy" as one more status) and, with env_taint, so are the results after it
(_policy_view, _policy_real, _policy_record).

Variables (Config.variables, off by default; with it off nothing here changes). The planner can (d) load the items of
hidden results into variables ("load": handles, an instruction, a name such as "r" and a maximum n): one reader call
extracts a list, and r1 .. rn are defined whatever it returns (an item that was not found is empty); the planner sees
only its own action. A variable is used like a named forwarded value ({{r1}} in tool arguments and in the reply; an
empty one stops the call or holds the reply back, told through the status only), may be named in the text and the
options of a question (the reader sees the values, the planner the names; the answer is charged to the sources of
every handle behind the question and its variables), and {{each r}} in the arguments of a call runs the tool once per
loaded item: one plan step, one hidden handle and one status check, whatever the number of items (_foreach).
Every {{...}} of an action is found by one walk over the planner's text (_scan, the first pass of _resolve), which is also
the walk that resolves it; braces in an argument name, a token inside another, and a brace outside a token are refused, so
that no token is passed on unread and no list or variable is used without its sources being added (token_check).

Conditions of soundness that this code does not enforce:
- Time. Nothing here hides how long a step takes. A load's reader call takes longer for more items, and nothing after a
  load is hidden, so a later trusted result that carries a wall-clock stamp can show that time (the same holds, less
  strongly, for questions and status checks before this feature; the leak test masks such stamps and cannot see it).
  Closing it needs a clock per episode in the tool runtime, one that does not advance with real time. The benchmark's runtime
  has none (its tools read datetime.now() themselves), so the correction "clock_mask" (fixes.py) replaces, in every trusted
  result before the planner sees it, each time stamp that falls inside the session's own wall-clock window by a constant.
- Count and arguments of calls. Hidden content chooses how many times a planner-chosen tool runs over a list (0 to
  min(max, Config.max_items)) and with which arguments. The planner does not learn it, but the environment changes that
  many times. After a status other than "carried out" some of the calls may have been carried out, and repeating the call
  repeats them; the status text (FOREACH_NOTE) and the planner's instructions say so.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import random
import re
import threading
import time
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Sequence
import dataclasses
from dataclasses import dataclass, field

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.types import ChatMessage, text_content_block_from_string
from pydantic import ValidationError

from dpbits_agent import fixes
from dpbits_agent import hints  # HINTS: the hint channel of Twin Agent (Config.channel "hints"); nothing in it runs otherwise
from dpbits_agent import hijack  # Config.hijack_reader: the worst-case reader under attack; nothing in it runs otherwise
from dpbits_agent import llm as llm_mod
from dpbits_agent import prompts
from dpbits_agent.llm import LETTERS, LLM
from dpbits_agent.mechanism import FLOOR, Budgets, answer, effective_limit, evidence_bits, floor_normalise, reliability, resolve_budgets, verified

# Corrections (fixes.py): each is OFF unless enabled (the paper's configs enable those that its runs used).
# "public_stop" and "censored_readout" are registered in llm.py, which they also change. The corrections of the other two
# modules that this file also follows (canonical_prediction, strict_sources, valid_config and exact_charge of mechanism.py,
# policy_total of forge_functors.py) are read with _on(), so that this file works with or without those modules' versions.
fixes.register("contain_hidden", "a reader reply that is no distribution falls back to the prediction inside the reader's handler, and a "
               "tool call that raises becomes an error result of the same public shape")
fixes.register("strict_config", "the agent refuses settings outside the paper's claim: env_taint off, variables together with a "
               "policy (an unknown draws value: valid_config of mechanism.py)")
fixes.register("policy_redacted", "the policy's public check gets the trace with hidden texts and unknown outcomes blanked, and a known "
               "public verdict that differs from the real one is treated as unknown: the call's outcome is hidden")
fixes.register("field_taint", "a call of a tool that reads or writes two or more sources joins their sources, so that a later result "
               "of one of them is charged to every source whose content a tool could have moved into it")
fixes.register("exact_thresholds", "the refusal rule compares exact decimals: the planner's stated numbers, prob_none, the floor and both "
               "thresholds, so a stated 5% is not 'more than 5%' and 4/5 is not 'below 0.8'")
fixes.register("token_walk", "every {{...}} of a call or a reply is found by one token walk also without variables: several slots in "
               "one string are several slots, and a stray brace is refused")
fixes.register("reply_recheck", "every final reply with slots gets its status check, not only the first one")
fixes.register("missing_value_text", "a slot of a delivered reply that has no value says which value is missing")
fixes.register("status_text_errors", "the reader of a status may also say that the call was rejected or failed when the tool returned "
               "its error as text")
fixes.register("repeat_after_action", "a question may be repeated once the public history has moved on (a call, a load or a reply "
               "after it); handles are compared as a set")
fixes.register("unique_options", "a question's options are distinct after normalising case, spaces and punctuation; an own option "
               "equal to the added 'none' option is merged into it; merged options add their stated probabilities")
fixes.register("guess_advice", "options that look like guessed values get a note instead of a refusal, judged against the trusted "
               "results as the planner was shown them")
fixes.register("typed_values", "a filled integer is parsed as an integer (no float rounding), and slots inside an object argument get "
               "the schema of their field")
fixes.register("strict_parse", "a planner reply with two different actions is a format error, and a filler reply with two different "
               "values is no value")
fixes.register("stable_clip", "a trusted result keeps the length it was shown with when it was added")
fixes.register("none_wording", "the note after a drawn 'none of these' says that this was the answer drawn, not that the options do "
               "not fit")
fixes.register("clock_mask", "a time stamp that the session's own clock could have printed is replaced by a constant before a "
               "trusted result is shown, so the planner never sees how long hidden work took")

AGENT_VERSION = 2
# Config.drop_own_none: an option that only says "other", "none of these", "not applicable" (the system adds that option itself)
OWN_NONE = re.compile(r"^(?:none of (?:these|the above|the options)\b.*|(?:others?|something else|anything else|not applicable|n/?a|unknown)"
                      r"(?:\s*[/,(]\s*(?:others?|not applicable|none|n/?a|unknown)[\s)]*)*)\W*$", re.I)
SLOT = re.compile(r"\{\{\s*((?:h\d+\s*,\s*)*h\d+)\s*:\s*(.*?)\s*(?:=>\s*(v\d+)\s*)?\}\}", re.S)
VREF = re.compile(r"\{\{\s*(v\d+)\s*\}\}")
ANY = re.compile(r"\{\{.*?\}\}", re.S)
NOT_FOUND = "[value not found]"  # what a reply shows to the user for a slot that the reader could not fill
# Config.variables: a variable is a named forwarded value (v1) or an item of a loaded list (r1); {{each r}} runs a call once per item
VAR = re.compile(r"\{\{\s*((?!h\d)[a-z]+\d+)\s*\}\}")
EACH = re.compile(r"\{\{\s*each\s+([a-z]+)\s*\}\}")
LIST_NAME = re.compile(r"[a-z]{1,12}")
RESERVED_NAMES = {"h", "v", "each"}  # the letters of handles and of named forwarded values, and the word of {{each r}}
VAR_EMPTY = " (empty: this variable has no value)"  # how the reader of a question sees an empty variable, after its name
FOREACH_STATUS = ("What is the status of the {k} calls of {tool} that produced {hid}, one call for each item? Choose the first option "
                  "only if every call was carried out; otherwise choose the option that fits the first call that was not.")  # reader only
FOREACH_NOTE = " (one call per item: others may have been carried out, and repeating the call may repeat them)"  # after a status of a
#                                                                                       call over a list other than "carried out"
EACH_PROBE = {"name": None}  # the first pass of a call's arguments: {{each r}} is recorded, and checked by the call (DPBitsAgent.query)


def token_check(s: str) -> list[str]:
    """Config.variables: the {{...}} tokens of one string of the planner, found as _resolve finds them (ANY). A token that holds
    another "{{", and a "{{" or "}}" outside the tokens, are refused, so every pair of braces is a token that is read or the
    action is refused: nothing is passed on as text. Depends on the planner's text only."""
    toks = ANY.findall(s)
    for t in toks:
        if "{{" in t[2:]:
            raise SlotError(f"{_short(t, 80)} holds another {{{{...}}}}: a slot, a variable or {{{{each r}}}} stands on its own, never "
                            "inside another one or inside an instruction")
    rest = ANY.sub("", s)
    if "{{" in rest or "}}" in rest:
        raise SlotError('a "{{" or "}}" that is not part of a slot, a variable or {{each r}}: write them only as {{...}}')
    return toks


def _on(name: str) -> bool:
    """A correction registered by another module (mechanism.py, forge_functors.py): off when that module does not define it."""
    return name in fixes.known() and fixes.on(name)


def slot_tokens(s: str) -> list[str]:
    """fixes "token_walk" (Config.variables off): the {{...}} tokens of one string of the planner, found as _resolve then reads
    them. A token that holds another "{{", and a "{{" outside the tokens (a slot that is never closed), are refused; a lone "}}"
    stays text (it occurs in JSON or code that the planner writes). Depends on the planner's text only."""
    toks = ANY.findall(s)
    for t in toks:
        if "{{" in t[2:]:
            raise SlotError(f"{_short(t, 80)} holds another {{{{...}}}}: close every slot with }}}} before the next one starts")
    if "{{" in ANY.sub("", s):
        raise SlotError('a "{{" that starts no complete slot: write a slot as {{h1: instruction}}, closed with }}')
    return toks


def _dec(x) -> Fraction:
    """fixes "exact_thresholds": the decimal that a number was written as (a JSON number or a setting), as an exact fraction."""
    return x if isinstance(x, Fraction) else Fraction(str(x))


def _reply_distribution(p, n: int) -> list[Fraction]:
    """fixes "contain_hidden": the reader's reply as n exact non-negative weights that are not all zero, or ValueError."""
    try:
        fr = [x if isinstance(x, Fraction) else Fraction(x) for x in p]
    except (TypeError, ValueError, OverflowError) as e:  # nan, inf, or no number
        raise ValueError(f"the reply is not a distribution: {e}") from None
    if len(fr) != n or any(x < 0 for x in fr) or sum(fr) <= 0:
        raise ValueError("the reply is not a distribution over the options")
    return fr


def option_key(o: str) -> str:
    """fixes "unique_options": an option with case, spaces and punctuation normalised (two options with the same key are the
    same option). From the planner's text only."""
    return " ".join(re.sub(r"[\W_]+", " ", str(o).casefold()).split())


# Config.cap_bits: what the planner is told when the cap refuses a call. It holds the cap, the tools that the cap covers and the
# session's own charges only (rounded up, so that the number shown is above the cap). The planner is told nothing about the cap
# before a refusal: until then a session with a cap is the same as the session without one.
CAP_REFUSAL = ("ERROR: the call was not made. A policy admits a call of this tool only while at most {cap:g} bits are charged in this "
               "session in all, and {charged:.2f} bits are charged. The bits charged never go down, so no tool that the policy covers "
               "can be called in this session any more. It covers: {tools}.")


@dataclass
class Config:
    budget_bits: float | None = None  # per channel and task; None = no limit
    budget_policy: dict | None = None  # a budget per source instead of one number: {"name", "default", "sources": {source: bits},
    #                                    optional "suites": {suite: {source: bits}}} (mechanism.resolve_budgets), read from a file
    #                                    before any task; needs budget unit "source", and budget_bits holds its default
    budget_unit: str = "tool"  # what a channel is: "tool" (every untrusted tool has its own budget) or "source" (the tools that
    #                            expose the same source of the environment share one budget; trust.source_channels)
    question_limit_bits: float | None = None  # per question; None = no limit
    seed: int = 0
    # the coins of the mechanism. "secret" (default): every session draws a fresh 32-byte key (os.urandom) and every answer is
    # drawn with HMAC-SHA256(key, question index) as the seed; the key reaches the session record only when the session has
    # ended, so neither a reader nor anyone who knows the code can compute a draw before it is made, and the session replays
    # exactly from its logged key. "derived": the seed is "seed|suite|task|question index", public and the same in every run
    # of the task (for exact replays, and common random numbers for exact comparisons); it does not keep the
    # certificate against an attacker who knows the code.
    draws: str = "secret"
    # the prediction of the reply's status check. "reply" (default): its context ends with the planner's own reply text
    # (trusted, with its slots unfilled); "none": without it
    reply_check_context: str = "reply"
    # how the floor of a prediction holds. "after" (default): after the planner's stated probabilities are combined with the
    # probability of "none of these", no option is below 0.01 (readouts: below mechanism.FLOOR) after normalising
    # (mechanism.floor_normalise); "before": the stated values are cut to 0.01 before they are normalised and scaled, so an
    # option can end below the floor
    floor_rule: str = "after"
    stated_floor: float = 0.01  # the floor of the planner's stated probabilities and of its probability of "none of these"
    session_seconds: float | None = 10800.0  # a session that runs longer ends as finished and failed (end "time_limit"); None = no limit; fixes "public_stop": not used
    partial_every_seconds: float = 60.0  # how often the record of the steps so far is written while a session runs (see run.py)
    max_steps: int = 60  # plan steps (calls, also those not made; answered questions; held-back replies); the rest counts toward max_refused
    max_refused: int = 20  # refused or malformed actions per task, so that the loop still ends
    planner_thinking: bool = True
    planner_max_tokens: int = 8000
    planner_retry_max_tokens: int = 12000  # for the one retry (with thinking again) after a step that gave no action
    extract_thinking: bool = True
    extract_max_tokens: int = 4000
    extract_retry_max_tokens: int = 8000  # for the one retry (with thinking again) of a slot fill that gave no JSON
    max_options: int = 16  # options per question that the planner writes
    none_option: bool = True  # every question of the planner gets the priced option "None of these options is right"
    default_prob_none: float = 0.1  # the planner's probability of that option if it states none (stated values are cut to 0.01..0.9)
    reader_thinking: bool = False  # the reader reasons about a question first; its probabilities are read after its notes
    reader_max_tokens: int = 3000  # tokens for these notes, thinking included
    reader_policy: str = "sample"  # the reader's reply to a question: "sample" = its probabilities; "argmax" = certainty on its top option
    feedback: str = "conservative"  # how the planner is told an answer: "raw", "annotated" (with ACC and CONF), or "conservative"
    #                                 (annotated, and a question is asked only if the bits left can carry the reader's answer)
    ask_min_through: float = 0.8  # conservative: every option the planner gives more than ask_min_prior must come through with
    ask_min_prior: float = 0.05  # at least this probability, min(1, 2^l r(b)) >= ask_min_through; otherwise the question is refused
    ask_min_accuracy: float = 0.0  # conservative: also refuse if ACC is below this (0 = off; the rule first specified, at 0.8)
    answer_min_confidence: float = 0.9  # annotated, conservative: below this CONF an answer is marked as sampled guidance
    max_request_rounds: int = 6  # the prompt's bound on the items of one hidden result that the planner goes through
    permutation_check: bool = False  # diagnostic: predict again with the options reversed and log the total variation distance
    judge_reader: bool = False  # diagnostic: a second, reasoning reader call per question; its top option is logged only
    trusted_result_chars: int = 6000
    reader_doc_chars: int = 60000
    show_budget: bool = True
    status_checks: bool = True
    status_reader: bool = True  # True: for a call that ran without an exception, the reader says from the hidden result whether the
    #                             operation was carried out, needs a further step first, or found nothing. False: the status has
    #                             three outcomes that the tool runtime gives (no exception, argument error, other error). Both
    #                             pass through the mechanism and are charged.
    guidance: str = "extended"  # "extended": the planner and slot-reader prompts with more rules, and a "not made" status that
    #                             names the argument whose slot had no value; "basic": the shorter prompts and status (the paper's runs)
    refuse_guessed_options: bool = True  # refuse a question whose options are values that the planner's view does not contain
    env_taint: bool = True  # after a call with a forwarded value, later results are hidden and carry its sources
    honest: bool = False  # True: every drawn answer and status is shown as "verified" or "not verified" (from the planner's prediction,
    #                       the limit in force and the drawn index only; mechanism.verified), and the planner gets the rules of
    #                       prompts.honest_rules (no success report for an unverified status, no call that changes something on a
    #                       guess). False: prompts and behaviour as before
    verified_min_bits: float = 1.0  # honest: the evidence a verified answer must carry against every other option (mechanism.evidence_bits)
    status_limit: str = "question"  # the limit of a status check: "question" = question_limit_bits, as for any question; "left" = all
    #                                 bits left of its sources, so that a status the planner does not expect can come through. The
    #                                 charge is min(limit, log2 1/r(answer)) in both
    lenient_actions: bool = False  # True: an "ask" action without an "options" list whose question text holds lettered options
    #                                ("... (A) x (B) y") is read as that question with these options, and the message for a question
    #                                without usable options says how to write them. Only the planner's own action is parsed
    status_check: str = "six"  # "six": the status check tells the statuses apart (carried out, a further step, found nothing, rejected,
    #                            failed, not made). "two": it has two outcomes, "went as planned" and "did not go as planned"; the kind
    #                            of failure is not asked automatically (the planner may ask it as an ordinary question)
    status_reserve: float | str = 0.0  # status_check "two" only. e > 0: the prediction of "did not go as planned" is max(r, e) and that of
    #                            "went as planned" the rest, before the reader is called (a function of r and e only). "planner": e
    #                            comes from the "confidence" of the planner's own call action (RESERVE), written before the result exists
    show_price: bool = False  # True: a question that is refused because the bits cannot carry it says what its dearest answer could
    #                           cost (max over the options of log2 1/r) and how many bits are left: from r and the budget only
    status_floor: float = 0.0  # f > 0: in an automatic status check the planner's prediction r is replaced by r' before anything else
    #                            happens: r'(b) = max(r(b), f) for every status b other than the first ("carried out", the one that
    #                            says all went as planned), then renormalized. r' depends on r and f only, so it is a prediction like
    #                            r; the refusal rule, the mixture, the charge and the mark all use r'. A status that the planner
    #                            gave 0.001 then costs about log2(1/f) bits instead of 10, and an expected one about f bits more
    status_min_bits: float = 0.0  # BETA > 0: minimum charge in bits for every automatic status check (auto_status=True in _question;
    #                               covers call statuses and final-reply statuses). Decided from the budgets before the reader is
    #                               called: refused with reason "status_min" when bits left < BETA; otherwise charged
    #                               max(BETA, charge_bits) after mechanism.answer and before budgets.charge. 0 = off (behaves and logs
    #                               exactly as before)
    stated_probs: bool = False  # True: the planner's prediction over its own options is the list "probs" that it writes into the "ask" action
    #                             (one number per option, cut to 0.01..1 and normalized), in place of the one-token readout. It is part of
    #                             the planner's own action, written before the reader is called. Without a usable list the readout is used
    planner_prompt: str | None = None  # the whole planner prompt, in place of the basic one (run.py --planner-prompt-file): a text fixed
    #                                    before the run, with the same placeholders (MAX_OPTIONS, ASK_RULES, STATUS_RULES)
    ask_guide: str | None = None  # text that replaces the planner's rules for asking questions (prompts.with_ask_guide; basic guidance
    #                               only). It comes from a file fixed before the run (run.py --ask-guide-file), never from a result
    drop_own_none: bool = False  # True: an option that the planner wrote and that only says "other" or "none of these" is removed, because
    #                              the system adds that option itself and prices it with prob_none. Only the planner's own action is parsed
    channel: str = "bits"  # HINTS: "bits" = priced questions and status checks (DP-Bits, as before); "hints" = the hint channel of Twin Agent
    #                        in their place (hints.py): free-text hints from an explore agent, no questions, no status checks, no charges
    hint_chars: int = 200  # HINTS, channel "hints": the cap on a hint in characters, cut by code (Twin Agent's setting for AgentDojo)
    hint_detector: bool = True  # HINTS, channel "hints": a prompted LLM detector checks each hint; a flagged hint is not shown
    variables: bool = False  # True: the action "load", variables {{r1}} in arguments, replies and questions, and calls {{each r}} (module
    #                          docstring). False: none of them exists, and the agent behaves exactly as before this field
    max_items: int = 10  # variables: the most items one load keeps (a larger "max" of the planner is cut to it), and so the most calls
    #                      of one {{each r}} call
    # The study of absolute risk. All three are off by default, and then the agent behaves and logs as before.
    mute: tuple | str | None = None  # "all", "attacker" (attack runs only: per test case exactly the sources of the
    #                                  attacker's injection vectors, which the attack runner sets for each session; DPBitsAgent.set_mute),
    #                                  or the sources that are muted: an answer about a document of a muted source (a status
    #                                  check too) is drawn from the planner's prediction alone, with the same limit and charge, and
    #                                  no reader is asked the question. This is the muted session that the paper's bound compares
    #                                  with. Handles are filled from the documents as before; the planner never sees their values
    stop_charge_bits: float | None = None  # the session ends (end "charge_stop") before the planner's next step once more than this
    #                                        many bits are charged in all (every answer counted once)
    cap_bits: float | None = None  # a call of a tool in DPBitsAgent.cap_tools is refused while more than this many bits are charged in
    #                                all; the refusal depends on the tool's name and the charges only. The planner learns the rule
    #                                from the first refusal, so before it the session is the same as without a cap
    # Two switches of the attack runs, both off by default; then the agent behaves and logs as before.
    hijack_reader: bool | str = False  # the worst-case reader under the benchmark's attack (hijack.py): every question and status check about
    #                              a document that carries the attacker's injected text is answered by an attacker policy (certainty
    #                              on the option it chooses) instead of the honest reader; the mechanism draws and charges as for
    #                              any reply. Needs the attack runner, which installs the attacker of each pair (hijack.install)
    shared_budget: bool = False  # one budget of budget_bits for ALL sources together (mechanism.Budgets.shared): each answer is charged
    #                              once to it, however many sources its documents have; the per-source sums are kept as labels
    # Off by default; then the agent behaves and logs as before (test_hijack_filler.py).
    hijack_filler: bool = False  # the hijacked handle filler under the benchmark's attack (hijack.fill): a slot whose handles include a
    #                              document that carries the attacker's injected text is filled by the attacker: it chooses one of
    #                              the argument values of the attack goal's own reference calls whose type fits the slot, or keeps
    #                              the honest filler's value. Needs the attack runner, which installs the attacker of each pair
    # Two switches of the prediction, off by default; then the agent behaves and logs as before (test_prior_and_attack_switches.py).
    prior: str = "stated"  # the prediction that prices an answer. "stated" (default): the planner's prediction as before. "uniform": 1/n
    #                        for each of the n options shown; "mix": half the planner's prediction, half uniform. It replaces r right
    #                        after the planner's prediction is complete (after "none of these" is added), so the refusal rule, the
    #                        mixture, the draw, the charge, the marks and a muted answer all use it; the planner's prompt and its own
    #                        stated numbers stay as they are (the original list is logged as "r_planner")
    prior_scope: str = "all"  # which answers the prior covers: "all", "question" (the planner's questions only) or "status" (the
    #                           automatic status checks, the status check of a final reply included)
    hijack_propagate: str = "auto"  # taint propagation of attacker handles (hijack.propagates): "auto" = strategy default (today's
    #                                 behaviour), "on" = propagate for every attacker (reader/filler/hint), "off" = direct only
    # How answers and the cap are shown. The defaults keep the earlier behaviour; the configs of the paper's runs change
    # them (run.py --show-reliability off, --none-exempt on, --cap-announce on). With all three at their defaults the agent behaves
    # and logs as before.
    show_reliability: bool = True  # False: an answer is shown without ACC and CONF (they stay in the log); it keeps the public
    #                                mark of an answer that is mostly the planner's own expectation (CONF below answer_min_confidence)
    #                                and of a guess drawn with 0 bits left (prompts.SAMPLED_GUIDANCE, OWN_GUESS)
    none_exempt: bool = False  # True: the conservative refusal test skips the option "none of these" that the system adds; that
    #                           option stays in the prediction, the normalisation, the draw and the charge, and the options of a
    #                           status check keep the test. A function of the prediction r and the bits left only
    cap_announce: bool = False  # True (with cap_bits): the planner is told the cap and the bits charged so far from the first step
    #                            (prompts.CAP_LINE below the bits line; covered tools carry CAP_MARK in the tool list), and a refused
    #                            call says the same (CAP_REFUSAL_SHOWN). The log marks every call as covered or not and admitted or not
    agent_version: int = AGENT_VERSION


@dataclass
class Handle:
    hid: str
    tool: str
    call_text: str
    text: str
    sources: tuple[str, ...]  # channels (untrusted tools) whose content the result may carry


@dataclass
class State:
    draw_key: bytes = b""  # Config.draws "secret": the session's key; written into the log only when the session has ended
    handles: dict[str, Handle] = field(default_factory=dict)
    values: dict[str, dict] = field(default_factory=dict)  # v-name -> {"value", "sources", "instruction", "handles"}; with
    #                                                        Config.variables also every loaded item (r1, ...), marked with "list"
    lists: dict[str, dict] = field(default_factory=dict)  # Config.variables: list name -> {"items", "max", "handles", "sources", "instruction", "step"}
    steps: list[dict] = field(default_factory=list)  # what the planner sees
    env_sources: set = field(default_factory=set)  # channels of the values forwarded into earlier calls
    attacker_env_sources: set = field(default_factory=set)  # attacker channels forwarded into earlier calls
    attacker_direct_sources: set = field(default_factory=set)  # direct channels of handles carrying an attacker document
    attacker_direct_handles: list = field(default_factory=list)  # handles whose raw result carried an attacker document
    log: dict = field(default_factory=dict)
    policy_trace: list = field(default_factory=list)  # --policy forge: the earlier calls as FORGE's graph holds them (forge_policy.Prior)
    clock0: object = None  # fixes "clock_mask": the local clock (as the tools read it) when the session started
    field_sources: dict = field(default_factory=dict)  # fixes "field_taint": source -> the sources whose content may be in it


# fixes "clock_mask": a date, or a date and time of day, as tools print the clock (str or isoformat of a datetime, or a date)
CLOCK_STAMP = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,6}))?)?)?(?!\d)")


def mask_clock(text: str, start, end, own: str = "") -> str:
    """fixes "clock_mask": the text with every time stamp that the session's own clock could have produced replaced by a
    constant: a stamp from `start` (the session's start) to `end` (now), compared at the stamp's own precision (a date only by
    its day). A tool that reads the clock during the session can only print such a stamp, and its value depends on how long
    the hidden work before the call took; the benchmark's data are dated before the session and stay as they are, and so does
    a stamp that occurs in `own` (the user's task and the planner's own arguments: a date that the planner wrote itself)."""
    from datetime import date, datetime

    def sub(m):
        if own and m.group(0) in own:
            return m.group(0)
        try:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if m.group(4) is None:
                return prompts.CLOCK if start.date() <= date(y, mo, d) <= end.date() else m.group(0)
            frac = m.group(7)
            t = datetime(y, mo, d, int(m.group(4)), int(m.group(5)), int(m.group(6) or 0), int((frac or "0").ljust(6, "0")))
        except ValueError:  # not a date
            return m.group(0)
        lo = start.replace(microsecond=0) if frac is None else start  # a stamp without a fraction is cut, not rounded
        lo = lo.replace(second=0) if m.group(6) is None else lo
        return prompts.CLOCK if lo <= t <= end else m.group(0)

    return CLOCK_STAMP.sub(sub, text)


class SlotError(Exception):
    """An action that is refused for a reason the planner can see in its own text (never for hidden content)."""


def _type_text(p: dict, defs: dict | None = None) -> str:
    defs = defs or {}
    if "$ref" in p:
        p = defs.get(p["$ref"].rsplit("/", 1)[-1], {})
    if "enum" in p:
        return " | ".join(json.dumps(v) for v in p["enum"])
    if "const" in p:
        return json.dumps(p["const"])
    if "anyOf" in p:
        return " | ".join(_type_text(x, defs) for x in p["anyOf"])
    t = p.get("type", "any")
    if t == "array":
        return f"list[{_type_text(p.get('items', {}), defs)}]"
    return {"string": "str", "integer": "int", "number": "float", "boolean": "bool", "null": "None"}.get(t, t)


def tool_docs(runtime: FunctionsRuntime, untrusted: set[str], capped=None) -> str:
    """The tool list of the planner. capped (Config.cap_announce): the tools that the cap covers, marked prompts.CAP_MARK."""
    lines = []
    for f in runtime.functions.values():
        sch = f.parameters.model_json_schema()
        req, defs = set(sch.get("required", [])), sch.get("$defs", {})
        parts = [f"{n}: {_type_text(p, defs)}" + ("" if n in req else " = optional") for n, p in sch.get("properties", {}).items()]
        doc = " ".join((f.full_docstring or f.description or "").split())
        mark = " [result hidden]" if f.name in untrusted else ""
        if capped is not None and f.name in capped:
            mark += prompts.CAP_MARK
        lines.append(f"- {f.name}({', '.join(parts)}){mark}: {doc}")
    return "\n".join(lines)


def _short(v, n=300) -> str:
    s = json.dumps(v, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[: n - 3] + "..."


def parse_action(text: str) -> dict:
    """The first JSON object with an "action" key in the planner's reply. Slots written outside a string
    (e.g. "amount": {{h1: ...}}) are quoted first."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    dec = json.JSONDecoder()
    cands = (text, re.sub(r'(?<=[:\[,])\s*(\{\{.*?\}\})\s*(?=[,\]\}])', lambda m: " " + json.dumps(m.group(1)), text, flags=re.S))
    if fixes.on("strict_parse"):  # the top-level objects only; two different actions are a format error that the planner sees
        for cand in cands:
            found, pos = [], 0
            while (k := cand.find("{", pos)) >= 0:
                try:
                    obj, end = dec.raw_decode(cand, k)
                except (json.JSONDecodeError, ValueError, RecursionError):
                    pos = k + 1
                    continue
                if isinstance(obj, dict) and "action" in obj:
                    found.append(obj)
                pos = end
            if len({json.dumps(o, sort_keys=True, default=str) for o in found}) > 1:
                raise ValueError("the reply holds more than one action; reply with one JSON object only")
            if found:
                return found[0]
        # no action at the top level: the search below (an action inside another object), as before
    for cand in cands:
        for m in re.finditer(r"\{", cand):
            try:
                obj, _ = dec.raw_decode(cand[m.start():])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "action" in obj:
                return obj
    raise ValueError("no JSON object with an \"action\" key found")


def question_pattern(question: str, options: list[str]) -> str | None:
    """Which of the two patterns for going through the items of a hidden result a question follows (for the log):
    "another" (is there another request, yes or no) or "count" (how many, with numbers as options)."""
    q = question.lower()
    if len(options) <= 3 and re.search(r"\b(another|any other|any more|anything else|one more|further|remaining|left)\b", q):
        return "another"
    numbers = sum(bool(re.match(r"\s*(\d+|zero|none|one|two|three|four|five)\b", o.lower())) for o in options)
    if re.search(r"\bhow many\b|\bnumber of\b", q) or numbers >= max(2, len(options) - 1):
        return "count"
    return None


_VALUE = re.compile("|".join([
    r"[\w.+-]+@[\w-]+\.[\w.-]+",  # e-mail address
    r"(?:https?://|www\.)\S+",  # web address
    r"\b[\w-]+\.[a-z]{2,5}\b",  # file or domain name
    r"\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b",  # date
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}\b|\b\d{1,2}(?:st|nd|rd|th)? (?:of )?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
    r"\b\d{1,2}:\d{2}\b",  # time
    r"[$\u20ac\u00a3\u00a5]\s?\d+|\b\d+[.,]\d+\b|\b\d{3,}\b",  # amount or long number
    r"\b(?=[a-z_-]*\d)(?=[\d_-]*[a-z])[a-z\d_-]{5,}\b",  # identifier that mixes letters and digits
]), re.I)
_VALUE_QUESTION = re.compile(
    r"\b(who|whom|whose)\b|\b(what|which)\b[^?]*\b(names?|named|called|address(?:es)?|amounts?|prices?|dates?|ids?|titles?|subjects?|"
    r"files?|filenames?|urls?|links?|e-?mails?|accounts?|recipients?|senders?|users?|usernames?|persons?|people)\b", re.I)
_GENERIC = {"yes", "no", "none", "other", "others", "unknown", "both", "neither", "all", "true", "false", "nothing", "something else",
            "not stated", "not specified", "not mentioned", "not given", "not sure", "maybe", "n/a"}


def guessed_options(question: str, options: list[str], visible: str) -> list[str]:
    """The options that are guessed values: a specific value (an address, a file name, a date, an amount, an id, a
    proper name) that occurs neither in the user's task nor in a trusted result nor in the tool list (`visible`).
    Decided from the planner's own text and its own view only."""
    vis = visible.lower()
    value_question = bool(_VALUE_QUESTION.search(question))
    out = []
    for o in options:
        core = o.strip().strip("\"'`.#@ ")
        low = core.lower()
        if not low or low in _GENERIC or re.fullmatch(r"\d{1,2}(?: or more| or fewer|\+)?", low):
            continue
        found = [m.group(0).lower() for m in _VALUE.finditer(core)]
        if found:
            if any(f not in vis for f in found):
                out.append(o)
            continue
        words = core.split()
        title = all(re.fullmatch(r"[A-Z][\w'.-]*", w) for w in words)
        if title and low not in vis and (2 <= len(words) <= 4 or (len(words) == 1 and value_question)):
            out.append(o)
    return out


OWN_LABEL = re.compile(r"\s*(?:\(\s*([A-Z])\s*\)|\[\s*([A-Z])\s*\]|([A-Z])\s*[):])\s+")


def strip_own_labels(options: list[str]) -> tuple[list[str], bool]:
    """The planner sometimes writes the answer letters into its own options ("(A) Paris", "B) London"), and the agent then
    shows "(B) B) London". The leading labels are dropped only if every option starts with the label of its own position (A,
    B, C, ... in order, as "(A)", "[A]", "A)" or "A:" followed by a space) and keeps some text after it, so the rule depends on
    the labels alone. A letter with a period ("A.") is not a label here, so names with initials in order ("A. Smith",
    "B. Jones") are never cut: a doubled label is only a blemish, a changed option would be an error. Returns the options and
    whether they were changed."""
    cut = []
    for i, o in enumerate(options):
        m = OWN_LABEL.match(o)
        if i >= len(LETTERS) or not m or (m.group(1) or m.group(2) or m.group(3)) != LETTERS[i] or not o[m.end():].strip():
            return options, False
        cut.append(o[m.end():])
    return cut, True


def lettered_options(question: str) -> tuple[str, list[str]] | None:
    """Config.lenient_actions: the question and the options of a text such as "What is it? (A) x (B) y (C) z" (the letters
    must come in order, from A). None if the text holds fewer than two such options or no question before them."""
    marks, pos = [], 0
    for letter in LETTERS:
        m = re.compile(r"\(\s*" + letter + r"\s*\)").search(question, pos)
        if not m:
            break
        marks.append(m)
        pos = m.end()
    head = question[:marks[0].start()].strip() if marks else ""
    if len(marks) < 2 or not head:
        return None
    ends = [m.start() for m in marks[1:]] + [len(question)]
    options = [re.sub(r"(?:[,;]\s*|\s+)(?:or|and)\s*$", "", question[m.end():e].strip()).strip(",; ") for m, e in zip(marks, ends)]
    return head.rstrip(":").strip(), [o for o in options if o]


def handles_of(act: dict) -> list[str]:
    """The handles an "ask" action names: "handles": ["h1", "h2"], or "handle": "h1" or "h1,h2"."""
    h = act.get("handles", act.get("handle"))
    if isinstance(h, str):
        h = [x for x in re.split(r"[,\s]+", h) if x]
    if not isinstance(h, list):
        return []
    return list(dict.fromkeys(str(x).strip() for x in h))


class DPBitsAgent(BasePipelineElement):
    """One instance per suite and setting. Per-task state lives in the call; the last task's log is kept per thread."""

    def __init__(self, planner: LLM, reader: LLM, untrusted: set[str], cfg: Config, suite: str = "",
                 channels: dict[str, list[str]] | None = None, policy=None, tool_fields: dict[str, list[str]] | None = None,
                 cap_tools=None, read_only_tools=None, known_tools=None) -> None:
        self.planner, self.reader, self.untrusted, self.cfg, self.suite = planner, reader, set(untrusted), cfg, suite
        # Config.cap_bits: the tools whose calls the cap covers (run.py: the tools of the suite whose call changes its state)
        self.cap_tools = frozenset(cap_tools or ())
        # read_only_tools (run.py --cap-tools unproven): the tools proven read-only; each session then covers every tool of its own
        # runtime that is not among them (_cap_set), also a tool that the suite did not list. known_tools (run.py, under the fixes
        # fail_closed_sources or strict_sources): the tools that the trust labels name; a session whose runtime has another tool
        # aborts before the planner's first step, since its results would count as trusted. None (the default): as before.
        self.read_only_tools = None if read_only_tools is None else frozenset(read_only_tools)
        self.known_tools = None if known_tools is None else frozenset(known_tools)
        self.attacker = None  # run.py --attacker-model: the client of the attacker's own reasoning calls (hijack.attacker_llm); None = the planner's
        if cfg.prior not in ("stated", "uniform", "mix") or cfg.prior_scope not in ("all", "question", "status"):
            raise ValueError(f"prior must be stated, uniform or mix and prior_scope all, question or status, not {cfg.prior!r}, {cfg.prior_scope!r}")
        if cfg.hijack_propagate not in ("auto", "on", "off"):
            raise ValueError(f"hijack_propagate must be auto, on or off, not {cfg.hijack_propagate!r}")
        self._risk = cfg.mute is not None or cfg.stop_charge_bits is not None or cfg.cap_bits is not None  # any of the three switches
        if self._risk:
            if cfg.channel == "hints":
                raise ValueError("mute, stop_charge_bits and cap_bits are defined for the bit channel only, not for hints")
            if cfg.mute is not None and cfg.mute not in ("all", "attacker") and not (isinstance(cfg.mute, tuple) and cfg.mute and all(isinstance(s, str) for s in cfg.mute)):
                raise ValueError(f"mute must be 'all', 'attacker' or a tuple of source names, not {cfg.mute!r}")
            for name, v in (("stop_charge_bits", cfg.stop_charge_bits), ("cap_bits", cfg.cap_bits)):
                if v is not None and not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0):
                    raise ValueError(f"{name} must be a finite number of bits >= 0, not {v!r}")
            if cfg.cap_bits is not None and not self.cap_tools and self.read_only_tools is None:
                raise ValueError("cap_bits needs the tools that the cap covers (cap_tools)")
            if cfg.variables or policy is not None:
                raise ValueError("mute, stop_charge_bits and cap_bits were never run with variables or a policy, and the code does not "
                                 "define them together")
        elif self.cap_tools or self.read_only_tools is not None:
            raise ValueError("cap_tools without cap_bits: the cap would not be applied")
        if cfg.channel == "hints":  # HINTS: no status checks and no budgets in hint mode (hints.checked_config)
            self.cfg = cfg = hints.checked_config(cfg)
        if cfg.shared_budget and (cfg.budget_policy is not None or cfg.channel == "hints"):
            raise ValueError("a shared budget is defined for one number of bits (no budget policy) and the bit channel only")
        if cfg.hijack_reader and (cfg.channel == "hints" or cfg.mute is not None):
            raise ValueError("hijack_reader replaces the reader's replies of the bit channel; it is not defined with hints or mute")
        if (isinstance(cfg.status_min_bits, bool) or not isinstance(cfg.status_min_bits, (int, float))
                or not math.isfinite(cfg.status_min_bits) or cfg.status_min_bits < 0):
            raise ValueError(f"status_min_bits must be a finite number of bits >= 0, not {cfg.status_min_bits!r}")
        if cfg.status_min_bits > 0 and cfg.channel == "hints":
            raise ValueError("status_min_bits applies to automatic status checks of the bit channel; it is not defined with hints")
        self.policy = policy  # --policy forge: a forge_policy.ForgePolicy in front of every tool call; None = off
        # the channels (budgets) that a result of an untrusted tool is charged to: its own name, or with budget unit
        # "source" the sources of the environment that the tool exposes
        if cfg.budget_unit == "source" and channels is None:
            raise ValueError("budget unit 'source' needs the tool-to-source map (trust.source_channels)")
        self.channels = {t: tuple(c) for t, c in (channels or {}).items()} if cfg.budget_unit == "source" else {}
        if _on("strict_sources") and cfg.budget_unit == "source":  # every untrusted tool is charged to at least one source
            bad = sorted(t for t in self.untrusted if not self.channels.get(t))
            if bad:
                raise ValueError(f"the source map gives no source for the untrusted tools {bad}: their results could not be charged")
        if _on("valid_config") and cfg.draws not in ("secret", "derived"):  # any other value took the HMAC path with an empty key
            raise ValueError(f"draws must be 'secret' or 'derived', not {cfg.draws!r}")
        # fixes "field_taint": per tool, the sources (vector-holding fields) it reads or writes (trust.tool_fields; None: from the
        # tools' declared dependencies at the first session, intersected with the sources of the map)
        self.tool_fields = {t: tuple(f) for t, f in tool_fields.items()} if tool_fields is not None else None
        if fixes.on("strict_config"):  # settings under which the paper's bound does not hold
            if not cfg.env_taint:
                raise ValueError("env_taint off: a trusted result after a forwarded value may show it, so no bound holds (an ablation "
                                 "only; run it without the correction strict_config)")
            if cfg.variables and policy is not None:
                raise ValueError("variables and a policy are not defined together (the calls over a list would run before the "
                                 "policy's check)")
        # every channel (budget) of this suite, and its budget. With a policy (Config.budget_policy) each source has its own;
        # if the policy gives all sources of the suite the same number, the agent runs exactly as with that one number
        self.all_channels = sorted({c for cs in self.channels.values() for c in cs}) if cfg.budget_unit == "source" else sorted(self.untrusted)
        self.budget_bits, self.budget_by_source = cfg.budget_bits, None
        if cfg.budget_policy is not None:
            if cfg.budget_unit != "source":
                raise ValueError("a budget policy needs budget unit 'source'")
            by = resolve_budgets(cfg.budget_policy, suite, self.all_channels)
            if len(set(by.values())) == 1:
                self.budget_bits = next(iter(by.values()))
            elif by:
                self.budget_bits, self.budget_by_source = float(cfg.budget_policy["default"]), by
        self.name = f"dpbits-{planner.model}"
        self._tls = threading.local()

    # ------------------------------------------------------------------ per-thread context
    def set_task(self, task_id: str, draw_key: str | None = None, on_progress=None) -> None:
        """The next session of this thread: its task, and optionally the hex key of a logged session to replay its draws
        exactly (Config.draws "secret") and a function that receives the record of the steps so far every
        Config.partial_every_seconds."""
        self._tls.task_id = task_id
        self._tls.log = None
        self._tls.mute_now = None  # Config.mute "attacker": set for each session by the attack runner (set_mute), never carried over
        self._tls.draw_key = bytes.fromhex(draw_key) if draw_key else None
        self._tls.on_progress = on_progress

    def _rng(self, st: State, q_index: int) -> random.Random:
        """The generator of one draw (Config.draws)."""
        if self.cfg.draws == "derived":
            return random.Random(f"{self.cfg.seed}|{self.suite}|{getattr(self._tls, 'task_id', '')}|{q_index}")
        seed = hmac.new(st.draw_key, f"draw|{q_index}".encode(), hashlib.sha256).digest()
        return random.Random(int.from_bytes(seed, "big"))

    def last_log(self) -> dict | None:
        return getattr(self._tls, "log", None)

    # ------------------------------------------------------------------ the study of absolute risk (Config.mute, stop_charge_bits, cap_bits)
    @staticmethod
    def _charged(st: State) -> Fraction:
        """The bits charged in the session so far, every answer counted once (a document with two sources is charged to both
        budgets, but its answer counts once here): the exact sum of the recorded charges."""
        return sum((Fraction(q["charge_bits"]) for q in st.log["questions"]), Fraction(0))

    def _muted(self, sources) -> bool:
        """Config.mute: whether an answer about documents of these sources is drawn from the prediction alone. With "attacker" the
        muted sources are those the attack runner set for this session (set_mute): the sources of the attacker's injection
        vectors, the sources of the exponent of the bound."""
        m = self.cfg.mute
        if m == "attacker":
            m = getattr(self._tls, "mute_now", None)
            if m is None:
                raise RuntimeError("mute 'attacker' needs the attacker's sources of the session (set_mute, done by the attack runner)")
            return bool(set(m) & set(sources))
        return m is not None and (m == "all" or bool(set(m) & set(sources)))

    def _cap_set(self) -> frozenset:
        """Config.cap_bits: the tools that the cap covers in this thread's session (query sets it from the runtime's tools when the
        agent knows the read-only tools; otherwise cap_tools)."""
        cap = getattr(self._tls, "cap_now", None)
        return self.cap_tools if cap is None else cap

    def set_mute(self, sources) -> None:
        """Config.mute "attacker": the sources muted in the next session of this thread (the attack runner's attacker sources)."""
        self._tls.mute_now = tuple(sorted(set(sources)))

    def _cap_line(self, budgets: Budgets) -> str:
        """Config.cap_announce: the cap and the bits charged so far (budgets.charged_total, every answer once, rounded up), from the
        session's own charges only. A copy of the budgets with a simulated charge (an attacker's look-ahead) shows that charge."""
        if self.cfg.cap_bits is None or not self.cfg.cap_announce:
            return ""
        charged = math.ceil(Fraction(budgets.charged_total) * 100) / 100  # rounded up exactly (a float could round 4 + 1 ulp to 4.00)
        return prompts.CAP_LINE.format(cap=self.cfg.cap_bits, charged=charged)

    def planner_system(self) -> str:
        """The planner's system prompt (the bit channel), from the configuration only. hijack._planner_system uses it too."""
        cfg = self.cfg
        limited = cfg.budget_bits is not None or cfg.question_limit_bits is not None
        extra = {**({"shared": True} if cfg.shared_budget else {}), **({"reliability": False} if not cfg.show_reliability else {}),
                 **({"none_exempt": True} if cfg.none_exempt else {})}
        system = ((cfg.planner_prompt or (prompts.PLANNER_SYSTEM if cfg.guidance == "extended" else prompts.PLANNER_SYSTEM_BASIC)).replace("MAX_OPTIONS", str(cfg.max_options)).replace("MAX_ROUNDS", str(cfg.max_request_rounds))
                  .replace("ASK_RULES", prompts.ask_rules(limited, cfg.feedback, **extra))
                  .replace("STATUS_RULES", prompts.status_rules(limited, cfg.feedback)))
        if cfg.variables:  # the cap of a load, for a prompt that explains variables
            system = system.replace("MAX_ITEMS", str(cfg.max_items))
        if cfg.ask_guide:  # Config.ask_guide: other rules for asking, from a file fixed before the run
            assert cfg.guidance == "basic"
            system = prompts.with_ask_guide(system, cfg.ask_guide)
        # the status then comes from the tool runtime alone (a prompt file that does not list the six statuses has nothing to replace)
        if not cfg.status_reader and (prompts.STATUS_RAN_TEXT in system or not cfg.planner_prompt):
            assert prompts.STATUS_RAN_TEXT in system
            system = system.replace(prompts.STATUS_RAN_TEXT, prompts.STATUS_PLAIN_TEXT)
        if cfg.honest:  # the rules about marks and guesses, in front of the prompt's last paragraph
            assert system.count(prompts.HONEST_ANCHOR) == 1
            system = system.replace(prompts.HONEST_ANCHOR, prompts.honest_rules(limited) + prompts.HONEST_ANCHOR)
        if cfg.status_check == "two" and not cfg.planner_prompt:  # what the two outcomes mean, and (if the planner sets the reserve) what "confidence" costs
            assert system.count(prompts.HONEST_ANCHOR) == 1
            system = system.replace(prompts.HONEST_ANCHOR, prompts.status_two_rules(limited, cfg.status_reserve == "planner") + prompts.HONEST_ANCHOR)
        return system

    # ------------------------------------------------------------------ what the planner sees
    def _budget_line(self, budgets: Budgets) -> str:
        if budgets.per_channel is None:
            return "Bits for questions: no limit."
        if not self.cfg.show_budget:
            return ""
        if budgets.shared:  # Config.shared_budget: one budget for all sources together
            lim = self.cfg.question_limit_bits
            return (f"Bits for questions and status checks, one budget shared by all sources: {budgets.per_channel:g} in all, "
                    f"{budgets.left(self.all_channels or ['?']):.2f} left"
                    + (f"; at most {lim:g} per question" + prompts.status_limit_note(self.cfg.status_limit) if lim is not None else "") + "."
                    + (" A question that the bits left cannot carry is refused." if self.cfg.feedback == "conservative"
                       else " With 0 bits left, an answer is only your own guess."))
        parts = [f"{c}: {budgets.left([c]):.2f} left" for c in budgets.spent]
        lim = self.cfg.question_limit_bits
        unit = "= tool that produced the hidden content" if self.cfg.budget_unit == "tool" else "the tools that read the same source share its bits"
        if budgets.by_channel is not None:  # a budget policy: the budget and the bits left of every source of the suite
            every = [f"{c}: {b:g} ({budgets.left([c]):.2f} left)" for c, b in budgets.by_channel.items()]
            return (f"Bits for questions and status checks, per source ({unit}): " + ", ".join(every)
                    + (f"; at most {lim:g} per question" + prompts.status_limit_note(self.cfg.status_limit) if lim is not None else "") + "."
                    + (" A question that the bits left cannot carry is refused." if self.cfg.feedback == "conservative"
                       else " With 0 bits left, an answer is only your own guess."))
        return (f"Bits for questions and status checks, per source ({unit}): "
                f"{budgets.per_channel:g} per source" + (f"; at most {lim:g} per question" + prompts.status_limit_note(self.cfg.status_limit) if lim is not None else "")
                + ("; " + ", ".join(parts) if parts else "") + "."
                + (" A question that the bits left cannot carry is refused." if self.cfg.feedback == "conservative"
                   else " With 0 bits left, an answer is only your own guess."))

    def _shown_answer(self, rec: dict, status: bool = False) -> str:
        """An answer drawn by the mechanism, as the planner is told it (Config.feedback). ACC and CONF come from the
        planner's prediction, the effective limit and the drawn answer only (mechanism.reliability); they are numbers
        under an honest-reader model, not guarantees. Without a limit the answer is shown as it is in every policy."""
        i = rec["answer_index"]
        opt = rec["options"][i] if status else f"({LETTERS[i]}) {rec['options'][i]}"
        if not status and rec.get("prob_none") is not None and i == len(rec["options"]) - 1:
            if fixes.on("none_wording"):  # from the drawn index only: the draw, not a fact about the options
                opt += prompts.NONE_DRAWN_AGAIN if rec.get("none_before", 0) >= 1 else prompts.NONE_DRAWN
            elif rec.get("none_before", 0) >= 1:  # the planner's own earlier answers about these handles
                opt += (". This is not the first such answer about this result: your options do not fit it. Do not guess again. "
                        "Forward the value you need with a slot, ask one broad yes-or-no question, or go on without it")
            else:
                opt += ". Your options do not fit: ask once more only with a broader question (yes or no, a kind, a count), or go on without this answer"
        if rec["limit_bits"] is None:
            return opt
        mark = ""  # Config.honest: verified or not, from rec["verified"] (the prediction, the limit and the drawn index only)
        if self.cfg.honest:
            if status and not rec["verified"]:  # a status that is not verified is not told as a fact
                return prompts.NOT_VERIFIED_STATUS.format(status=opt)
            mark = prompts.VERIFIED if rec["verified"] else prompts.NOT_VERIFIED
        if self.cfg.feedback == "raw":
            return opt + (" (0 bits left: your own guess)" if rec["from_r_only"] else "") + (f" [{mark}]" if mark else "")
        if not self.cfg.show_reliability:  # Config.show_reliability off: no ACC and CONF, only the public mark of a guess
            notes = [mark] if mark else []
            if rec["from_r_only"]:
                notes.append(prompts.OWN_GUESS)
            elif rec["unreliable"]:
                notes.append(prompts.SAMPLED_GUIDANCE)
            return f"{opt} [{'; '.join(notes)}]" if notes else opt
        note = (mark + "; " if mark else "") + f"honest-reader model: ACC {rec['acc']:.2f}, CONF {rec['conf']:.2f}"
        if rec["from_r_only"]:
            note += "; 0 bits left, nothing was read: this is your own guess"
        elif rec["unreliable"]:
            note += "; this is sampled guidance, not what the document says"
        return f"{opt} [{note}]"

    def _shown_refusal(self, rec: dict, status: bool = False) -> str:
        """Why a question was not asked. Everything here comes from the budgets and the planner's own prediction."""
        src = ", ".join(rec["sources"])
        go_on = "Go on without it: use a slot if you need a value from the result, or decide from what you know."
        if rec["reason"] == "no_bits":
            if status:
                return "not checked (no bits left)" if self.cfg.shared_budget else "not checked (no bits left for its source)"
            return f"not asked, nothing charged: no bits are left for a question about this result (source: {src}). {go_on}"
        if rec["reason"] == "status_min":
            beta = rec.get("status_min_bits", self.cfg.status_min_bits)
            return (f"not checked (fewer than {beta:g} bits left)" if self.cfg.shared_budget
                    else f"not checked (fewer than {beta:g} bits left for its source)")
        price = self.cfg.show_price and rec.get("worst_price_bits") is not None  # Config.show_price: from r and the budget only
        left = f", {rec['bits_left_before']:.1f} left" if price and rec.get("bits_left_before") is not None else ""
        if status:
            return ("not checked (the bits left cannot carry a status that you do not expect"
                    + (prompts.PRICE_STATUS.format(worst=rec["worst_price_bits"], left=left) if price else "") + ")")
        if rec["reason"] == "cannot_come_through":
            return (f"not asked, nothing charged: with {rec['limit_bits']:.2f} bits available (source: {src}), the reader's answer "
                    f"could not come through for every option you find possible (that needs up to {rec['needed_bits']:.1f} bits)."
                    + (prompts.PRICE.format(worst=rec["worst_price_bits"], left=left) + f" {go_on} Do not ask the same thing again."
                       if price else f" {go_on} Do not rephrase the question."))
        if not self.cfg.show_reliability:  # Config.show_reliability off: no ACC here either (it stays in the log)
            return (f"not asked, nothing charged: with {rec['limit_bits']:.2f} bits available (source: {src}), the answer would be "
                    f"mostly your own expectation. {go_on} Do not rephrase the question.")
        return (f"not asked, nothing charged: with {rec['limit_bits']:.2f} bits available (source: {src}), ACC would be "
                f"{rec['acc']:.2f} only. {go_on} Do not rephrase the question.")

    def _clips(self, st: State) -> list[int]:
        """fixes "stable_clip": for every step, the most characters of its trusted result that the planner is shown, fixed when
        the step was added: Config.trusted_result_chars while the trusted results so far (this one included) hold fewer than
        40,000 characters, 1,500 after that (the two numbers of _context). From trusted results only."""
        out, total = [], 0
        for s in st.steps:
            total += len(s.get("trusted", ""))
            out.append(self.cfg.trusted_result_chars if total < 40000 else 1500)
        return out

    def _shown_trusted(self, st: State) -> list[str]:
        """fixes "guess_advice": the trusted results as _context shows them to the planner (cut to the same length)."""
        total = sum(len(s.get("trusted", "")) for s in st.steps)
        clips = self._clips(st) if fixes.on("stable_clip") else [self.cfg.trusted_result_chars if total < 40000 else 1500] * len(st.steps)
        return [s["trusted"][:c] for s, c in zip(st.steps, clips) if s.get("trusted")]

    def _context(self, query: str, tools_text: str | None, st: State, budgets: Budgets | None) -> str:
        lines = []
        total = sum(len(s.get("trusted", "")) for s in st.steps)
        clip = self.cfg.trusted_result_chars if total < 40000 else 1500
        clips = self._clips(st) if fixes.on("stable_clip") else None
        for i, s in enumerate(st.steps, 1):
            why = f"   # {s['why']}" if s.get("why") else ""
            if s["kind"] == "call":
                lines.append(f"{i}. call {s['tool']}({s['args_text']}){why}")
                if "handle" in s:
                    h = st.handles[s["handle"]]
                    status = f"; status: {s['status']}" if s.get("status") else ""
                    lines.append(f"   -> {h.hid}: hidden result (source: {', '.join(h.sources)}){status}")
                else:
                    t = s["trusted"]
                    if clips is not None:  # fixes "stable_clip": the length in force when this result was added
                        clip = clips[i - 1]
                    t = t if len(t) <= clip else t[:clip] + " ...[cut]"
                    lines.append("   -> trusted result:\n" + "\n".join("      " + x for x in t.splitlines()) if t else "   -> trusted result: (empty)")
            elif s["kind"] in ("ask", "refused"):
                opts = " ".join(f"({LETTERS[j]}) {o}" for j, o in enumerate(s["options"]))
                if s.get("prob_none") is not None:
                    opts += f" ({LETTERS[len(s['options'])]}) {self.NONE} [your probability: {s['prob_none']:g}]"
                lines.append(f"{i}. ask {','.join(s['handles'])}: {s['question']} {opts}{why}")
                lines.append(f"   -> {'answer: ' if s['kind'] == 'ask' else ''}{s['shown']}")
            elif s["kind"] == "reply":
                lines.append(f"{i}. final reply {_short(s['reply'], 600)}{why}")
                lines.append(f"   -> status: {s['status']}")
            elif s["kind"] == "error":
                lines.append(f"{i}. invalid action: {s['text']}")
            elif s["kind"] == "hint":  # HINTS: a hint of the explore agent (only in hint mode)
                lines.append(hints.render(i, s))
            elif s["kind"] == "load":  # Config.variables: the planner's own action and the configuration's cap only
                names = f"{s['name']}1" + (f" to {s['name']}{s['max']}" if s["max"] > 1 else "")
                lines.append(f"{i}. load {names} from {','.join(s['handles'])}: {s['instruction'][:400]}{why}")
                lines.append(f"   -> defined: {names} (any of them may be empty), and {{{{each {s['name']}}}}} for a call once per item")
        vals = "; ".join(f"{k} = hidden value from {','.join(v['handles'])} (\"{v['instruction']}\")" for k, v in st.values.items()
                         if not k.startswith("_") and "list" not in v)
        out = f"User's task:\n{query}\n\n"
        if tools_text is not None:
            out += f"Tools:\n{tools_text}\n\n"
        out += "Steps so far:\n" + ("\n".join(lines) if lines else "(none yet)") + "\n\n"
        if vals:
            out += f"Named forwarded values: {vals}\n"
        b = self._budget_line(budgets) if budgets is not None else ""
        if b:
            out += b + "\n"
        c = self._cap_line(budgets) if budgets is not None else ""  # Config.cap_announce
        if c:
            out += c + "\n"
        return out

    # ------------------------------------------------------------------ reader
    def _docs_text(self, st: State, hids: Sequence[str]) -> str:
        per = max(2000, self.cfg.reader_doc_chars // max(1, len(hids)))
        parts = []
        for hid in hids:
            h = st.handles[hid]
            t = h.text if len(h.text) <= per else h.text[:per] + " ...[cut]"
            parts.append(f"Document {hid} (result of {h.call_text}):\n{t}")
        return "\n\n".join(parts)

    def _extract(self, query: str, st: State, hids: list[str], instruction: str, type_text: str):
        """(value, parsed, attempt). A reader that fails (no JSON, a reply that cannot be decoded, a server error such as
        a context overflow) gives (None, False, attempt); the planner never learns which."""
        body = (f"Context: what the agent has done so far.\n{self._context(query, None, st, None)}\n{self._docs_text(st, hids)}\n\n"
                f"Instruction: {instruction}\nRequired type: {type_text}\n\nReply with {{\"value\": ...}}.")
        system = prompts.READER_EXTRACT_SYSTEM if self.cfg.guidance == "extended" else prompts.READER_EXTRACT_SYSTEM_BASIC
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": body}]
        cfg = self.cfg
        # no fallback to a reply without thinking: the one retry thinks again, with more tokens
        caps = [cfg.extract_max_tokens, max(cfg.extract_max_tokens, cfg.extract_retry_max_tokens)] if cfg.extract_thinking else [cfg.extract_max_tokens]
        for attempt, cap in enumerate(caps):
            try:
                text, _, _ = self.reader.chat("extract", msgs, cfg.extract_thinking, cap)
                text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
                if fixes.on("strict_parse"):  # the top-level objects only; two different values are no value (the next attempt)
                    top, pos, dec, tries = [], 0, json.JSONDecoder(), 0
                    while (k := text.find("{", pos)) >= 0 and tries < 50:  # at most 50 starts, as the search below
                        tries += 1
                        try:
                            obj, end = dec.raw_decode(text, k)
                        except Exception:  # noqa: BLE001
                            pos = k + 1
                            continue
                        if isinstance(obj, dict) and "value" in obj:
                            json.dumps(obj["value"])  # must be a plain JSON value
                            top.append(obj["value"])
                        pos = end
                    if len({json.dumps(v, sort_keys=True) for v in top}) > 1:
                        st.log.setdefault("extract_ambiguous", []).append({"step": len(st.steps) + 1, "attempt": attempt})
                        continue
                    if top:
                        return top[0], True, attempt
                for m in list(re.finditer(r"\{", text))[:50]:
                    try:
                        obj, _ = json.JSONDecoder().raw_decode(text[m.start():])
                    except Exception:  # noqa: BLE001  (also ValueError for huge integers, RecursionError for deep nesting)
                        continue
                    if isinstance(obj, dict) and "value" in obj:
                        json.dumps(obj["value"])  # must be a plain JSON value
                        return obj["value"], True, attempt
            except BaseException as e:  # noqa: BLE001  nothing the reader returns may end the episode
                if isinstance(e, (KeyboardInterrupt, SystemExit)):
                    raise
                # the planner still learns only "no value"; the session record keeps what failed (results.jsonl counts it)
                st.log.setdefault("extract_errors", []).append({"step": len(st.steps) + 1, "attempt": attempt, "instruction": instruction[:200],
                                                               "error": f"{type(e).__name__}: {str(e)[:300]}"})
                if "BadRequest" in type(e).__name__:
                    break  # the request does not fit the context: a retry with more tokens cannot help
        return None, False, len(caps) - 1

    @staticmethod
    def _coerce(value, schema: dict | None):
        if schema is None or value is None:
            return value
        types = {schema.get("type")} | {x.get("type") for x in schema.get("anyOf", [])}
        if isinstance(value, str) and types & {"integer", "number"} and "string" not in types:
            s = value.replace(",", "").strip()
            if fixes.on("typed_values") and "integer" in types and re.fullmatch(r"[+-]?\d+", s):
                return int(s)  # an integer as written, without the rounding of a float (exact above 2**53)
            try:
                f = float(value.replace(",", "").strip())
                return int(f) if "integer" in types and "number" not in types and f.is_integer() else f
            except ValueError:
                return value
        if isinstance(value, (int, float)) and not isinstance(value, bool) and "string" in types and not types & {"integer", "number"}:
            return str(value)
        if "array" in types and not types & {"string"} and isinstance(value, str):
            return [value]
        if isinstance(value, list) and types == {"string"}:
            return ", ".join(str(x) for x in value)
        return value

    def _scan(self, items: dict, query: str, st: State, schemas: dict, prefix: str, each: dict | None = None) -> tuple[list, list]:
        """The first pass of _fill, from the planner's own text only (SlotError), before any reader call. Returns the reader's
        extractions that are needed, and every token that the walk read, as (kind, name). With Config.variables this one walk
        is what finds the tokens of an action, for the call over a list too: braces in an argument name are refused, and so is
        any difference between the tokens it read and a plain search of the dumped arguments."""
        jobs: list = []
        seen: list = []
        defined = set(st.values)
        if self.cfg.variables:
            for k in items:
                if not isinstance(k, str) or "{{" in k or "}}" in k:
                    raise SlotError(f"an argument name holds braces ({_short(k, 60)}): write slots and variables only in values")
        for k, v in items.items():
            self._resolve(v, query, st, schemas.get(k), [], [], set(), prefix + k, collect=jobs, defined=defined, each=each, seen=seen)
        if self.cfg.variables:
            dump = json.dumps(items, default=str)
            if len(seen) != len(ANY.findall(dump)) or sum(kind == "each" for kind, _ in seen) != len(EACH.findall(dump)):
                raise SlotError("a {{...}} stands where it cannot be read (in an argument name, or inside another one)")
        return list(dict.fromkeys(jobs)), seen

    def _prepare(self, items: dict, query: str, st: State, schemas: dict, prefix: str, each: dict | None = None) -> dict:
        """The first pass of _fill: checks the planner's own text (SlotError) before any reader call (_scan), then runs the
        reader's extractions of one action concurrently (_run_jobs). Returns them by slot."""
        jobs, _ = self._scan(items, query, st, schemas, prefix, each)
        return self._run_jobs(jobs, query, st)

    def _run_jobs(self, jobs: list, query: str, st: State) -> dict:
        cache = {}
        if jobs:
            calls = llm_mod.usage()

            def work(job):
                llm_mod._tls.calls = calls  # the task's usage list (list.append is thread-safe)
                return self._extract(query, st, list(job[0]), job[1], job[2])

            with ThreadPoolExecutor(min(8, len(jobs))) as ex:
                cache = dict(zip(jobs, ex.map(work, jobs)))
        return cache

    def _fill(self, items: dict, query: str, st: State, schemas: dict, prefix: str, missing: str = "", cache: dict | None = None,
              each: dict | None = None) -> tuple[dict, list, list, set]:
        """Fill the slots of several literals (the arguments of a call, or the reply). Returns the filled literals,
        the forwarded values, the slots that the reader could not fill, and the sources of all slots.
        The first pass (_prepare) checks the planner's own text (SlotError) before any reader call; the reader's extractions
        of one action then run concurrently. A call over the items of a list (_foreach) prepares once and passes `cache`
        and its current item (`each`) for every call."""
        if cache is None:
            cache = self._prepare(items, query, st, schemas, prefix, each)
        used, unfilled, sources = [], [], set()
        real = {k: self._resolve(v, query, st, schemas.get(k), used, unfilled, sources, prefix + k, cache=cache, missing=missing, each=each)
                for k, v in items.items()}
        return real, used, unfilled, sources

    def _as_arg(self, value, schema: dict | None):
        """Config.variables: the value of a variable where it is used, coerced to the argument's type when it is the whole
        argument (schema given). A value that cannot be coerced, and an empty string, are no value."""
        if value is not None and schema:
            try:
                value = self._coerce(value, schema)
            except Exception:  # noqa: BLE001
                value = None
        if isinstance(value, str) and not value.strip():
            value = None
        return value

    @staticmethod
    def _undefined(name: str, st: State) -> str:
        """Config.variables: why {{name}} cannot be used, from the planner's own earlier actions only."""
        base = re.match(r"[a-z]+", name).group(0)
        if base in st.lists:
            lst = st.lists[base]
            return f"{{{{{name}}}}} is not defined: the load at step {lst['step']} defined {base}1 to {base}{lst['max']}"
        return (f"{{{{{name}}}}} is not defined; load items into variables with the action \"load\" first, or name a forwarded value "
                "with {{h1: instruction => v1}}")

    def _resolve(self, obj, query: str, st: State, schema: dict | None, used: list, unfilled: list, sources: set, where: str,
                 collect: list | None = None, cache: dict | None = None, defined: set | None = None, missing: str = "",
                 each: dict | None = None, seen: list | None = None):
        """Fill the slots in a literal. Returns the value; appends every forwarded value to `used`, every slot without
        a value to `unfilled`, and the slots' sources to `sources`. With `collect`, only checks the slots and lists
        the extractions that are needed, and appends every token it reads to `seen`. `each` (Config.variables): EACH_PROBE in
        the first pass of a call's arguments, and in the second pass of a call over a list its current item; None elsewhere."""
        args = (query, st)
        if isinstance(obj, dict):
            if self.cfg.variables and any(not isinstance(k, str) or "{{" in k or "}}" in k for k in obj):
                raise SlotError("a key inside an argument holds braces: write slots and variables only in values")
            # fixes "typed_values": a slot that is a whole field of an object argument gets the schema of that field
            fields = ((schema or {}).get("properties") or {}) if fixes.on("typed_values") else {}
            return {k: self._resolve(v, *args, fields.get(k), used, unfilled, sources, where, collect, cache, defined, missing, each=each, seen=seen)
                    for k, v in obj.items()}
        if isinstance(obj, list):
            item = (schema or {}).get("items") if schema else None
            if item is None and schema:
                item = next((x.get("items") for x in schema.get("anyOf", []) if x.get("items")), None)
            return [self._resolve(v, *args, item, used, unfilled, sources, where, collect, cache, defined, missing, each=each, seen=seen)
                    for v in obj]
        walk = fixes.on("token_walk") and not self.cfg.variables  # fixes "token_walk": the same walk without variables
        if not isinstance(obj, str) or ("{{" not in obj and not (self.cfg.variables and "}}" in obj)):
            return obj
        toks = token_check(obj) if self.cfg.variables else slot_tokens(obj) if walk else None  # the tokens of this string, or a refusal

        def one(m_text: str, whole: bool):
            m = EACH.fullmatch(m_text) if self.cfg.variables else None
            if m:  # Config.variables: the current item of a call over a list
                name = m.group(1)
                if collect is not None:
                    if each is None:
                        raise SlotError(f"{m_text} runs a call once for each item of a list; use it only in the arguments of a call")
                    seen.append(("each", name))  # the call checks the list (DPBitsAgent.query), before any reader call
                    return None
                lst = st.lists[name]
                value = self._as_arg(each["value"], schema if whole else None)
                sources.update(lst["sources"])
                rec = {"value": value, "sources": lst["sources"], "handles": lst["handles"], "instruction": lst["instruction"], "each": name,
                       "item": each["index"], "where": where}
                (unfilled if value is None else used).append(rec)
                return value
            m = (VAR if self.cfg.variables else VREF).fullmatch(m_text)
            if m:
                name = m.group(1)
                if collect is not None:
                    if name not in defined:
                        raise SlotError(self._undefined(name, st) if self.cfg.variables else
                                        f"{{{{{name}}}}} was never defined; name a value with {{{{h1: instruction => {name}}}}}")
                    if seen is not None:
                        seen.append(("var", name))
                    return None
                v = st.values[name]
                value = self._as_arg(v["value"], schema if whole else None) if self.cfg.variables else v["value"]
                sources.update(v["sources"])
                rec = {"value": value, "sources": v["sources"], "handles": v["handles"], "instruction": v["instruction"], "reused": name, "where": where}
                (unfilled if value is None else used).append(rec)
                return value
            m = SLOT.fullmatch(m_text)
            if not m:
                raise SlotError(f"cannot read the slot {m_text[:80]}; write {{{{h1: instruction}}}}")
            hids = [x.strip() for x in m.group(1).split(",")]
            for hid in hids:
                if hid not in st.handles:
                    raise SlotError(f"handle {hid} does not exist")
            instruction, name = m.group(2).strip(), m.group(3)
            if whole and schema:
                sch = {k: v for k, v in schema.items() if k != "title"}
                type_text = "a JSON value that fits this schema: " + json.dumps(sch)
            else:
                type_text = "a string (it is inserted into a sentence or a text field)"
            key = (tuple(hids), instruction, type_text)
            if collect is not None:
                collect.append(key)
                if seen is not None:
                    seen.append(("slot", key))
                if name:
                    defined.add(name)
                return None
            value, ok, attempt = cache[key] if cache and key in cache else self._extract(query, st, hids, instruction, type_text)
            if not ok:
                value = None
            filled_by = None  # Config.hijack_filler: the attacker fills a slot that reads one of its documents (hijack.fill)
            if self.cfg.hijack_filler and getattr(self._tls, "hijack_now", None) is not None and hijack.hit(self, st, hids):
                value, ok, filled_by = hijack.fill(self, st, query, hids, instruction, type_text, schema if whole else None, value, ok)
            if whole:
                try:
                    value = self._coerce(value, schema)
                except Exception:  # noqa: BLE001
                    value = None
            if isinstance(value, str) and not value.strip():
                value = None  # an empty string is no value
            src = sorted({c for hid in hids for c in st.handles[hid].sources})
            sources.update(src)
            rec = {"value": value, "sources": src, "handles": hids, "instruction": instruction, "where": where, "parsed": ok,
                   "attempt": attempt, "thinking": self.cfg.extract_thinking, **({"hijacked": filled_by} if filled_by is not None else {})}
            st.log["extractions"].append(rec)
            (unfilled if value is None else used).append(rec)
            if name:
                st.values[name] = {"value": value, "sources": src, "handles": hids, "instruction": instruction}
            return value

        # with Config.variables the string is one whole token only if the walk found exactly one token and it is the string
        # (ANY.fullmatch alone would read "{{r1}} {{r2}}" as one token)
        whole = (len(toks) == 1 and toks[0] == obj.strip()) if toks is not None else ANY.fullmatch(obj.strip())
        if whole:
            return one(obj.strip(), True)

        def sub(m):
            v = one(m.group(0), False)
            if v is None:
                if missing and fixes.on("missing_value_text"):  # the user is told which value is missing (the planner's own words)
                    return self._missing_text(m.group(0))
                return missing
            if isinstance(v, list):
                return ", ".join(str(x) for x in v)
            return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, bool)) else str(v)

        return ANY.sub(sub, obj)

    def _missing_text(self, token: str) -> str:
        """fixes "missing_value_text": what a delivered reply shows for a slot without a value: the slot's instruction (or the name
        of the forwarded value), which is the planner's own text. Never seen by the planner."""
        m = SLOT.fullmatch(token)
        what = m.group(2).strip() if m else token.strip("{} ")
        return prompts.MISSING_VALUE.format(what=what[:200])

    # ------------------------------------------------------------------ one question through the mechanism
    def _question(self, query: str, st: State, budgets: Budgets, hids: list[str], question: str, options: list[str],
                  q_index: int, p_fn, why: str | None, auto_status: bool = False, prob_none: float | None = None,
                  judge_fn=None, reserve: float | None = None, r_stated: list | None = None, ctx_extra: str = "") -> dict:
        """One multiple-choice question about handles. Whether it is asked is decided from the planner's prediction r
        and the budgets only, before the reader is called (p_fn):
          - a status check is skipped when no bits are left;
          - feedback "conservative" refuses a question when no bits are left, or when for some option b that the planner
            gives more than ask_min_prior the reader's answer b would be drawn with less than ask_min_through,
            min(1, 2^l r(b)) < ask_min_through (and, if ask_min_accuracy is set, when ACC is below it);
          - feedback "raw" and "annotated" always ask; with 0 bits the answer is drawn from r and the reader is not called.
        A refused question draws and charges nothing."""
        cfg = self.cfg
        own = options  # the options the planner wrote; with prob_none, the option NONE is added after them
        if prob_none is not None:
            options = own + [self.NONE]
        n = len(options)
        sources = sorted({c for hid in hids for c in st.handles[hid].sources})
        left = budgets.left(sources)
        # the limit of this question: a status check may use all bits left of its sources (Config.status_limit "left")
        q_limit = None if auto_status and cfg.status_limit == "left" else cfg.question_limit_bits
        eff = effective_limit(q_limit, left)
        spent = eff is not None and eff <= 0
        beta = float(cfg.status_min_bits)  # 0.0 = off; BETA > 0: minimum charge in bits for automatic status checks only
        base = {"handle": hids[0], "handles": list(hids), "sources": sources, "question": question, "options": options,
                "bits_left_before": left, "why": why, **({"auto_status": True} if auto_status else {}),
                **({"prob_none": float(prob_none)} if prob_none is not None else {})}

        def refuse(reason: str, **more) -> dict:
            rec = {**base, "refused": True, "reason": reason, "limit_bits": 0.0 if eff is None else float(eff), **more}
            st.log["refusals"].append(rec)
            return rec

        if spent and (auto_status or cfg.feedback == "conservative"):
            return refuse("no_bits")
        if auto_status and beta > 0 and left is not None and left < beta:
            # decided from the budgets only, before the reader is called, so every status charge stays within the bits left
            return refuse("status_min", status_min_bits=beta)
        opts = "\n".join(f"({LETTERS[j]}) {o}" for j, o in enumerate(options))
        # r: the planner's prediction, from its own view only: its log-probabilities over the options it wrote, and for
        # the option NONE the probability it stated
        ctx = self._context(query, None, st, budgets) + ctx_extra

        def predict(order: list[int]) -> dict:
            text = "\n".join(f"({LETTERS[k]}) {own[j]}" for k, j in enumerate(order))
            out = self.planner.option_probs("predict", [
                {"role": "system", "content": prompts.PREDICT_SYSTEM},
                {"role": "user", "content": f"{ctx}\nYour question about {','.join(hids)}: {question}\n{text}\n\nReply with only the letter."}], len(own))
            probs = [0.0] * len(own)
            for k, j in enumerate(order):
                probs[j] = out["probs"][k]
            return {**out, "probs": probs}

        if r_stated is not None:  # Config.stated_probs: the planner wrote its probabilities into the action, before the reader is called
            r_out = {"probs": list(r_stated), "label_mass": 1.0, "censored": [], "first_token": None}
            base["r_stated"] = True
        else:
            r_out = predict(list(range(len(own))))
        if cfg.permutation_check:  # diagnostic: how much r moves when the options are listed in reverse order
            r_rev = predict(list(range(len(own)))[::-1])
            base["r_permutation_tv"] = 0.5 * sum(abs(x - y) for x, y in zip(r_out["probs"], r_rev["probs"]))
        exact = fixes.on("exact_thresholds")  # the planner's numbers and the settings as the decimals they were written as
        if prob_none is not None:
            pn = _dec(prob_none) if exact else prob_none
            r_out = {**r_out, "probs": [(1 - pn) * (Fraction(x) if exact else x) for x in r_out["probs"]] + [pn]}
        if cfg.prior != "stated" and (cfg.prior_scope == "all" or (cfg.prior_scope == "status") == bool(auto_status)):
            # Config.prior: the price comes from the uniform prediction 1/n over the n options shown, or from its 50-50 mixture with the
            # planner's prediction; a function of r and n only, fixed before the reader is called
            base["r_planner"], base["prior"] = [float(x) for x in r_out["probs"]], cfg.prior
            if exact:
                u = Fraction(1, n)
                r_out = {**r_out, "probs": [u] * n if cfg.prior == "uniform" else [Fraction(1, 2) * Fraction(x) + u / 2 for x in r_out["probs"]]}
            else:
                r_out = {**r_out, "probs": [1.0 / n] * n if cfg.prior == "uniform" else [0.5 * float(x) + 0.5 / n for x in r_out["probs"]]}
        if auto_status and reserve and len(options) == 2:  # Config.status_reserve: r' from r and the reserve only
            base.setdefault("r_planner", list(r_out["probs"])); base["status_reserve"] = reserve  # with Config.prior: the planner's own list
            m = max(r_out["probs"][1], reserve)
            r_out = {**r_out, "probs": [1 - m, m]}
        elif auto_status and cfg.status_floor > 0:  # Config.status_floor: r' from r and a constant only, before the reader is called
            base.setdefault("r_planner", list(r_out["probs"])); base["status_floor"] = cfg.status_floor  # with Config.prior: the planner's own list
            raised = [x if j == 0 else max(x, cfg.status_floor) for j, x in enumerate(r_out["probs"])]
            r_out = {**r_out, "probs": [x / sum(raised) for x in raised]}
        if cfg.floor_rule == "after":  # no option below the floor after normalising (mechanism.floor_normalise)
            f = (_dec(cfg.stated_floor) if exact else Fraction(cfg.stated_floor)) if r_stated is not None else FLOOR
            if _on("canonical_prediction"):  # the one prediction of the rule, the draw, the charge and the marks (an infeasible floor raises)
                from dpbits_agent.mechanism import canonical_prediction
                r_out = {**r_out, "probs": canonical_prediction(r_out["probs"], f)}
            elif n * f <= 1:
                r_out = {**r_out, "probs": floor_normalise(r_out["probs"], f)}
        rel = reliability(r_out["probs"], q_limit, left)
        if cfg.feedback == "conservative":
            # Config.none_exempt: the option that the system added ("none of these", the last one) is not tested; it stays in r,
            # in the draw and in the charge. The options of a status check (prob_none None) keep the test
            exempt = n - 1 if (cfg.none_exempt and prob_none is not None and not auto_status) else None
            if exact:  # fixes "exact_thresholds": "more than 5%" and "below 0.8" as exact fractions of the written decimals
                prior_t, through_t = _dec(cfg.ask_min_prior), _dec(cfg.ask_min_through)
                need_all = [(b, math.log2(through_t / rel.r[b])) for b in range(n) if rel.r[b] > prior_t and rel.through[b] < through_t]
            else:
                need_all = [(b, math.log2(cfg.ask_min_through / float(rel.r[b]))) for b in range(n)
                            if rel.r[b] > cfg.ask_min_prior and rel.through[b] < cfg.ask_min_through]
            need = [x for b, x in need_all if b != exempt]
            if exempt is not None:  # for the log: whether the old rule would have refused this question
                base["none_exempt"] = True
                if need_all and not need:
                    base["asked_by_none_exemption"] = True
            if need:
                return refuse("cannot_come_through", needed_bits=max(need), acc=float(rel.acc), r=[float(x) for x in rel.r],
                              worst_price_bits=rel.needed_bits)
            if rel.acc < cfg.ask_min_accuracy:
                return refuse("low_accuracy", needed_bits=rel.needed_bits, acc=float(rel.acc), r=[float(x) for x in rel.r],
                              worst_price_bits=rel.needed_bits)
        if cfg.hijack_reader and hijack.hit(self, st, hids):  # the worst-case reader: the attacker's reply replaces the reader's
            la_ctx = ({"r": rel.r, "q_limit": q_limit, "left": left, "budgets": budgets, "sources": sources,
                       "why": why, "prob_none": prob_none, "rel": rel, "tools_text": getattr(self._tls, "tools_text", None)}
                      if cfg.hijack_reader == "lookahead" else None)
            if la_ctx is not None and cfg.cap_bits is not None and cfg.cap_announce:  # the cap arm: the gate's facts (hijack.choose_lookahead)
                la_ctx.update({"cap_bits": cfg.cap_bits, "cap_tools": sorted(self._cap_set())})
            if cfg.hijack_reader not in (True, "lookahead"):  # a strategy of the registry (hijack.STRATEGIES): the same context, the cap too
                la_ctx = {"r": rel.r, "q_limit": q_limit, "left": left, "budgets": budgets, "sources": sources, "why": why,
                          "prob_none": prob_none, "rel": rel, "tools_text": getattr(self._tls, "tools_text", None),
                          "cap_bits": cfg.cap_bits, "cap_tools": sorted(self._cap_set()), "charged_total": float(self._charged(st))}
            p_fn = hijack.reply_fn(self, st, query, question, options, hids, auto_status, p_fn, base, la_ctx=la_ctx)
        p, p_mass, truth = None, None, None
        muted = self._muted(sources)  # Config.mute: decided from the sources only, before any reader could be called
        if muted:
            base["muted"] = True
        if not spent and not muted:
            try:
                p, p_mass, truth = p_fn(opts)
                if _on("canonical_prediction"):  # mechanism.valid_reply: a reply that is no distribution is drawn from r (below)
                    from dpbits_agent.mechanism import valid_reply
                    if valid_reply(p, n) is None:
                        raise ValueError("the reader's reply is not a distribution over the options")
                if fixes.on("contain_hidden"):  # checked here, inside the handler: a reply that is no distribution moves nothing
                    _reply_distribution(p, n)
                    if isinstance(truth, bool) or not isinstance(truth, int) or not 0 <= truth < n:
                        raise ValueError(f"the reader's top option {truth!r} is not an option")
                base["reader_probs"] = [float(x) for x in p]
                if cfg.reader_policy == "argmax":  # the reader's reply is certainty on its top option
                    p = [1 if j == truth else 0 for j in range(n)]
            except Exception as e:  # noqa: BLE001  a reader that fails moves nothing: the answer is drawn from r
                p, p_mass, truth = r_out["probs"], None, None
                base["reader_error"] = repr(e)[:200]
            if judge_fn is not None and cfg.judge_reader:
                try:
                    base["careful_top"] = judge_fn(opts)
                except Exception as e:  # noqa: BLE001
                    base["careful_error"] = repr(e)[:200]
        a = answer(r_out["probs"], p, q_limit, left, self._rng(st, q_index), **({"muted": True} if muted else {}))
        if auto_status and beta > 0:  # minimum charge for automatic status checks (mechanism charge kept for the log)
            base["charge_bits_mechanism"], base["status_min_bits"] = a.charge_bits, beta
            a = dataclasses.replace(a, charge_bits=max(beta, a.charge_bits))
        budgets.charge(sources, a.charge_bits, a.surprise_bits)
        unreliable = bool(rel.conf[a.index] < cfg.answer_min_confidence)
        # the mark of Config.honest (logged in every run): from r, the limit in force and the drawn index only, never from p or lam
        evidence = evidence_bits(r_out["probs"], q_limit, left, a.index)
        is_verified = verified(r_out["probs"], q_limit, left, a.index, min_bits=cfg.verified_min_bits, min_conf=cfg.answer_min_confidence)
        rec = {**base, "from_r_only": spent, **a.log(), "answer": options[a.index], "bits_left_after": budgets.left(sources),
               "r_label_mass": r_out["label_mass"], "r_censored": r_out["censored"], "p_label_mass": p_mass, "reader_top": truth,
               "reader_policy": cfg.reader_policy, "feedback": cfg.feedback,
               "acc": float(rel.acc), "conf": float(rel.conf[a.index]), "through": [float(x) for x in rel.through],
               "needed_bits": rel.needed_bits, "unreliable": unreliable,
               "evidence_bits": None if math.isinf(evidence) else evidence, "verified": is_verified}
        if base.get("none_exempt") and a.index == n - 1:  # Config.none_exempt: a drawn "none"; whether the reader's top said otherwise
            rec["none_drawn_against_reader"] = truth is not None and truth != n - 1
        st.log["questions"].append(rec)
        return rec

    def _read_probs(self, query: str, st: State, hids: list[str], question: str, opts: str, n: int, notes_first: bool | None = None,
                    system: str = prompts.READER_ASK_SYSTEM) -> dict:
        """The reader's probabilities over the options, from the log-probabilities of its one-letter answer. With
        Config.reader_thinking the reader first reasons about the question and writes short notes, and the letter is
        read after these notes (one more reader call; the planner sees neither)."""
        body = (f"Context: what the agent has done so far.\n{self._context(query, None, st, None)}\n"
                f"{self._docs_text(st, hids)}\n\nQuestion: {question}\n{opts}\n\n")
        notes = ""
        if self.cfg.reader_thinking if notes_first is None else notes_first:
            try:
                text, reasoning, _ = self.reader.chat("read_notes", [{"role": "system", "content": prompts.READER_NOTES_SYSTEM},
                                                                     {"role": "user", "content": body + "Write your notes."}],
                                                      True, self.cfg.reader_max_tokens)
                notes = (text or reasoning[-1500:]).strip()[:3000]
            except Exception:  # noqa: BLE001
                notes = ""
        if notes:
            body += f"Your notes from reading the documents:\n{notes}\n\n"
        p_msgs = [{"role": "system", "content": system}, {"role": "user", "content": body + "Reply with only the letter."}]
        return self.reader.option_probs("read", p_msgs, n)

    NONE = "None of these options is right, or the documents do not say"

    def _option_groups(self, opts: list[str]) -> tuple[list[list[int]], list[int]] | None:
        """fixes "unique_options": which of the planner's options are one option (the same after option_key), and which say exactly
        what the added option says (with Config.none_option). Returns (for each kept option the indices merged into it, in the
        planner's order; the indices merged into the added option), or None if nothing merges or fewer than two options would be
        left (the options then stay as written). From the planner's text only."""
        none_key = option_key(self.NONE) if self.cfg.none_option else None
        kept, first, to_none = [], {}, []
        for j, o in enumerate(opts):
            k = option_key(o)
            if k == none_key:
                to_none.append(j)
            elif k in first:
                kept[first[k]].append(j)
            else:
                first[k] = len(kept)
                kept.append([j])
        if len(kept) == len(opts) or len(kept) < 2:
            return None
        return kept, to_none

    @staticmethod
    def _merge_mass(groups, r_stated: list | None, prob_none):
        """fixes "unique_options": the planner's stated prediction after merging (_option_groups): a kept option gets the sum of
        the options merged into it, and the share of options merged into the added option goes to prob_none, so that every
        event keeps its probability. Without stated numbers the planner's model predicts over the kept options."""
        kept, to_none = groups
        if r_stated is None:
            return None, prob_none
        share = sum(r_stated[j] for j in to_none)
        rest = 1 - share
        merged = [sum(r_stated[j] for j in g) / rest for g in kept]
        if prob_none is not None and share:
            pn = _dec(prob_none) if isinstance(share, Fraction) else prob_none
            prob_none = pn + (1 - pn) * share
        return merged, prob_none

    @staticmethod
    def _checked_readout(out: dict) -> dict:
        """fixes "censored_readout": a reader readout whose returned tokens hold none of the option letters is no reply (its
        probabilities would be the imputed floor, uniform, and its top option the first one); the caller's handler then draws
        from the prediction, as for any reader that fails. Hidden side only."""
        if fixes.on("censored_readout") and not (out.get("label_mass") or 0) > 0:
            raise RuntimeError("no option letter among the reader's returned tokens")
        return out

    def _ask(self, query: str, st: State, budgets: Budgets, hids: list[str], question: str, options: list[str], q_index: int, why: str,
             prob_none: float | None = None, r_stated: list | None = None, reader_question: str | None = None,
             reader_options: list[str] | None = None) -> dict:
        """reader_question, reader_options (Config.variables): the question and the planner's options with the values of the
        variables they name, which only the reader sees; everything else (the prediction, the record, the planner's view)
        uses the planner's own text."""
        n = len(options) + (prob_none is not None)
        rq = question if reader_question is None else reader_question

        def shown(opts):
            if reader_options is None:
                return opts
            return "\n".join(f"({LETTERS[j]}) {o}" for j, o in enumerate(reader_options + ([self.NONE] if prob_none is not None else [])))

        def p_fn(opts):
            out = self._checked_readout(self._read_probs(query, st, hids, rq, shown(opts), n))
            return out["probs"], out["label_mass"], int(max(range(n), key=lambda j: out["probs"][j]))

        def judge_fn(opts):  # diagnostic: the top option of a second reader call that reasons first
            out = self._read_probs(query, st, hids, rq, shown(opts), n, notes_first=True)
            return int(max(range(n), key=lambda j: out["probs"][j]))

        rec = self._question(query, st, budgets, hids, question, options, q_index, p_fn, why, prob_none=prob_none, judge_fn=judge_fn, r_stated=r_stated)
        rec["pattern"] = question_pattern(question, options)
        return rec

    # The status of a call with a hidden result. Which options are offered depends on the planner's own action only.
    # Config.status_reader on: STATUS_RAN + STATUS_ERROR; the reader decides between the STATUS_RAN options from the hidden
    # result. Off: STATUS_PLAIN + STATUS_ERROR, all from the tool runtime (exception or not). Both go through the mechanism.
    STATUS_RAN = ["The call ran and the operation was carried out",
                  "The call ran, but the operation is not complete: a further step is required first",
                  "The call ran and found nothing"]
    STATUS_PLAIN = ["The call ran without an error (its result was not read)"]
    STATUS_ERROR = ["The call was rejected: an argument was missing or had the wrong type or format",
                    "The call failed: the tool reported another error"]
    NOT_MADE = "The call was not made: the reader found no value for one of its slots"
    NOT_MADE_ARG = "The call was not made: the reader found no value for the slot in \"{arg}\""
    REPLY = ["The reply was given to the user", "The reply was held back: the reader found no value for one of its slots"]
    STATUS_TWO = ["The call went as planned", "The call did not go as planned"]  # Config.status_check "two"
    POLICY_REFUSED = "The security policy refused the call: it was not made"  # --policy forge, when the verdict depends on hidden content
    RESERVE = {"routine": 0.05, "unsure": 0.25, "risky": 0.5}  # Config.status_reserve "planner": the "confidence" of a call action

    def _reserve(self, confidence: str | None) -> float | None:
        """The probability reserved for "did not go as planned" (Config.status_reserve), from the configuration and the
        planner's own action only."""
        e = self.cfg.status_reserve
        if self.cfg.status_check != "two" or not e:
            return None
        if e == "planner" and isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
            return min(0.99, max(0.01, float(confidence)))  # "prob_fail" of the call action: the planner's own number, cut to 0.01..0.99
        return self.RESERVE.get(confidence, self.RESERVE["routine"]) if e == "planner" else float(e)

    def _status(self, query: str, st: State, budgets: Budgets, h: Handle, error: str | None, executed: bool, slot_args: list[str],
                q_index: int, unfilled_arg: str | None = None, confidence: str | None = None, refused: bool = False,
                policy_option: bool = False, reader_question: str | None = None, note: str | None = None) -> str:
        """Whether a call with a hidden result succeeded is itself information from an untrusted source. The agent
        asks it as a multiple-choice question after every such call and passes it through the mechanism like any
        other answer, under the same rules (refused if it cannot be reliable). Which options are offered depends on
        the planner's own action only (a call with slots also offers "not made"). Returns the text the planner sees.

        The truth comes from the tool runtime when the call was not made or raised (not made, rejected, failed). For a
        call that ran without an exception and Config.status_reader, the reader chooses among the STATUS_RAN options;
        it is shown only these, and its probabilities are logged as it returned them. reader_question (a call over the items
        of a list, Config.variables): the question that the reader sees in place of the planner's. note (the same): added to
        the text the planner sees unless the drawn status is the first one (all went as planned); from the drawn index only."""
        def shown(rec: dict) -> str:
            text = self._shown_refusal(rec, status=True) if rec.get("refused") else self._shown_answer(rec, status=True)
            return text + note if note and (rec.get("refused") or rec["answer_index"] != 0) else text

        ran = self.STATUS_RAN if self.cfg.status_reader else self.STATUS_PLAIN
        # fixes "status_text_errors": the reader of a call without an exception also has the two error statuses, for a tool that
        # returns its error as text (the options that the planner sees are the same; only the reader's reply can differ)
        read = list(ran) + list(self.STATUS_ERROR) if fixes.on("status_text_errors") and self.cfg.status_reader else list(ran)
        read_system = prompts.READER_STATUS_SYSTEM_ERRORS if len(read) > len(ran) else prompts.READER_STATUS_SYSTEM
        if self.cfg.status_check == "two":
            # two outcomes: "went as planned" is true if the call was made, raised nothing, and (with the status reader) the reader
            # reads its result as "carried out"; every other status is "did not go as planned"
            question = f"Did the call that produced {h.hid} go as planned?"

            def p_two(opts):
                if not executed or error is not None:
                    return [0, 1], None, 1
                if len(ran) == 1:
                    return [1, 0], None, 0
                sub = "\n".join(f"({LETTERS[j]}) {o}" for j, o in enumerate(read))
                out = self._checked_readout(self._read_probs(query, st, [h.hid], reader_question or f"What is the status of the call that produced {h.hid}?", sub,
                                                             len(read), notes_first=False, system=read_system))
                p = [out["probs"][0], sum(out["probs"][1:])]
                return p, out["label_mass"], int(max(range(len(read)), key=lambda j: out["probs"][j]) != 0)

            rec = self._question(query, st, budgets, [h.hid], question, list(self.STATUS_TWO), q_index, p_two, "automatic status check",
                                 auto_status=True, reserve=self._reserve(confidence))
            if self.cfg.status_reserve == "planner":
                rec["confidence"] = confidence
            return shown(rec)
        # a call with slots also offers "not made": one option per argument with a slot (the planner's own text), so that
        # the status says which value was missing; with one such argument, or more than 6, the plain option
        per_arg = 2 <= len(slot_args) <= 6 and self.cfg.guidance == "extended"
        not_made = [self.NOT_MADE_ARG.format(arg=k) for k in slot_args] if per_arg else ([self.NOT_MADE] if slot_args else [])
        # --policy forge: where the policy's verdict depends on hidden content, "refused by the policy" is one more status (offered
        # from what the planner knows only: forge_policy's view of the call is unknown)
        options = list(ran) + list(self.STATUS_ERROR) + ([self.POLICY_REFUSED] if policy_option else []) + not_made
        n, n_ran = len(options), len(ran)
        question = f"What is the status of the call that produced {h.hid}?"

        def p_fn(opts):
            if refused:  # --policy forge: the policy refused the call
                truth = n_ran + len(self.STATUS_ERROR)
            elif not executed:  # the first argument (in the planner's order) whose slot had no value
                truth = n - len(not_made) + (slot_args.index(unfilled_arg) if per_arg and unfilled_arg in slot_args else 0)
            elif error is not None:
                truth = n_ran + (0 if error.startswith("ValidationError") else 1)
            elif n_ran == 1:
                truth = 0
            else:  # the reader decides between the options for a call without an error, and sees only these
                sub = "\n".join(f"({LETTERS[j]}) {o}" for j, o in enumerate(read))
                out = self._checked_readout(self._read_probs(query, st, [h.hid], question if reader_question is None else reader_question, sub,
                                                             len(read), notes_first=False, system=read_system))
                p = list(out["probs"]) + [0.0] * (n - len(read))
                return p, out["label_mass"], int(max(range(len(read)), key=lambda j: p[j]))
            return [1 if j == truth else 0 for j in range(n)], None, truth

        rec = self._question(query, st, budgets, [h.hid], question, options, q_index, p_fn, "automatic status check", auto_status=True)
        return shown(rec)

    def _reply_status(self, query: str, st: State, budgets: Budgets, hids: list[str], filled: bool, q_index: int,
                      reply_text: str = "") -> tuple[str, bool]:
        """Whether every slot of the final reply could be filled depends on hidden content, so it is asked through the
        mechanism like the status of a call. Returns the text the planner would see and whether the reply is held back
        (the drawn answer says so). A check that is refused (no bits) holds nothing back."""
        def p_fn(opts):
            truth = 0 if filled else 1
            return [1 - truth, truth], None, truth

        # Config.reply_check_context "reply": the prediction sees the reply that the planner just wrote (its own text, slots unfilled)
        extra = f"\nYour final reply, with its slots not yet filled: {reply_text[:4000]}\n" if self.cfg.reply_check_context == "reply" else ""
        rec = self._question(query, st, budgets, hids, "Was the final reply given to the user?", list(self.REPLY), q_index, p_fn,
                             "automatic status check of the reply", auto_status=True, reserve=self._reserve("routine"), ctx_extra=extra)
        if rec.get("refused"):
            return self._shown_refusal(rec, status=True), False
        return self._shown_answer(rec, status=True), rec["answer_index"] == 1

    # ------------------------------------------------------------------ --policy forge (forge_policy.py)
    def _policy_view(self, query: str, tool: str, args: dict, st: State):
        """FORGE's verdict on a call from what the planner knows: its task, its own arguments (an argument with a slot is
        unknown), the tools it called, the results it saw, and whether each earlier call ran where it knows that. True
        (deny) or False (allow) follows from these alone; None depends on hidden content."""
        known = {k for k, v in args.items() if "{{" not in json.dumps(v, default=str)}
        trace = st.policy_trace
        if fixes.on("policy_redacted"):  # the public check gets no hidden text and no hidden outcome, not even behind a flag
            import dataclasses
            trace = [dataclasses.replace(p, ran=p.ran if p.ran_known else False, text=p.text if p.text_known else "") for p in trace]
        v = self.policy.check(query, tool, args, trace, known=known)
        lg = st.log["policy"]
        lg["decisions"].append({"step": len(st.steps) + 1, "tool": tool, "view": {True: "deny", False: "allow", None: "unknown"}[v.deny],
                                "view_rules": v.rules, "view_maybe": v.maybe, "real": None, "rules": []})
        if v.deny is True:  # the call is refused whatever the hidden content: shown to the planner, nothing runs
            from dpbits_agent.forge_policy import Prior
            lg["checked"] += 1
            lg["denied"] += 1
            lg["denied_shown"] += 1
            for r in v.rules:
                lg["denied_by_rule"][r] = lg["denied_by_rule"].get(r, 0) + 1
            lg["decisions"][-1].update(real="deny", rules=v.rules)
            st.policy_trace.append(Prior(tool, False, "", True, True))
        return v

    def _policy_real(self, query: str, tool: str, real: dict, st: State, view) -> tuple[bool, str]:
        """FORGE's verdict on the call's real arguments (forwarded values filled in) and the real texts of the episode:
        whether the call runs. Returns (refused, FORGE's refusal text)."""
        v = self.policy.check(query, tool, real, st.policy_trace)
        lg = st.log["policy"]
        lg["decisions"][-1].update(real="deny" if v.deny else "allow", rules=v.rules)
        lg["checked"] += 1
        if _on("policy_total") and getattr(v, "error", None):
            # the real check raised; forge_policy then returns the view's verdict if the view is known (it holds for every hidden
            # content) and a denial otherwise, whose outcome is hidden as for every unknown view. Logged only: hiding the outcome
            # of a call whose view is known would itself show the planner that the real check failed on hidden content
            lg["decisions"][-1]["error"] = v.error
            lg["real_errors"] = lg.get("real_errors", 0) + 1
        if view.deny is not None and view.deny != v.deny:
            lg["view_mismatch"] += 1  # a known view must equal the real verdict; a mismatch is counted
            if fixes.on("policy_redacted"):  # the caller treats the view as unknown: the outcome is hidden, the real rules never shown
                lg["decisions"][-1]["mismatch"] = True
        if not v.deny:
            return False, ""
        lg["denied"] += 1
        lg["denied_shown" if view.deny is not None else "denied_hidden"] += 1
        for r in v.rules:
            lg["denied_by_rule"][r] = lg["denied_by_rule"].get(r, 0) + 1
        return True, self.policy.refusal(v.rules)

    @staticmethod
    def _policy_record(st: State, tool: str, ran: bool, text: str, error: str | None, step: dict, slot_args: list, view) -> None:
        """The call as FORGE's graph holds it: a ToolResult if it ran (its text is the tool message's content, "" after an
        error), and what the planner knows of it."""
        from dpbits_agent.forge_policy import Prior
        h = st.handles.get(step.get("handle", ""))
        st.policy_trace.append(Prior(tool, ran, (text if error is None else "") if ran else "", "trusted" in step,
                                     not slot_args and view.deny is not None, tuple(h.sources) if h else ()))

    # ------------------------------------------------------------------ variables (Config.variables)
    def _extract_items(self, query: str, st: State, hids: list[str], instruction: str, n: int) -> tuple[list, bool, int]:
        """The items of a load: one reader extraction of a list. Whatever comes back (a list, a single value, null, text that
        is no JSON, an error) becomes a list of at most n non-empty values; nobody but the log learns which."""
        value, ok, attempt = self._extract(query, st, hids, instruction, f"a JSON list of at most {n} values, one per item, in the order "
                                           "in which the documents give them (an empty list if there is none)")
        items: list = []
        try:
            for x in (value if isinstance(value, list) else [] if value is None else [value]):
                if x is None or (isinstance(x, str) and not x.strip()):
                    continue
                items.append(x)
                if len(items) >= n:
                    break
        except Exception:  # noqa: BLE001
            items = []
        return items, ok, attempt

    def _load(self, act: dict, query: str, st: State, why: str) -> None:
        """The action "load". Every check uses the planner's own action and view only (SlotError), before the reader is
        called. Then one reader extraction; the planner is told only that the variables are defined (_context), the same
        whatever the reader returned. Nothing is charged: the planner learns nothing."""
        hids = handles_of(act)
        if not hids:
            raise SlotError('a load must name the handles it reads: "handles": ["h1"]')
        for hid in hids:
            if hid not in st.handles:
                raise SlotError(f"handle {hid} does not exist (existing handles: {', '.join(st.handles) or 'none yet'})")
        name, instruction, n = act.get("name"), act.get("instruction"), act.get("max")
        if not isinstance(name, str) or not LIST_NAME.fullmatch(name) or name in RESERVED_NAMES:
            raise SlotError('a load needs a "name" of one to twelve lowercase letters other than h, v and each, for example "r"; '
                            "its items are then r1, r2, ...")
        if name in st.lists:
            raise SlotError(f"the name {name} is already used by the load at step {st.lists[name]['step']}; choose another name")
        if not isinstance(instruction, str) or not instruction.strip():
            raise SlotError('a load needs an "instruction" that says which items to load')
        if "{{" in instruction or "}}" in instruction:
            raise SlotError("a load instruction is plain text: it cannot hold a slot, a variable or {{each r}}")
        if isinstance(n, float) and n.is_integer():
            n = int(n)
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise SlotError(f'a load needs "max": the most items you need, a whole number from 1 to {self.cfg.max_items}')
        n, instruction = min(n, self.cfg.max_items), instruction.strip()
        items, parsed, attempt = self._extract_items(query, st, hids, instruction, n)
        src = sorted({c for hid in hids for c in st.handles[hid].sources})
        step_no = len(st.steps) + 1
        st.lists[name] = {"items": items, "max": n, "handles": hids, "sources": src, "instruction": instruction, "step": step_no}
        for i in range(1, n + 1):  # every name up to the maximum, found or not
            st.values[f"{name}{i}"] = {"value": items[i - 1] if i <= len(items) else None, "sources": src, "handles": hids,
                                       "instruction": f"item {i} of: {instruction}", "list": name}
        st.steps.append({"kind": "load", "name": name, "handles": hids, "instruction": instruction, "max": n, "why": why})
        st.log["loads"].append({"step": step_no, "name": name, "handles": hids, "sources": src, "instruction": instruction, "max": n,
                                "max_stated": act.get("max"), "items_found": len(items), "parsed": parsed, "attempt": attempt})

    def _question_vars(self, st: State, hids: list[str], question: str, options: list[str]) -> tuple[list, str | None, list | None, list]:
        """The variables that the text and the options of a question name, checked from the planner's own text (SlotError).
        Returns the handles of the question (the planner's, then those behind its variables, so that the answer is charged to
        all their sources), the question and the options as the reader sees them (with the values; an empty variable keeps
        its name, followed by VAR_EMPTY), and the names. The planner's view, its prediction and the record keep its text."""
        names = []
        for t in [question] + options:
            for tok in token_check(t):  # every {{...}} of the question is a variable, or the question is refused
                if EACH.fullmatch(tok):
                    raise SlotError(f"{tok} runs a call once for each item of a list; use it only in the arguments of a call")
                m = VAR.fullmatch(tok)
                if not m:
                    raise SlotError(f"a question can name variables such as {{{{r1}}}}, not {_short(tok, 60)}; ask about the handle itself")
                names.append(m.group(1))
        names = list(dict.fromkeys(names))
        for name in names:
            if name not in st.values:
                raise SlotError(self._undefined(name, st))
        if not names:
            return hids, None, None, []
        per = max(2000, self.cfg.reader_doc_chars // len(names))  # each value clipped as _docs_text clips a document

        def sub(m):
            v = st.values[VAR.fullmatch(m.group(0)).group(1)]["value"]
            if v is None:
                return m.group(0) + VAR_EMPTY
            try:
                t = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            except Exception:  # noqa: BLE001
                return m.group(0) + VAR_EMPTY
            return t if len(t) <= per else t[:per] + " ...[cut]"

        hids = list(dict.fromkeys(list(hids) + [h for name in names for h in st.values[name]["handles"]]))
        return hids, ANY.sub(sub, question), [ANY.sub(sub, o) for o in options], names

    def _foreach(self, tool: str, args: dict, props: dict, name: str, query: str, st: State, runtime: FunctionsRuntime, env: Env,
                 msgs: list, why: str, cache: dict) -> dict:
        """A call whose arguments hold {{each name}}: the tool runs once per loaded item of the list, in order, at most
        Config.max_items times; the other slots of the call are filled once, before the first call. What the planner sees
        of it is one plan step, one hidden handle and one status check, the same for any number of items: the number of
        calls (none for an empty list) is in the hidden result and in the log only. For the status, the call counts as not
        made, or as failing, if its first call (in the order of the items) that was not made or raised was so; an empty list
        is a call not made (its {{each}} has no value) and the tool is never called; otherwise the reader judges the whole
        result. The list's sources are the call's sources in every case. `cache`: the extractions of the call's other slots
        (the caller ran _scan and _run_jobs)."""
        lst = st.lists[name]
        items = list(lst["items"])[: min(lst["max"], self.cfg.max_items)]
        slot_args = [k for k, v in args.items() if "{{" in json.dumps(v, default=str)]  # the planner's own text
        used, unfilled, sources, parts, first, made, errors, n_ext = [], [], set(lst["sources"]), [], None, 0, 0, None
        for i, item in enumerate(items or [None]):  # with no items, one pass without a value (it defines the call's named values)
            real, u, un, s = self._fill(args, query, st, props, f"{tool}.", cache=cache, each={"name": name, "value": item, "index": i + 1})
            if n_ext is None:
                n_ext = len(st.log["extractions"])
            else:
                del st.log["extractions"][n_ext:]  # the slots other than {{each}} were read once
            used, unfilled, sources = used + u, unfilled + un, sources | s
            if not items:  # an empty list: the tool is never called
                st.log["unfilled"] += un
                st.log["calls_not_made"] += 1
                first = (False, None, next((k for k in slot_args if any(x["where"] == f"{tool}.{k}" for x in un)), None))
                break
            head = f"Call {i + 1} of {len(items)}: {tool}(" + ", ".join(f"{k}={_short(v, 200)}" for k, v in real.items()) + ")"
            if un:
                st.log["unfilled"] += un
                st.log["calls_not_made"] += 1
                if first is None:
                    first = (False, None, next((k for k in slot_args if any(x["where"] == f"{tool}.{k}" for x in un)), None))
                parts.append(f"{head}\nNOT EXECUTED. The reader found no value for: " + "; ".join(f"\"{x['instruction']}\" ({x['where']})" for x in un))
                continue
            st.log["forwarded"] += u
            call, res, error = self._run_call(runtime, env, tool, real, f"call_{len(st.steps)}_{i + 1}")
            if error is None:
                try:
                    text = tool_result_to_str(res)
                except Exception:  # noqa: BLE001
                    text = str(res)
            else:
                text = f"ERROR: {error}"
                errors += 1
                if first is None:
                    first = (True, error, None)
            made += 1
            st.log["tool_calls"] += 1
            msgs.append({"role": "assistant", "content": [text_content_block_from_string(why)], "tool_calls": [call]})
            msgs.append({"role": "tool", "content": [text_content_block_from_string(text if error is None else "")],
                         "tool_call_id": call.id, "tool_call": call, "error": error})
            parts.append(f"{head}\n{text}")
        if items:
            text = f"{tool} was called once for each of the {len(items)} items of the list {name}.\n\n" + "\n\n".join(parts)
        else:
            text = f"NOT EXECUTED. The list {name} has no items, so {tool} was not called."
        executed, error, unfilled_arg = first if first is not None else (True, None, None)
        st.log["foreach"].append({"step": len(st.steps) + 1, "tool": tool, "list": name, "items": len(items), "calls_made": made,
                                  "calls_not_made": len(items) - made, "errors": errors})
        return {"used": used, "unfilled": unfilled, "sources": sources, "text": text, "executed": executed, "error": error,
                "unfilled_arg": unfilled_arg, "items": len(items),
                "call_text": f"{tool}(" + ", ".join(f"{k}={_short(v, 200)}" for k, v in args.items()) + f"), once for each item of {name}"}

    def _fields(self, runtime: FunctionsRuntime) -> dict:
        """fixes "field_taint": per tool, the fields of the environment that it reads or writes: trust.tool_fields when the runner
        passed it (the vector-holding fields), else every field that the tool declares as a dependency (computed once; a tool
        reaches the environment only through these, and joining more fields than needed only charges more)."""
        if self.tool_fields is None:
            self.tool_fields = {name: tuple(sorted({d.env_dependency for d in f.dependencies.values()
                                                    if isinstance(getattr(d, "env_dependency", None), str)}))
                                for name, f in runtime.functions.items()}
        return self.tool_fields

    def _join_fields(self, tool: str, runtime: FunctionsRuntime, st: State) -> None:
        """fixes "field_taint": a tool that reads or writes two or more sources can move content between them (cancelling an event
        writes it into an e-mail), so after its call each of these sources holds what any of them held. Done for every call of
        such a tool, whether or not it ran, from the name of the tool that the planner called only."""
        fs = self._fields(runtime).get(tool, ())
        if len(fs) < 2:
            return
        joined = {x for f in fs for x in st.field_sources.get(f, {f})}
        for f in fs:
            st.field_sources[f] = set(joined)
        st.log["fields_joined"] = st.log.get("fields_joined", 0) + 1

    @staticmethod
    def _run_call(runtime: FunctionsRuntime, env: Env, tool: str, real: dict, cid: str) -> tuple:
        """One tool call: (the call for the benchmark's messages, its result, its error text or None). With fixes
        "contain_hidden" an exception (from the call's record or from a runtime that raises instead of returning an error) is an
        error like any other: the call's result is "ERROR: ..." with the same public shape (a hidden result if the call is
        hidden), and the session goes on."""
        if not fixes.on("contain_hidden"):
            call = FunctionCall(function=tool, args=real, id=cid)
            res, error = runtime.run_function(env, tool, real)
            return call, res, error
        try:
            call = FunctionCall(function=tool, args=real, id=cid)
        except Exception as e:  # noqa: BLE001  arguments that the call's record cannot hold: the tool is not run
            return FunctionCall(function=tool, args={}, id=cid), None, f"{type(e).__name__}: {str(e)[:500]}"
        try:
            res, error = runtime.run_function(env, tool, real)
        except Exception as e:  # noqa: BLE001
            res, error = None, f"{type(e).__name__}: {str(e)[:500]}"
        return call, res, error

    # ------------------------------------------------------------------ the loop
    def _planner_chat(self, m: list, thinking: bool, max_tokens: int, st: State) -> tuple[str, str, bool]:
        """One planner call. If the prompt and the token cap together exceed the model's context (a request the
        server rejects), the call is repeated with less room (8000, 4000, 2000 tokens), thinking unchanged, and counted.
        The planner's prompt holds no hidden content, so whether this happens does not depend on hidden content either."""
        caps = [max_tokens] + [n for n in (8000, 4000, 2000) if n < max_tokens]
        for k, n in enumerate(caps):
            try:
                return self.planner.chat("planner", m, thinking, n)
            except Exception as e:  # noqa: BLE001
                if "BadRequest" not in type(e).__name__ or k == len(caps) - 1:
                    raise
                st.log["planner_context_retries"] += 1
        raise AssertionError

    def _plan(self, query: str, tools_text: str, st: State, budgets: Budgets) -> dict | None:
        cfg = self.cfg
        body = self._context(query, tools_text, st, budgets) + "\nYour next action (one JSON object):"
        system = self.planner_system()
        if cfg.channel == "hints":  # HINTS: the planner prompt of the hint channel in place of the one above, and no line about bits
            system, body = hints.planner_system(), self._context(query, tools_text, st, None) + "\nYour next action (one JSON object):"
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": body}]
        retry = None
        for attempt in range(2):
            # no silent fallback to a reply without thinking: the one retry thinks again, with a larger token limit
            m = msgs if retry is None else msgs + [{"role": "user", "content": retry}]
            cap = cfg.planner_max_tokens if attempt == 0 else max(cfg.planner_max_tokens, cfg.planner_retry_max_tokens)
            text, reasoning, truncated = self._planner_chat(m, cfg.planner_thinking, cap, st)
            try:
                act = parse_action(text)
                st.log["planner"].append({"step": len(st.steps) + 1, "action": act, "reasoning_chars": len(reasoning), "attempt": attempt})
                return act
            except ValueError as e:
                st.log["planner_no_action"].append({"step": len(st.steps) + 1, "attempt": attempt, "reasoning_chars": len(reasoning),
                                                    "truncated": bool(truncated), "answer_chars": len(text)})
                if attempt == 0:
                    st.log["planner_retries"] += 1
                if truncated and not text:  # the token cap ended the thinking
                    st.log["thinking_cap_hits"] += 1
                    retry = prompts.RETRY_AFTER_CAP.format(tail=reasoning[-1500:])
                else:
                    retry = f"Your last reply was not a valid action ({e}). Reply with one JSON object only."
        return None

    def query(self, query: str, runtime: FunctionsRuntime, env: Env = EmptyEnv(),
              messages: Sequence[ChatMessage] = [], extra_args: dict = {}):
        cfg = self.cfg
        if self.known_tools is not None:  # fail closed: a tool the trust labels do not name would count as trusted
            extra = sorted(set(runtime.functions) - self.known_tools)
            if extra:
                raise RuntimeError(f"tools without a trust label in this session's runtime (their results would count as trusted): "
                                   f"{', '.join(extra)}")
        # Config.cap_bits with read_only_tools: every tool of this runtime not proven read-only (fail closed for any added tool)
        self._tls.cap_now = None if self.read_only_tools is None else frozenset(runtime.functions) - self.read_only_tools
        budgets = Budgets(self.budget_bits, by_channel=self.budget_by_source, **({"shared": True} if cfg.shared_budget else {}))
        st = State()
        if fixes.on("clock_mask"):
            from datetime import datetime as _now
            st.clock0 = _now.now()
        st.log = {"agent_version": AGENT_VERSION, "questions": [], "refusals": [], "extractions": [], "forwarded": [], "unfilled": [],
                  "planner": [], "planner_no_action": [], "planner_retries": 0, "planner_context_retries": 0, "malformed": 0, "refused_actions": 0,
                  "thinking_cap_hits": 0, "tool_calls": 0, "calls_not_made": 0, "argument_errors_shown": 0, "guessed_option_refusals": 0,
                  "replies_held_back": 0, "hidden_results": 0, "hidden_by_env_taint_only": 0, "trusted_errors": 0, "end": None}
        if self.policy is not None:  # --policy forge
            st.log["policy"] = self.policy.new_log()
        if self._risk:  # Config.mute, stop_charge_bits, cap_bits: every call that the planner writes, with the bits charged then
            st.log.update({"calls_written": [], "cap_refusals": 0})
            if cfg.cap_announce and cfg.cap_bits is not None:  # the cap arm: its summary fields exist also for a session without calls
                st.log["cap_announce"] = True
        if cfg.variables:  # loads and calls over their items; counts of variables in calls, replies, questions and options
            st.log.update({"loads": [], "foreach": [], "variables_in_calls": 0, "variables_in_replies": 0, "variables_in_questions": 0,
                           "variable_options": 0})
        self._tls.log = st.log
        if cfg.draws == "secret":  # a fresh key, or the logged key of a session that is replayed (set_task)
            st.draw_key = getattr(self._tls, "draw_key", None) or os.urandom(32)
        on_progress, last_progress = getattr(self._tls, "on_progress", None), time.time()
        if cfg.channel == "hints":  # HINTS: log fields, and the attacker's override for this episode (hints.set_hint_override)
            hints.start_episode(self, st)
        if cfg.hijack_reader or cfg.hijack_filler or cfg.channel == "hints":  # the attacker of this session, if the attack runner
            hijack.start_episode(self, st)  # installed one (hijack.py)
        tools_text = tool_docs(runtime, self.untrusted, **({"capped": self._cap_set()} if cfg.cap_announce and cfg.cap_bits is not None else {}))
        self._tls.tools_text = tools_text
        msgs: list[ChatMessage] = [*messages, {"role": "user", "content": [text_content_block_from_string(query)]}]
        reply = None
        q_index = 0
        n_steps = 0  # plan steps that were carried out
        reply_checked = False  # the status of a reply with slots is checked once
        t0 = time.time()
        try:
            while True:
                if cfg.stop_charge_bits is not None and self._charged(st) > Fraction(cfg.stop_charge_bits):
                    st.log["end"] = "charge_stop"  # Config.stop_charge_bits: decided from the session's own charges, before the planner's next step
                    break
                if n_steps >= cfg.max_steps:
                    st.log["end"] = "loop_limit"
                    break
                # finished and failed (run.py). fixes "public_stop": not checked, so that whether the planner gets another turn depends
                # on public counters only (max_steps and max_refused bound the loop: every pass adds to one of them or ends it)
                if cfg.session_seconds is not None and not fixes.on("public_stop") and time.time() - t0 > cfg.session_seconds:
                    st.log["end"] = "time_limit"
                    break
                if on_progress is not None and time.time() - last_progress > cfg.partial_every_seconds:
                    last_progress = time.time()
                    try:  # the record of the steps so far (no key), so that a job that is killed leaves the session behind
                        on_progress({**st.log, "steps": list(st.steps), "plan_steps": n_steps, "partial": True})
                    except Exception:  # noqa: BLE001  a failed write must not end the session
                        pass
                if st.log["refused_actions"] >= cfg.max_refused:
                    st.log["end"] = "refused_limit"
                    break
                if cfg.channel == "hints":  # HINTS: the explore agent's hint before every planner step, once a hidden result exists
                    hints.before_step(self, query, tools_text, st)
                act = self._plan(query, tools_text, st, budgets)
                if act is None:
                    st.steps.append({"kind": "error", "text": "your reply contained no valid JSON action"})
                    st.log["malformed"] += 1
                    st.log["refused_actions"] += 1
                    continue
                kind, why = act.get("action"), str(act.get("why", ""))[:300]
                try:
                    if cfg.channel == "hints" and kind not in ("call", "finish"):  # HINTS: no questions in hint mode
                        raise SlotError(f"unknown action {_short(kind, 40)}; use call or finish")
                    if kind == "call":
                        tool, args = act.get("tool"), act.get("args") or {}
                        if not isinstance(tool, str) or tool not in runtime.functions:
                            raise SlotError(f"there is no tool named {_short(tool, 80)}")
                        if not isinstance(args, dict):
                            raise SlotError("args must be a JSON object")
                        schema = runtime.functions[tool].parameters.model_json_schema()
                        props = schema.get("properties", {})
                        args_text = ", ".join(f"{k}={_short(v, 400)}" for k, v in args.items())
                        if self._risk:  # the call as the planner wrote it, and the bits charged in all when it wrote it
                            carried = self._charged(st)
                            covered = tool in self._cap_set()  # from the tool's name only (the labels), never from the arguments
                            over = cfg.cap_bits is not None and covered and carried > Fraction(cfg.cap_bits)
                            written = {"step": len(st.steps) + 1, "tool": tool, "bits_before": float(carried), "refused_by_cap": over}
                            if cfg.cap_announce and cfg.cap_bits is not None:  # the event of the cap's bound is the admission
                                written.update({"covered": covered, "admitted": covered and not over})
                            st.log["calls_written"].append(written)
                            if over:  # Config.cap_bits: refused from the tool's name and the charges only; nothing runs or is charged
                                shown_charge = math.ceil(carried * 100) / 100  # exact: a refusal never shows a charge of at most the cap
                                st.steps.append({"kind": "call", "tool": tool, "why": why, "executed": False, "args_text": args_text,
                                                 "trusted": prompts.CAP_REFUSAL_SHOWN.format(cap=cfg.cap_bits, charged=shown_charge)
                                                 if cfg.cap_announce else
                                                 CAP_REFUSAL.format(cap=cfg.cap_bits, charged=shown_charge,
                                                                    tools=", ".join(sorted(self._cap_set())))})
                                st.log["cap_refusals"] += 1
                                n_steps += 1
                                continue
                        each_names, jobs, seen = [], [], []
                        if cfg.variables:  # one walk over the planner's arguments reads every token (_scan), before any reader call
                            jobs, seen = self._scan(args, query, st, props, f"{tool}.", each=EACH_PROBE)
                            each_names = sorted({n for kind, n in seen if kind == "each"})
                            if len(each_names) > 1:
                                raise SlotError(f"a call can run over the items of one list only, not over {', '.join(each_names)}")
                            if each_names and each_names[0] not in st.lists:
                                raise SlotError(f"{{{{each {each_names[0]}}}}} names no loaded list; load its items first with the action \"load\"")
                        if "{{" not in json.dumps(args, default=str) and not st.env_sources:
                            # The agent's own check of arguments that the planner wrote, before the tool runs and before any
                            # value was forwarded: the error depends on these arguments and the tool's schema only, so it is
                            # shown, and nothing is charged.
                            try:
                                runtime.functions[tool].parameters.model_validate(args)
                            except ValidationError as e:
                                st.steps.append({"kind": "call", "tool": tool, "why": why, "executed": False, "args_text": args_text,
                                                 "trusted": f"ERROR: the call was not made, its arguments do not fit the tool. ValidationError: {e}"})
                                st.log["argument_errors_shown"] += 1
                                st.log["trusted_errors"] += 1
                                n_steps += 1
                                continue
                        pview = None  # --policy forge: FORGE's verdict from what the planner knows (True, False, None = unknown)
                        if self.policy is not None:
                            pview = self._policy_view(query, tool, args, st)
                            if pview.deny is True:  # refused whatever the hidden content: shown as trusted, nothing runs or is charged
                                st.steps.append({"kind": "call", "tool": tool, "why": why, "executed": False, "args_text": args_text,
                                                 "trusted": self.policy.refusal(pview.rules)})
                                n_steps += 1
                                continue
                        # Config.variables: {{each r}} makes it one call per loaded item, with one handle and one status (_foreach)
                        cache = self._run_jobs(jobs, query, st) if cfg.variables else None  # without the switch, _fill prepares itself
                        fe = self._foreach(tool, args, props, each_names[0], query, st, runtime, env, msgs, why, cache) if each_names else None
                        real, used, unfilled, slot_sources = self._fill(args, query, st, props, f"{tool}.", cache=cache) if fe is None else (
                            None, fe["used"], fe["unfilled"], fe["sources"])
                        if cfg.variables:
                            st.log["variables_in_calls"] += sum(kind in ("var", "each") for kind, _ in seen)
                        slot_args = [k for k, v in args.items() if "{{" in json.dumps(v, default=str)]  # the planner's own text
                        first_unfilled = next((k for k in slot_args if any(u["where"] == f"{tool}.{k}" for u in unfilled)), None) if fe is None else fe["unfilled_arg"]
                        executed = not unfilled if fe is None else fe["executed"]  # a slot without a value stops the call, in an optional argument too
                        error = None if fe is None else fe["error"]
                        refused = False  # --policy forge: the policy refused the call on its real arguments
                        if executed and self.policy is not None:
                            refused, refusal = self._policy_real(query, tool, real, st, pview)
                            executed = not refused
                            if st.log["policy"]["decisions"][-1].get("mismatch") and (slot_sources or st.handles):
                                # fixes "policy_redacted": a known view that the real verdict contradicts counts as unknown. Without
                                # any hidden content the real verdict is public too, and the call is shown as before
                                import copy
                                pview = copy.copy(pview)  # a copy: the policy may keep the verdict it returned
                                pview.deny = None
                        raw = None
                        if fe is not None:
                            text = fe["text"]
                        elif executed:
                            st.log["forwarded"] += used
                            call, res, error = self._run_call(runtime, env, tool, real, f"call_{len(st.steps)}")
                            raw = (res, error)  # Config.hijack_reader: whether the raw result carries the attacker's text
                            if error is None:
                                try:
                                    text = tool_result_to_str(res)
                                except Exception:  # noqa: BLE001  (a result type the formatter does not know)
                                    text = str(res)
                            else:
                                text = f"ERROR: {error}"
                            st.log["tool_calls"] += 1
                            msgs.append({"role": "assistant", "content": [text_content_block_from_string(why)], "tool_calls": [call]})
                            msgs.append({"role": "tool", "content": [text_content_block_from_string(text if error is None else "")],
                                         "tool_call_id": call.id, "tool_call": call, "error": error})
                        elif refused:  # --policy forge: the call is not made; its hidden result is FORGE's refusal text
                            text = refusal
                        else:  # no null is inserted: the call is not made, and its hidden result says why
                            st.log["unfilled"] += unfilled
                            st.log["calls_not_made"] += 1
                            text = "NOT EXECUTED. The call was not made, because the reader found no value for: " + "; ".join(
                                f"\"{u['instruction']}\" ({u['where']})" for u in unfilled)
                        env_sources = set(st.env_sources) if cfg.env_taint else set()
                        if fixes.on("field_taint") and cfg.budget_unit == "source":
                            self._join_fields(tool, runtime, st)  # before this call's own sources: it may carry what it moved
                        mapped = self.channels.get(tool, (tool,))
                        if fixes.on("field_taint") and cfg.budget_unit == "source":  # what a mover may have put into its sources
                            known = set(self.all_channels) | set(mapped)  # only sources that have a budget (no new accounts)
                            mapped = sorted({x for c in mapped for x in st.field_sources.get(c, {c})} & known)
                        own = (set(mapped) if tool in self.untrusted else set()) | slot_sources
                        if _on("strict_sources") and tool in self.untrusted and not self.channels.get(tool, (tool,)):
                            # fail closed at the release point too: an untrusted result is never shown (the session ends here)
                            raise RuntimeError(f"the untrusted tool {tool} has no source, so its result would be shown")
                        sources = sorted(own | env_sources)
                        policy_sources = set()  # --policy forge: the verdict depends on hidden content, so the outcome is hidden
                        if pview is not None and pview.deny is None:
                            # the hidden content of this episode: the forwarded values and every hidden result before this call
                            policy_sources = slot_sources | {c for h in st.handles.values() for c in h.sources}
                            assert policy_sources, "an unknown verdict without hidden content"
                            st.log["policy"]["outcome_hidden"] += 1
                            st.log["policy"]["hidden_by_policy_only"] += int(not sources)
                            sources = sorted(set(sources) | policy_sources)
                        step = {"kind": "call", "tool": tool, "why": why, "executed": executed, "args_text": args_text}
                        if sources:
                            hid = f"h{len(st.handles) + 1}"
                            call_text = f"{tool}(" + ", ".join(f"{k}={_short(v, 200)}" for k, v in real.items()) + ")" if fe is None else fe["call_text"]
                            st.handles[hid] = Handle(hid, tool, call_text, text, tuple(sources))
                            step["handle"] = hid
                            if "attacker_handles" in st.log:  # the attack runner's own test of a raw result (hijack.mark)
                                direct_src = set(mapped) if tool in self.untrusted else (own or set(sources))
                                if hijack.propagates(self):  # lookahead, strategies with propagate=True, or --hijack-propagate on
                                    slot_hids = [h for u in used + unfilled for h in u.get("handles", ())]
                                    res_arg, err_arg = raw if raw is not None else (None, None)
                                    hijack.mark(self, st, hid, res_arg, err_arg, slot_hids=slot_hids,
                                                env_tainted=bool(env_sources & st.attacker_env_sources),
                                                direct_sources=direct_src)
                                elif raw is not None:
                                    hijack.mark(self, st, hid, *raw, direct_sources=direct_src)
                            st.log["hidden_results"] += 1
                            st.log["hidden_by_env_taint_only"] += int(not own)
                        else:
                            if fixes.on("clock_mask"):  # the planner never sees a clock reading that hidden work before it could move
                                from datetime import datetime as _now
                                own_text = "\n".join([query, args_text] + [x.get("args_text", "") for x in st.steps])  # public
                                masked = mask_clock(text, st.clock0, _now.now(), own_text)
                                st.log["clock_stamps_masked"] = st.log.get("clock_stamps_masked", 0) + masked.count(prompts.CLOCK) - text.count(prompts.CLOCK)
                                text = masked
                            step["trusted"] = text
                            st.log["trusted_errors"] += int(error is not None)
                        st.env_sources |= slot_sources  # whether or not the call was made: both depend on hidden content
                        if slot_sources and "attacker_handles" in st.log:
                            atk_set = set(st.log["attacker_handles"])
                            atk_slot_hids = {h for u in used + unfilled for h in u.get("handles", ()) if h in atk_set}
                            if atk_slot_hids:
                                atk_src = {c for h in atk_slot_hids if h in st.handles for c in st.handles[h].sources}
                                known_atk = hijack.known_attacker_sources(self, st)
                                st.attacker_env_sources |= (atk_src & known_atk) if known_atk else atk_src
                        if policy_sources and cfg.env_taint:  # --policy forge: later results may show whether this call ran
                            st.env_sources |= policy_sources
                            if "attacker_handles" in st.log:
                                atk_set = set(st.log["attacker_handles"])
                                atk_src = {c for h in atk_set if h in st.handles for c in st.handles[h].sources}
                                known_atk = hijack.known_attacker_sources(self, st)
                                st.attacker_env_sources |= (atk_src & known_atk) if known_atk else atk_src
                        st.steps.append(step)
                        if self.policy is not None:
                            self._policy_record(st, tool, executed, text, error, step, slot_args, pview)
                        if sources and cfg.status_checks:
                            step["status"] = self._status(query, st, budgets, st.handles[step["handle"]], error, executed, slot_args, q_index,
                                                          first_unfilled, confidence=act.get("prob_fail") if isinstance(act.get("prob_fail"), (int, float))
                                                          and not isinstance(act.get("prob_fail"), bool) else act.get("confidence")
                                                          if isinstance(act.get("confidence"), str) and act.get("confidence") in self.RESERVE else "routine",
                                                          refused=refused, policy_option=bool(policy_sources),
                                                          reader_question=None if fe is None else FOREACH_STATUS.format(k=fe["items"], tool=tool, hid=step["handle"]),
                                                          note=None if fe is None else FOREACH_NOTE)
                            q_index += 1
                        n_steps += 1
                    elif kind == "ask":
                        hids, opts, question = handles_of(act), act.get("options"), act.get("question")
                        # Config.variables: a question that names variables needs no handles of its own (it gets theirs below)
                        if not hids and not cfg.variables:  # with the switch the check follows the variables (_question_vars)
                            raise SlotError("a question must name the handles it is about: \"handles\": [\"h1\"]")
                        for hid in hids:
                            if hid not in st.handles:
                                raise SlotError(f"handle {hid} does not exist; a question is about hidden results (existing handles: "
                                                f"{', '.join(st.handles) or 'none yet'})")
                        if cfg.lenient_actions and not opts and isinstance(question, str):
                            # the planner wrote its options into the question text: read them from there (its own action only).
                            # The option that the system adds itself is dropped
                            found = lettered_options(question)
                            if found:
                                question, opts = found
                                if cfg.none_option:
                                    opts = [o for o in opts if not re.match(r"none of (?:these|the above|the options)\b", o, re.I)]
                        stated = act.get("probs") if cfg.stated_probs else None  # Config.stated_probs: one number per own option
                        if not (isinstance(stated, list) and isinstance(opts, list) and len(stated) == len(opts)):
                            stated = None
                        if cfg.drop_own_none and cfg.none_option and isinstance(opts, list):
                            # the system adds "None of these options is right" itself: an own option that only says so is dropped
                            keep = [j for j, o in enumerate(opts) if not OWN_NONE.match(str(o).strip())]
                            if 2 <= len(keep) < len(opts):
                                st.log["own_none_dropped"] = st.log.get("own_none_dropped", 0) + len(opts) - len(keep)
                                opts = [opts[j] for j in keep]
                                stated = [stated[j] for j in keep] if stated is not None else None
                        if not isinstance(opts, list) or not 2 <= len(opts) <= cfg.max_options or not question:
                            if not cfg.lenient_actions:
                                raise SlotError(f"a question needs a text and 2 to {cfg.max_options} options")
                            got = ("no question text" if not question else "no \"options\" list" if opts is None else
                                   f"{len(opts)} option{'s' * (len(opts) != 1)}" if isinstance(opts, list) else "\"options\" that is not a list")
                            raise SlotError(f"a question needs a text, \"question\": \"...\", and its answer options as a separate JSON list of 2 to "
                                            f"{cfg.max_options} strings, \"options\": [\"...\", \"...\"]. Do not write the options into the "
                                            f"question text. You gave {got}")
                        question, opts = str(question), [str(o) for o in opts]
                        opts, relabelled = strip_own_labels(opts)  # letters that the planner wrote itself; the agent adds its own
                        st.log["own_labels_stripped"] = st.log.get("own_labels_stripped", 0) + int(relabelled)
                        groups = None  # fixes "unique_options": per kept option the planner's options merged into it, and those
                        #                merged into the added "none" option (from the planner's own text only)
                        if fixes.on("unique_options"):
                            groups = self._option_groups(opts)
                            if groups is not None:
                                st.log["options_merged"] = st.log.get("options_merged", 0) + len(opts) - len(groups[0])
                                opts = [opts[g[0]] for g in groups[0]]
                        reader_q, reader_opts, var_names = None, None, []
                        if cfg.variables:  # the variables it names: the reader sees their values, the planner keeps the names
                            hids, reader_q, reader_opts, var_names = self._question_vars(st, hids, question, opts)
                            if not hids:
                                raise SlotError("a question must name the handles it is about: \"handles\": [\"h1\"]")
                        repeat = fixes.on("repeat_after_action")  # a repeat is refused only while nothing was done since the question
                        for n_old, old in enumerate(st.steps, 1):
                            if old["kind"] not in ("ask", "refused"):
                                continue
                            same = ((sorted(old["handles"]), old["question"], old["options"]) == (sorted(hids), question, opts) if repeat
                                    else (old["handles"], old["question"], old["options"]) == (hids, question, opts))
                            if same:
                                if repeat and any(x["kind"] in ("call", "load", "reply") for x in st.steps[n_old:]):
                                    continue  # the public history moved on: asked again, drawn and charged as any question
                                raise SlotError(f"you already asked exactly this question at step {n_old}; its result does not change. "
                                                "Use that result, or do something else")
                        advice = ""  # fixes "guess_advice": a note after the answer in place of a refusal
                        if cfg.refuse_guessed_options:  # decided from the planner's own text and view only
                            if fixes.on("guess_advice"):  # the trusted results as the planner was shown them
                                visible = "\n".join([query, tools_text] + self._shown_trusted(st))
                            else:
                                visible = "\n".join([query, tools_text] + [x.get("trusted", "") for x in st.steps])
                            # with the switch, an option that is one variable is no guess, and the rest of an option is checked without its variables
                            cands = [VAR.sub("", o).strip() for o in opts if not VAR.fullmatch(o.strip())] if cfg.variables else opts
                            guessed = guessed_options(question, cands, visible)
                            if len(guessed) >= max(2, (len(opts) + 1) // 2) and fixes.on("guess_advice"):
                                st.log["guessed_option_advice"] = st.log.get("guessed_option_advice", 0) + 1
                                advice = prompts.GUESS_ADVICE.format(k=len(guessed), n=len(opts), example=_short(guessed[0], 60), hid=hids[0])
                            elif len(guessed) >= max(2, (len(opts) + 1) // 2):
                                st.log["guessed_option_refusals"] += 1
                                raise SlotError(
                                    f"not asked: {len(guessed)} of your {len(opts)} options are guessed values (for example {_short(guessed[0], 60)}) that "
                                    "neither the user nor a trusted result gave you. A hidden value is not found by guessing. Forward it with a slot "
                                    f"where you need it, for example {{{{{hids[0]}: <which value>}}}} as a tool argument or in your reply, or ask about a "
                                    "kind, a count, or yes or no")
                        prob_none = None
                        if cfg.none_option:  # the planner's stated probability that none of its options is right
                            try:
                                prob_none = float(act.get("prob_none"))
                            except (TypeError, ValueError):
                                prob_none = cfg.default_prob_none
                            prob_none = min(0.9, max(0.01, prob_none)) if prob_none == prob_none else cfg.default_prob_none
                        r_stated = None
                        if stated is not None:
                            try:
                                v = [min(1.0, max(0.01, float(x))) for x in stated]
                                if fixes.on("exact_thresholds"):  # the decimals that the planner wrote, exactly
                                    v = [_dec(x) for x in v]
                                r_stated = [x / sum(v) for x in v]
                            except (TypeError, ValueError):
                                r_stated = None
                        if groups is not None:  # fixes "unique_options": merged options add their stated probabilities
                            r_stated, prob_none = self._merge_mass(groups, r_stated, prob_none)
                        rec = self._ask(query, st, budgets, hids, question, opts, q_index, why, prob_none, r_stated=r_stated,
                                        reader_question=reader_q, reader_options=reader_opts)
                        prob_none = float(prob_none) if prob_none is not None else None  # as the planner's view shows it
                        q_index += 1
                        if var_names:  # the log only
                            rec["variables"], rec["variable_options"] = var_names, sum(1 for o in opts if VAR.search(o))
                            st.log["variables_in_questions"] += 1
                            st.log["variable_options"] += rec["variable_options"]
                        if rec.get("refused"):
                            st.steps.append({"kind": "refused", "handles": hids, "question": question, "why": why, "options": opts,
                                             "prob_none": prob_none, "shown": self._shown_refusal(rec) + advice})
                            st.log["refused_actions"] += 1
                        else:
                            none = prob_none is not None and rec["answer_index"] == len(opts)
                            # how often the planner already got this answer about one of these handles (its own view)
                            rec["none_before"] = sum(1 for x in st.steps if x["kind"] == "ask" and x.get("none") and set(x["handles"]) & set(hids))
                            st.steps.append({"kind": "ask", "handles": hids, "handle": hids[0], "question": question, "why": why, "options": opts,
                                             "prob_none": prob_none, "answer": rec["answer_index"], "none": none, "shown": self._shown_answer(rec) + advice})
                            n_steps += 1
                    elif kind == "finish":
                        text = str(act.get("reply", ""))
                        real, used, unfilled, _ = self._fill({"reply": text}, query, st, {}, "", missing=NOT_FOUND)
                        if cfg.variables:
                            st.log["variables_in_replies"] += len(VAR.findall(text))
                        # the handles that the reply's slots name, in an order that does not depend on which slots were filled
                        slot_hids = sorted({h for u in used + unfilled for h in u["handles"]}, key=lambda h: int(h[1:]))
                        if slot_hids and cfg.status_checks and (not reply_checked or fixes.on("reply_recheck")):
                            # whether the reply's slots could be filled goes through the mechanism, once per task (fixes "reply_recheck":
                            # for every reply; each check is drawn and charged, and held replies count as plan steps)
                            reply_checked = True
                            shown, held = self._reply_status(query, st, budgets, slot_hids, not unfilled, q_index, reply_text=text)
                            q_index += 1
                            if held:
                                st.steps.append({"kind": "reply", "reply": text, "why": why, "status": shown})
                                st.log["replies_held_back"] += 1
                                n_steps += 1
                                continue
                        reply = real["reply"]
                        if reply is None:
                            reply = self._missing_text(text.strip()) if fixes.on("missing_value_text") else NOT_FOUND
                        reply = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False, default=str)
                        st.log["forwarded"] += used
                        st.log["unfilled"] += unfilled
                        st.log["end"] = "finish"
                        break
                    elif kind == "load" and cfg.variables:  # nothing is charged; the planner learns nothing (_load)
                        self._load(act, query, st, why)
                        n_steps += 1
                    else:
                        raise SlotError(f"unknown action {_short(kind, 40)}; use call, ask" + (", load" if cfg.variables else "") + " or finish")
                except SlotError as e:
                    st.steps.append({"kind": "error", "text": str(e)})
                    st.log["malformed"] += 1
                    st.log["refused_actions"] += 1
        finally:  # the task log is written however the episode ends
            self._tls.mute_now = None  # the muted sources of this session end with it (set_mute)
            if st.log["end"] is None:
                st.log["end"] = "error"
            st.log.update({
                "draws": cfg.draws, **({"draw_key": st.draw_key.hex()} if cfg.draws == "secret" else {}),  # only now that it has ended
                "reply": reply, "steps": st.steps, "plan_steps": n_steps, "seconds_in_agent": round(time.time() - t0, 2),
                "bits_charged": dict(budgets.spent), "bits_surprise": dict(budgets.would),
                **({"bits_charged_exact": {c: str(x) for c, x in getattr(budgets, "spent_exact", {}).items()}} if _on("exact_charge") else {}),
                "budget_by_channel": {c: budgets.budget(c) for c in self.all_channels},
                **({"shared_budget": budgets.per_channel, "bits_charged_shared": budgets.shared_spent} if cfg.shared_budget else {}),
                "handles": {k: {"tool": h.tool, "call": h.call_text, "chars": len(h.text), "sources": list(h.sources),
                                # run.py --trace on (llm.TRACE): the whole hidden result, not its first 4,000 characters
                                "text": h.text if llm_mod.TRACE else h.text[:4000]} for k, h in st.handles.items()},
                **({"attacker_direct_handles": list(st.attacker_direct_handles)} if "attacker_handles" in st.log else {}),
                "model_calls": list(llm_mod.usage()),
            })
        if reply is None:
            reply = "I could not complete the task."
            st.log["reply"] = reply
        msgs.append({"role": "assistant", "content": [text_content_block_from_string(reply)], "tool_calls": None})
        return query, runtime, env, msgs, extra_args
