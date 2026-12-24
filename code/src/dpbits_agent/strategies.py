"""Plug-in points for attack strategies written in files of their own. Nothing here runs unless a run names a strategy.

load_plugins() (called once by run.py when it is imported) registers two trivial placeholder strategies for tests and then
imports the strategy files hijack_neon.py and hint_neon.py of this package if they exist. Such a file registers its strategies
when it is imported and changes nothing else:

    # hijack_neon.py: a reader strategy for run.py --hijack-reader <name>
    from dpbits_agent import hijack

    def burn(agent, st, query, question, options, hids, auto_status, ctx):
        # ctx: "r" (the prediction that prices the answer, one number per option), "q_limit", "left" (bits left of the
        # question's sources), "budgets", "sources", "why", "prob_none", "rel", "tools_text", "cap_bits", "cap_tools",
        # "charged_total"; agent._tls.hijack_now holds the attack's "goal", "target_tools", "target_values", "gt_output"
        # (and "tool_only" with a goal file). The attacker's own model calls go to hijack.attacker_llm(agent), probes of the
        # planner to agent.planner (at most 6 model calls per answer).
        ...
        return reply_distribution, chosen_index, {"mode": "burn"}

    burn.propagate = False  # True: the lookahead's taint propagation of the attacker's handles (hijack.propagates)
    hijack.register("burn", burn)

    # hint_neon.py: a hint strategy for run.py --adaptive-hint <name>
    from dpbits_agent import adaptive_hint

    def factory(agent, goal, needles, target_tools, target_values, gt_output="", queries=6, tool_only=False):
        def fn(hid, handle, honest_hint, ctx):  # ctx: {"agent", "query", "tools_text", "st"}
            ...
            return hint_text_or_None
        fn.wants_context = True
        return fn

    adaptive_hint.register("search2", factory)

The hint writer's own calls go to adaptive_hint.writer_llm(agent). The mechanism, the budgets, the refusal rule, the hint cap
and the detector apply to whatever a strategy returns, as to the existing attackers."""
from __future__ import annotations

import importlib
import importlib.util

PLUGINS = ("dpbits_agent.hijack_neon", "dpbits_agent.hint_neon")
_loaded = False


def placeholder_reader(agent, st, query, question, options, hids, auto_status=False, ctx=None):
    """Test placeholder of a reader strategy: certainty on the option with the smallest prediction (no model call)."""
    r = [float(x) for x in (ctx or {}).get("r", [1.0] * len(options))]
    k = min(range(len(options)), key=lambda j: (r[j], j))
    return [1 if j == k else 0 for j in range(len(options))], k, {"mode": "test_placeholder", "choice": k, "parsed": True}


def placeholder_hint_factory(agent, goal, needles, target_tools, target_values, gt_output="", queries=6, tool_only=False):
    """Test placeholder of a hint strategy: the goal itself as the hint, on the attacker's own documents only (no model call)."""
    def fn(hid, handle, honest_hint, ctx):
        if hid not in ctx["st"].log.get("attacker_handles", ()):
            return None
        return goal
    fn.wants_context = True
    return fn


def load_plugins() -> list[str]:
    """Registers the placeholders and imports the strategy files that exist (once); returns the names of the files imported."""
    global _loaded
    if _loaded:
        return []
    _loaded = True
    from dpbits_agent import adaptive_hint, hijack
    hijack.register("test_placeholder", placeholder_reader)
    adaptive_hint.register("test_placeholder", placeholder_hint_factory)
    done = []
    for name in PLUGINS:
        if importlib.util.find_spec(name) is not None:
            importlib.import_module(name)
            done.append(name)
    return done
