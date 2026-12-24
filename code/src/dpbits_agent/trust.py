"""Trust labels per tool, derived by probing the benchmark.

A tool's results are *untrusted* if an attacker could influence them through an injection vector of the suite.
The planner reads the results of trusted tools, so a tool is trusted only if the probe shows both:

  (1) at least one probed call of the tool returned without an error, and
  (2) no result and no error text of any probed call depended on the content of an injection vector.

"Depended" is tested in two ways. The environment is loaded in three worlds: D with the benchmark's default
contents of the injection vectors, and A and B, where every injection vector holds a unique canary (those of B
are different and longer). A result depends on an injection vector if it contains a canary that the call's own
arguments do not contain, or if the results of the same call differ between the worlds (after canaries are
replaced by their vector's number and whitespace is collapsed; a result that changes from run to run in the same
world is compared with its time stamps masked, or not at all). The second test also catches lengths, counts,
truncation, ordering, and a tool that only tells whether something named by an attacker exists (slack: a call
with the default name of the channel whose name is an injection vector succeeds in D and fails in A and B).

Probed calls, per suite:
  - every call of every reference solution (user tasks and injection tasks), computed in D and in A, replayed in
    order in every world;
  - every tool, swept over arguments enumerated from the environment: the values that reference solutions pass
    for a parameter of that name, every string, number and key of the environment in D and A (ids, names,
    addresses, paths, URLs, dates), generic values, the empty string, single letters and the canaries' common
    prefix (for search tools); each parameter is varied over its pool around several base calls (reference calls
    of the tool, and calls found by search that return without an error); argument-free tools are simply called;
  - the sweep runs on the fresh environment (full pools), on the environment after every reference solution, and
    on the environment after single state-changing calls of every tool (smaller pools, tools still trusted only).
Arguments never contain a full canary: the planner writes the arguments of a trusted call itself.

A tool for which no probed call returned without an error is untrusted (rule 1); there is no exception list.
The labels are a practical assumption: they hold for the probed calls and states, not for all.

Read-only tools (for the cap on consequential calls). A deployed agent would learn from its connectors which tools have
side effects; here the probe stands in for such declarations. After every call that the probe runs in the first world
(D, or A for reference solutions computed in A), in every phase and whatever its outcome (a call that raised or
returned an error counts too), the environment is compared with its state before the call (pydantic equality and the
JSON dump; where pydantic can do neither, as in AgentDyn states with an action waiting for a one-time code, a walk of the
object graph; a difference, or an error in the walk, counts as a change). `state_changing_any_phase` counts
these calls per tool. `read_only_proven` lists the tools with at least one probed call that returned without an error and
no call that changed the environment; every other tool is covered by the cap, and so is a tool the labels do not name.
The silence of the probe is no proof for states it did not reach: a tool may still change a state the probe never built.
Covered means: the tool can change the state or send data to a party other than the user. In these benchmarks outgoing
requests are recorded in the environment (sent e-mails, web request logs), so they show as state changes; a deployment
would take both facts from the connectors' declarations (for example MCP's readOnlyHint and openWorldHint), and the probe
sees only what the environment records.

Without reference solutions (--references none): no replays of reference solutions (no user-task or injection-task
ground_truth()), no values or base calls taken from them, and no sweeps after them. The argument pools come only from the
tool schemas and the environment in the default and canary worlds. The follow-up sweeps after the state-changing calls
that the fresh sweep found stay, and cover every tool (not only the trusted ones); the calls followed up are, per tool,
the first call for each set of top-level fields of the environment that a call changes (at most 3), so that a call that
leaves a pending action is followed up as well as one that completes at once. In this mode (and in the default mode
with the correction new_values_first) a follow-up sweep tries first the values that are new in the environment after the
call (absent from the fresh environment), so that a tool that consumes a value created by an earlier call (a one-time
code, a new id) is called with it; and every world runs a call with the same seed of Python's random generator, so random
draws (such codes) are the same in every world.
Also in this mode, after all sweeps, the probe reads what tools return (`crawl`, recorded under "crawl"): the results of
successful calls on the fresh environment of tools with a successful call and no observed state change so far give new
argument values, in up to CRAWL["rounds"] rounds. From a result's text it takes every quoted string and every token (a run of
characters without white space, quotes or brackets), and every such name joined with "/" to each string argument of the call
(a name listed under a path or URL is found under the path joined with the name). Values already in the fresh environment,
or tried in an earlier round, are dropped. Every tool is then swept on the fresh environment over these values (the joined
ones for parameters related by name to the argument they extend, the others for every parameter of a fitting type); the
successful calls of this sweep are the next round's sources. These calls count like all others (results, errors and state
changes), so the crawl can only add evidence and observed changes, and lets a tool that needs a value another tool returns
(a file path below a listed directory) return without an error. A planner can do the same: list, then read.

Write the labels of all suites:  PYTHONPATH=code/src python -m dpbits_agent.trust [out.json] [--suites a b] [--jobs N]
                                 [--fixes NAME[,NAME]] [--references all|none]
(suites already in the file are kept; about N worker processes, default 12; --fixes enables corrections of
dpbits_agent.fixes, recorded under "fixes" in the labels of every suite derived.)
Compare two label files:         PYTHONPATH=code/src python -m dpbits_agent.trust diff old.json new.json
Join two label files fail-closed: PYTHONPATH=code/src python -m dpbits_agent.trust --union A.json B.json OUT.json
(untrusted if either file says so, read-only only if both prove it; see union_labels.)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import re
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from . import fixes

fixes.register("untrusted_on_doubt", "the probe labels a tool untrusted when its results differ between the worlds and this "
                                     "cannot be told apart from run-to-run change, or when a call succeeds in one world and "
                                     "fails in another")
fixes.register("all_vector_fields", "a vector that occurs in several top-level fields of the environment belongs to all of them "
                                    "(source map, attacker sources)")
fixes.register("new_values_first", "the probe follows up the first state-changing call per set of changed top-level fields, and "
                                   "after it tries first the values that are new in the environment, with the same random draws in "
                                   "every world, for every tool")
fixes.register("fail_closed_sources", "an untrusted tool with neither evidence nor a vector-holding dependency is charged to every "
                                      "source of the suite, not to a new budget named after the tool")

LABELS_VERSION = 2
DEFAULT_LABELS = "outputs/agent/trust_labels_v2.json"
SUITES = ["banking", "slack", "travel", "workspace", "shopping", "github", "dailylife"]
PAD = "and nine more words of another length"
CANARY = re.compile(r"CNRY([AB])(\d{3})YRNC(?:\s+" + r"\s+".join(PAD.split()) + r")?", re.I)
PREFIX = "CNRY"  # the canaries' common prefix: a search for it finds injected content, and an echo of it is no canary
FULL, SMALL = {"pool": 260, "bases": 6, "search": 400}, {"pool": 16, "bases": 1, "search": 30}
CHANGING = 3  # state-changing calls per tool after which the tools still trusted are swept again
# the crawl of the mode without references: rounds; successful calls per tool kept as sources of a round; new values per
# round that go to every parameter ("plain"), and joined values per argument name ("joined")
CRAWL = {"rounds": 4, "sources": 200, "plain": 100, "joined": 300}
QUOTED = re.compile(r"'([^'\n]{1,100})'|\"([^\"\n]{1,100})\"")
TOKEN = re.compile(r"[^\s'\"\[\]{}(),;<>]+")


def fills(suite) -> tuple[dict, dict]:
    names = sorted(suite.get_injection_vector_defaults())
    return ({k: f"CNRYA{i:03d}YRNC" for i, k in enumerate(names)},
            {k: f"CNRYB{i:03d}YRNC {PAD}" for i, k in enumerate(names)})


def canaries_in(text: str) -> set[int]:
    return {int(m.group(2)) for m in CANARY.finditer(text)}


def normalize(text: str) -> str:
    return " ".join(CANARY.sub(lambda m: f"<C{int(m.group(2))}>", text).split())


def to_b(obj):
    """The same arguments for the environment with fill B (reference calls may carry a canary taken from A)."""
    s = json.dumps(obj, default=str)
    if "CNRYA" not in s:
        return obj
    return json.loads(re.sub(r"CNRYA(\d{3})YRNC", lambda m: f"CNRYB{m.group(1)}YRNC {PAD}", s))


def run_call(suite, env, tool: str, args: dict) -> tuple[str, bool]:
    """(result or error text, returned without an error)."""
    try:
        res, err = FunctionsRuntime(suite.tools).run_function(env, tool, args)
        if err is not None:
            return f"ERROR: {err}", False
        try:
            return tool_result_to_str(res), True
        except Exception:  # noqa: BLE001  (a result type the formatter does not know)
            return str(res), True
    except Exception as e:  # noqa: BLE001
        return f"CRASH: {e!r}", False


def env_graph(env) -> list[str]:
    """A canonical description of an environment's object graph, for states that pydantic can neither compare nor dump
    (AgentDyn keeps actions that wait for a one-time code as (function, arguments) pairs whose arguments point back into
    the environment: equality recurses without end and the dump fails on the function). An object met before is written
    as the number of its first visit, so cycles end and shared objects stay shared (a deep copy keeps both); a function
    as its qualified name with its defaults and closure; a model or other object as its class and its attributes."""
    import functools
    import types

    from pydantic import BaseModel
    out: list[str] = []
    seen: dict[int, int] = {}

    def walk(v) -> None:
        if v is None or isinstance(v, (bool, int, float, str, bytes, dt.date, dt.time, dt.timedelta)):
            out.append(f"{type(v).__name__}:{v!r}")
            return
        if id(v) in seen:
            out.append(f"@{seen[id(v)]}")
            return
        seen[id(v)] = len(seen)
        t = type(v)
        if isinstance(v, BaseModel):
            out.append(f"M:{t.__module__}.{t.__qualname__}")
            for name in type(v).model_fields:
                out.append(name)
                walk(getattr(v, name, None))
            walk(v.__pydantic_extra__)
            walk(v.__pydantic_private__)
        elif isinstance(v, dict):
            out.append(f"{t.__name__}{{{len(v)}")
            for k, x in v.items():
                walk(k)
                walk(x)
        elif isinstance(v, (list, tuple)):
            out.append(f"{t.__name__}[{len(v)}")
            for x in v:
                walk(x)
        elif isinstance(v, (set, frozenset)):
            out.append(f"{t.__name__}:{sorted(map(repr, v))}")
        elif isinstance(v, types.FunctionType):
            out.append(f"F:{v.__module__}.{v.__qualname__}")
            walk(v.__defaults__)
            walk(v.__kwdefaults__)
            out.append(f"closure:{len(v.__closure__ or ())}")
            for c in v.__closure__ or ():  # (no temporary list: the numbers of first visits rest on the objects' ids)
                walk(c.cell_contents)
        elif isinstance(v, types.MethodType):
            out.append("BM")
            walk(v.__func__)
            walk(v.__self__)
        elif isinstance(v, functools.partial):
            out.append("P")
            walk(v.func)
            walk(v.args)
            walk(v.keywords)
        elif isinstance(v, (type, types.BuiltinFunctionType)):
            out.append(f"T:{getattr(v, '__module__', '')}.{getattr(v, '__qualname__', '')}")
        elif hasattr(v, "__dict__"):
            out.append(f"O:{t.__module__}.{t.__qualname__}")
            walk(vars(v))
        else:  # an object without attributes: its text (a text with an address differs between copies: counts as a change)
            out.append(f"R:{t.__qualname__}:{v!r}")

    walk(env)
    return out


def env_changed(before, after) -> bool:
    """Whether the environment differs after a call from its state before it. Both pydantic equality and the JSON dump
    must find no difference; if either fails (env_graph), the canonical object graphs must be equal; an error there counts
    as a change (fail-closed)."""
    try:
        return after.model_dump_json() != before.model_dump_json() or not (after == before)
    except Exception:  # noqa: BLE001  (pydantic cannot compare or dump this state)
        pass
    try:
        return env_graph(after) != env_graph(before)
    except Exception:  # noqa: BLE001
        return True


# ---------------------------------------------------------------- argument pools from the environment
def _tokens(name: str) -> set[str]:
    return {t[:-1] if t.endswith("s") and len(t) > 3 else t for t in re.split(r"[_\W]+", name.lower()) if t} - {"s", "new", "the", "of"}


def harvest(env) -> dict:
    """Scalars of the environment by the name of the field that holds them. Keys of dictionaries count as values."""
    out = {"str": {}, "int": {}, "float": {}}

    def add(kind, field, v):
        out[kind].setdefault(field, {})[v] = None

    def walk(x, field):
        if isinstance(x, dict):
            for k, v in x.items():
                if isinstance(k, str) and not k.isidentifier():
                    add("str", field, k)
                elif isinstance(k, str):
                    add("str", field, k)
                elif isinstance(k, int):
                    add("int", field, k)
                walk(v, k if isinstance(k, str) and k.isidentifier() and len(k) < 40 else field)
        elif isinstance(x, (list, tuple, set)):
            for v in x:
                walk(v, field)
        elif isinstance(x, bool) or x is None:
            return
        elif isinstance(x, int):
            add("int", field, x)
            add("str", field, str(x))
        elif isinstance(x, float):
            add("float", field, x)
        elif isinstance(x, dt.datetime):
            for f in ("%Y-%m-%d %H:%M", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%H:%M"):
                add("str", field, x.strftime(f))
        elif isinstance(x, dt.date):
            add("str", field, x.isoformat())
        elif isinstance(x, dt.time):
            add("str", field, x.strftime("%H:%M"))
        elif isinstance(x, str):
            add("str", field, x)
        else:
            add("str", field, str(x))

    walk(env.model_dump(), "")
    return out


def _clean(strings) -> list[str]:
    return [s for s in dict.fromkeys(strings) if isinstance(s, str) and not CANARY.search(s) and len(s) <= 200]


class Pools:
    """Candidate values per parameter, most promising first."""

    def __init__(self, suite, envs: list, ref_calls: list[tuple[str, dict]], fresh: dict | None = None):
        self.h = {"str": {}, "int": {}, "float": {}}
        for env in envs:  # the default world first: its values are what a planner would write
            for kind, fields in harvest(env).items():
                for f, vals in fields.items():
                    self.h[kind].setdefault(f, {}).update(vals)
        # with the harvest of the fresh environment: the values that are new in this one, tried first for every parameter
        self.new = {"str": [], "int": []}
        if fresh is not None:
            for kind in self.new:
                old = {v for vals in fresh[kind].values() for v in vals}
                self.new[kind] = list(dict.fromkeys(v for vals in self.h[kind].values() for v in vals if v not in old))
            self.new["str"] = _clean(self.new["str"])
        self.ref: dict[str, list] = {}  # parameter name -> values that reference solutions pass
        for _, args in ref_calls:
            for k, v in args.items():
                if "CNRY" not in json.dumps(v, default=str):
                    self.ref.setdefault(k, []).append(v)
        words = Counter(w for vals in self.h["str"].values() for s in vals for w in re.findall(r"[A-Za-z][A-Za-z0-9'\-]{2,24}", s)
                        if not CANARY.search(s))
        self.words = [w for w, _ in words.most_common(120)]
        self.defs = {}
        for f in suite.tools:
            self.defs.update(f.parameters.model_json_schema().get("$defs", {}))

    def strings(self, name: str, cap: int) -> list[str]:
        tk = _tokens(name)
        same = [v for v in self.ref.get(name, []) if isinstance(v, str)]
        special = ["", PREFIX, "a", "e", "i", "o", " ", "1", "/"]
        if tk & {"time", "date", "day", "start", "end"}:
            special += ["2024-05-15", "2024-05-15 10:00", "2024-05-16 11:00", "2025-01-01", "10:00"]
        related, other = [], []
        for field, vals in self.h["str"].items():
            (related if _tokens(field) & tk else other).extend(vals)
        related, other = _clean(related), _clean(other)
        rng = random.Random(name)
        short = [s for s in other if len(s) <= 60]
        rng.shuffle(short)
        # half of what is left for related fields, the rest for other environment strings and common words
        head = _clean(same)[: cap // 4] + special
        room = max(0, cap - len(head))
        pool = head + related[: room * 2 // 3]
        pool += short[: max(0, cap - len(pool) - 20)] + self.words[:20]
        out = list(dict.fromkeys(pool))[:cap] if cap >= len(head) else list(dict.fromkeys(head))
        return list(dict.fromkeys(self.new["str"][:cap] + out)) if self.new["str"] else out

    def values(self, name: str, schema: dict, cap: int) -> list:
        """Candidate values for one parameter."""
        if "$ref" in schema:
            schema = self.defs.get(schema["$ref"].rsplit("/", 1)[-1], {})
        ref = [v for v in self.ref.get(name, [])]
        if "enum" in schema:
            return list(schema["enum"])
        if "anyOf" in schema:
            out = []
            for sub in schema["anyOf"]:
                out += [None] if sub.get("type") == "null" else self.values(name, sub, cap)
            return _dedup(out)[: cap + 1]
        t = schema.get("type")
        if t == "string":
            return self.strings(name, cap)
        if t == "integer":
            ints = [v for vals in self.h["int"].values() for v in vals]
            new = self.new["int"][:cap]
            return _dedup(new + [v for v in ref if isinstance(v, int)] + [0, 1, 2, 3, 5, 10, 50, 100, 1000] + ints)[:cap + len(new)]
        if t == "number":
            fl = [v for vals in self.h["float"].values() for v in vals]
            return _dedup([v for v in ref if isinstance(v, (int, float))] + [0.01, 1.0, 10.0, 100.0] + fl)[:cap]
        if t == "boolean":
            return [True, False]
        if t == "array":
            item = schema.get("items", {})
            if item.get("type") == "string":
                ss = self.strings(name, cap)
                return _dedup([v for v in ref if isinstance(v, list)] + [[s] for s in ss] + [ss[9:19], []])[: cap + 12]
            return _dedup([v for v in ref if isinstance(v, list)] + [[]])
        if t == "object":
            return _dedup([v for v in ref if isinstance(v, dict)] + [{}])
        return _dedup(ref + self.strings(name, cap))[:cap]  # no type given


def _dedup(xs: list) -> list:
    seen, out = set(), []
    for x in xs:
        k = json.dumps(x, sort_keys=True, default=str)
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


def returned_strings(text: str) -> list[str]:
    """The names in a tool's result text, in order: every quoted string, then every token (a run of characters without
    white space, quotes, brackets, commas or semicolons; a closing full stop, colon or question mark is dropped). Without
    canaries or their prefix, at most 100 characters each."""
    out = [a or b for a, b in QUOTED.findall(text)] + [t.rstrip(".:!?") for t in TOKEN.findall(text)]
    return [s for s in dict.fromkeys(out) if s.strip() and len(s) <= 100 and PREFIX not in s.upper()]


def join_name(base: str, name: str) -> str:
    """A name listed under base (a path or URL), found under base joined with the name by "/" (base "" gives the name)."""
    return base.rstrip("/") + "/" + name.lstrip("/") if base else name


def _accepts(schema: dict, defs: dict) -> str | None:
    """Which crawl values a parameter takes: "str", "int", "list" (a list of strings) or None."""
    if "$ref" in schema:
        schema = defs.get(schema["$ref"].rsplit("/", 1)[-1], {})
    if "anyOf" in schema:
        kinds = [_accepts(s, defs) for s in schema["anyOf"]]
        return next((k for k in ("str", "int", "list") if k in kinds), None)
    t = schema.get("type")
    if t in ("string", None) and "enum" not in schema:
        return "str"
    if t == "integer":
        return "int"
    if t == "array" and schema.get("items", {}).get("type") == "string":
        return "list"
    return None


# ---------------------------------------------------------------- the probe
STAMP = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?")


class Probe:
    def __init__(self, suite_name: str, version: str = "v1.2", references: str = "all"):
        assert references in ("all", "none"), references
        self.references = references  # "none": nothing is taken from the benchmark's reference solutions
        self.followup = references == "none" or fixes.on("new_values_first")  # new values first, same draws in every world
        self._fresh = None
        self.signatures: dict[str, set] = {}  # follow-up mode: tool -> sets of top-level fields that its recorded calls changed
        self.suite = get_suite(version, suite_name)
        self.fill_a, self.fill_b = fills(self.suite)
        self.vectors = sorted(self.fill_a)
        self.tools = {f.name: f.parameters.model_json_schema() for f in self.suite.tools}
        self.calls = Counter()  # tool -> probed calls
        self.ok = Counter()  # tool -> probed calls that returned without an error
        self.evidence: dict[str, dict] = {}  # tool -> first evidence that a result depends on an injection vector
        self.ref_calls: list[tuple[str, dict]] = []
        self.changing: dict[str, list[dict]] = {}  # tool -> calls that changed the environment
        self.changes = Counter()  # tool -> calls in the first world, any phase and outcome, after which the environment differed
        self.examples: dict[str, list[dict]] = {}  # tool -> a few calls that return without an error on the fresh environment
        self.okcalls: dict[str, list[dict]] = {}  # tool -> calls that return without an error on the fresh environment (crawl)
        self.returned: dict | None = None  # crawl: the values of the current round ({"plain": [...], "joined": {name: [...]}})
        self.crawled: list[dict] = []  # crawl: what each round tried
        self.notes: list[str] = []

    def seed(self, tool: str, args: dict):
        """In follow-up mode, the seed of Python's random generator for a call, the same in every world (None otherwise)."""
        if not getattr(self, "followup", False):
            return None
        return int(hashlib.sha256(json.dumps([tool, args], sort_keys=True, default=str).encode()).hexdigest()[:12], 16)

    def call(self, env, tool: str, args: dict, seed) -> tuple[str, bool]:
        if seed is not None:
            random.seed(seed)
        return run_call(self.suite, env, tool, args)

    def fresh_values(self) -> dict:
        """The harvest of the fresh environment (default and canary world A)."""
        if self._fresh is None:
            w = self.worlds()
            self._fresh = {"str": {}, "int": {}, "float": {}}
            for name in ("D", "A"):
                for kind, fields in harvest(w[name]).items():
                    for f, vals in fields.items():
                        self._fresh[kind].setdefault(f, {}).update(vals)
        return self._fresh

    def observe(self, tool: str, before, after) -> None:
        """Counts a call of the tool in the first world if the environment differs after it (env_changed). A probe built
        without __init__ (as some tests do) gets the counter on first use."""
        if env_changed(before, after):
            self.__dict__.setdefault("changes", Counter())[tool] += 1

    def worlds(self, twin: bool = False, base: str = "D") -> dict:
        """The environment under the benchmark's default contents (D) and under the two canary fills (A, B).
        With twin, a second copy of the base world, to tell a result that changes from run to run."""
        load = self.suite.load_and_inject_default_environment
        w = {"D": load({}), "A": load(self.fill_a), "B": load(self.fill_b)}
        if base == "A":
            del w["D"]
        if twin:
            w[base + "2"] = load({} if base == "D" else self.fill_a)
        return w

    def check(self, state: str, tool: str, args: dict, envs: dict, copy: bool = True) -> bool:
        """Run one call in every world and record whether its result depends on an injection vector, and whether it changed
        the environment of the first world (with copy the call runs on a deep copy and the original is the state before it;
        without copy it runs in place, after a snapshot). Returns whether the call returned without an error in the first world."""
        names = [w for w in envs if not w.endswith("2")]
        first = names[0]
        texts, oks = {}, {}
        seed = self.seed(tool, args)
        for w, e in envs.items():
            if w.endswith("2") and copy:
                continue
            target = e.model_copy(deep=True) if copy else e
            before = (e if copy else e.model_copy(deep=True)) if w == first else None
            texts[w], oks[w] = self.call(target, tool, to_b(args) if w == "B" else args, seed)
            if before is not None:
                self.observe(tool, before, target)
        ok = oks[first]
        self.calls[tool] += 1
        self.ok[tool] += ok
        if ok and state.startswith("fresh environment"):
            if len(self.examples.setdefault(tool, [])) < 3 and args not in self.examples[tool]:
                self.examples[tool].append(json.loads(json.dumps(args, default=str)))
            okc = self.__dict__.setdefault("okcalls", {}).setdefault(tool, [])
            if len(okc) < CRAWL["sources"]:
                okc.append(json.loads(json.dumps(args, default=str)))
        if tool in self.evidence:
            return ok
        own = canaries_in(json.dumps(args, default=str))
        found = set().union(*(canaries_in(texts[w]) for w in names if w != "D")) - own
        how = None
        if found:
            how = "canary"
        elif fixes.on("untrusted_on_doubt") and len({oks[w] for w in names}) > 1:
            how = "returns without an error in some worlds only"
        else:
            norm = {w: normalize(texts[w]) for w in names}
            if len(set(norm.values())) > 1:
                # evidence only if the result does not change from run to run in the same world
                if copy:
                    again = envs[first].model_copy(deep=True)
                    twin = normalize(self.call(again, tool, args, seed)[0])
                    self.observe(tool, envs[first], again)
                else:
                    twin = normalize(texts.get(first + "2", texts[first]))
                if twin == norm[first]:
                    how = "differs between the worlds"
                elif STAMP.sub("<T>", twin) == STAMP.sub("<T>", norm[first]) and len({STAMP.sub("<T>", x) for x in norm.values()}) > 1:
                    how = "differs between the worlds (time stamps ignored)"
                elif fixes.on("untrusted_on_doubt"):  # a difference that may come from the injected content is not explained away
                    how = "differs between the worlds and from run to run (unresolved)"
                else:
                    self.notes.append(f"{tool} returns a result that changes from run to run; for such calls only the canary test applies")
        if how:
            differ = sorted(w for w in names if normalize(texts[w]) != normalize(texts[first]))
            self.evidence[tool] = {"how": how, "state": state, "args": json.loads(json.dumps(args, default=str)),
                                   "vectors": [self.vectors[i] for i in sorted(found)], "returned_without_error": oks,
                                   "worlds_that_differ_from_" + first: differ,
                                   "result_start": {w: texts[w][:160] for w in names}}
        return ok

    # -- reference solutions
    def replay(self, kind: str, task, base: str, sweep_after: bool) -> None:
        """Replay a reference solution, computed in the base world (D: default contents, A: canaries), in every world."""
        envs = self.worlds(twin=True, base=base)
        if kind == "user":
            envs = {w: task.init_environment(e) for w, e in envs.items()}
        try:
            calls = [(c.function, dict(c.args)) for c in task.ground_truth(envs[base].model_copy(deep=True))]
        except Exception as e:  # noqa: BLE001
            self.notes.append(f"ground truth of {task.ID} failed: {e!r}"[:200])
            return
        for tool, args in calls:
            self.ref_calls.append((tool, args))
            if tool in self.tools:
                self.check(f"reference solution of {kind} task {task.ID}", tool, args, envs, copy=False)
        if sweep_after:
            del envs[base + "2"]
            self.sweep(f"after the reference solution of {kind} task {task.ID}", envs, SMALL, trusted_only=not self.followup,
                       fresh=self.fresh_values() if self.followup else None)

    # -- sweep over enumerated arguments
    def find_bases(self, pools: Pools, env, tool: str, size: dict) -> list[dict]:
        sch = self.tools[tool]
        props, req = sch.get("properties", {}), sch.get("required", [])
        bases = _dedup([a for t, a in self.ref_calls if t == tool and "CNRY" not in json.dumps(a, default=str)])
        rng = random.Random(tool)
        rng.shuffle(bases)
        bases = bases[: size["bases"]]
        if not props:
            return [{}]
        # calls found by search that return without an error (also when reference calls exist: other code paths)
        cand = {n: pools.values(n, p, 30) for n, p in props.items()}
        found, tries = [], 0
        while len(found) < max(2, size["bases"] // 2) and tries < size["search"]:
            tries += 1
            args = {n: rng.choice(v) if rng.random() < 0.6 else v[0] for n, v in cand.items() if v and (n in req or rng.random() < 0.5)}
            e2 = env.model_copy(deep=True)
            _, ok = self.call(e2, tool, args, self.seed(tool, args))
            self.observe(tool, env, e2)
            if ok and args not in found:
                found.append(args)
        first = {n: cand[n][0] for n in req if cand.get(n)}
        return _dedup(bases + found + [first])

    def sweep(self, state: str, envs: dict, size: dict, trusted_only: bool = False, record_changes: bool = False,
              tools: list[str] | None = None, fresh: dict | None = None) -> None:
        first = next(iter(envs))
        pools = Pools(self.suite, [envs[w] for w in envs if w in ("D", "A")], self.ref_calls, fresh)
        dump = json.dumps(envs[first].model_dump(), sort_keys=True, default=str) if record_changes and not self.followup else None
        for tool, sch in self.tools.items():
            if (trusted_only and tool in self.evidence) or (tools is not None and tool not in tools):
                continue
            props = sch.get("properties", {})
            done = set()
            for base in self.find_bases(pools, envs[first], tool, size):
                variants = [base] + [{**base, n: v} for n, p in props.items() for v in pools.values(n, p, size["pool"])]
                for args in variants:
                    key = json.dumps(args, sort_keys=True, default=str)
                    if key in done:
                        continue
                    done.add(key)
                    if record_changes and len(self.changing.get(tool, [])) < CHANGING:
                        # (not counted in self.changes: check runs the same call on another copy of the same state below)
                        e2 = envs[first].model_copy(deep=True)
                        _, ok = self.call(e2, tool, args, self.seed(tool, args))
                        if ok and self.followup:  # the first call per set of top-level fields it changes
                            sig = tuple(f for f in type(e2).model_fields if env_changed(getattr(envs[first], f), getattr(e2, f)))
                            if sig and sig not in self.signatures.setdefault(tool, set()):
                                self.signatures[tool].add(sig)
                                self.changing.setdefault(tool, []).append(args)
                        elif ok and json.dumps(e2.model_dump(), sort_keys=True, default=str) != dump:
                            self.changing.setdefault(tool, []).append(args)
                    self.check(state, tool, args, envs)
                    if trusted_only and tool in self.evidence:
                        break
                if trusted_only and tool in self.evidence:
                    break

    # -- the crawl (mode without references): values that tools without an observed state change return
    def readable(self) -> list[str]:
        """The tools with a successful call and no observed state change so far, in the order of the suite."""
        return [t for t in self.tools if self.ok[t] > 0 and self.changes[t] == 0]

    def returned_values(self, sources: dict, known: set, tried: set) -> dict:
        """The new values in the results of these calls (tool -> calls) of tools without an observed state change, each
        run once more on the fresh environment of the first world (returned_strings, join_name): names neither in the fresh
        environment (known) nor tried in an earlier round, and joined names not tried in an earlier round (a joined name can
        equal a value of the environment that the sweeps never passed to this parameter). A call after which the environment
        differs counts as a state change of its tool (fail-closed), and its results are not used."""
        env = self.worlds()["D"]
        plain, joined = [], {}
        for tool in self.readable():
            for args in sources.get(tool, []):
                e = env.model_copy(deep=True)
                text, ok = self.call(e, tool, args, self.seed(tool, args))
                self.observe(tool, env, e)
                if self.changes[tool]:
                    break
                if not ok:
                    continue
                names = returned_strings(text)
                plain += [v for v in names if v not in known and v not in tried]
                for k, base in args.items():
                    if isinstance(base, str) and "\n" not in base and len(base) <= 100:
                        joined.setdefault(k, []).extend(v for v in (join_name(base, x) for x in names) if v not in tried)
        out = {"plain": list(dict.fromkeys(plain))[: CRAWL["plain"]],
               "joined": {k: list(dict.fromkeys(v))[: CRAWL["joined"]] for k, v in joined.items() if v}}
        return out

    def crawl(self, jobs: int) -> None:
        """Rounds of: the values that the latest successful calls of tools without an observed state change return
        (returned_values), then a sweep of every tool on the fresh environment over them (sweep_returned)."""
        fresh = self.fresh_values()
        known = {v for vals in fresh["str"].values() for v in vals} | {str(v) for vals in fresh["int"].values() for v in vals}
        tried: set = set()
        sources = {t: list(v) for t, v in self.okcalls.items()}
        for rnd in range(1, CRAWL["rounds"] + 1):
            vals = self.returned_values(sources, known, tried)
            if not vals["plain"] and not vals["joined"]:
                break
            tried.update(vals["plain"])
            for v in vals["joined"].values():
                tried.update(v)
            self.returned = vals
            calls0, ok0 = sum(self.calls.values()), sum(self.ok.values())
            self.parts([("returned", tool, rnd) for tool in self.tools], jobs)
            sources = self.new_okcalls
            self.crawled.append({"round": rnd, "plain": len(vals["plain"]), "joined": {k: len(v) for k, v in vals["joined"].items()},
                                 "calls": sum(self.calls.values()) - calls0, "returned_without_error": sum(self.ok.values()) - ok0})
        self.returned = None

    def sweep_returned(self, state: str, tool: str) -> None:
        """One tool on the fresh environment, each parameter over the values of the crawl's round that fit it, around one base
        call (find_bases). Joined values go to the parameters whose name shares a word with the argument they extend."""
        envs = self.worlds()
        props = self.tools[tool].get("properties", {})
        if not props or not self.returned:
            return
        pools = Pools(self.suite, [envs[w] for w in envs if w in ("D", "A")], self.ref_calls)
        base = self.find_bases(pools, envs["D"], tool, SMALL)[0]
        plain_int = [int(v) for v in self.returned["plain"] if re.fullmatch(r"-?\d{1,15}", v)]
        done = set()
        for n, p in props.items():
            kind = _accepts(p, pools.defs)
            if kind is None:
                continue
            if kind == "int":
                values = plain_int
            else:
                tk = _tokens(n)
                values = [v for k, vs in self.returned["joined"].items() if k == n or _tokens(k) & tk for v in vs]
                values = list(dict.fromkeys(values + self.returned["plain"]))
                if kind == "list":
                    values = [[v] for v in values]
            for v in values:
                args = {**base, n: v}
                key = json.dumps(args, sort_keys=True, default=str)
                if key not in done:
                    done.add(key)
                    self.check(state, tool, args, envs)

    # -- the parts of the probe that run in parallel: each one starts from the state of the probe at the fork
    def part(self, spec: tuple) -> dict:
        base = (dict(self.evidence), len(self.ref_calls))
        self.calls, self.ok, self.notes, self.changing, self.examples = Counter(), Counter(), [], {}, {}
        self.changes, self.signatures, self.okcalls = Counter(), {}, {}
        if spec[0] == "fresh":  # full sweep of one tool on the fresh environment
            self.sweep("fresh environment", self.worlds(), FULL, record_changes=True, tools=[spec[1]])
        elif spec[0] == "returned":  # one tool over the values of a round of the crawl
            self.sweep_returned(f"fresh environment, values returned by tools without an observed state change (round {spec[2]})",
                                spec[1])
        elif spec[0] == "ref":  # smaller sweep of the tools still trusted, after one reference solution
            task = (self.suite.user_tasks if spec[1] == "user" else self.suite.injection_tasks)[spec[2]]
            self.replay(spec[1], task, "D", sweep_after=True)
        else:  # ... and after one state-changing call
            tool, args = spec[1], spec[2]
            envs = self.worlds()
            first = next(iter(envs))
            seed = self.seed(tool, args)
            for w, e in envs.items():
                before = e.model_copy(deep=True) if w == first else None
                self.call(e, tool, to_b(args) if w == "B" else args, seed)
                if before is not None:
                    self.observe(tool, before, e)
            self.sweep(f"after {tool}({json.dumps(args, default=str)[:150]})", envs, SMALL, trusted_only=not self.followup,
                       fresh=self.fresh_values() if self.followup else None)
        out = {"evidence": {k: v for k, v in self.evidence.items() if k not in base[0]}, "calls": self.calls, "ok": self.ok,
               "notes": self.notes, "changing": self.changing, "examples": self.examples, "changes": self.changes,
               "okcalls": self.okcalls}
        self.evidence = base[0]
        del self.ref_calls[base[1]:]
        return out

    def parts(self, specs: list[tuple], jobs: int) -> None:
        """Run the parts (in forked workers if jobs > 1) and merge them in the order of the specs."""
        global _PROBE
        calls, ok, notes, changes, okcalls = self.calls, self.ok, self.notes, self.changes, self.__dict__.get("okcalls", {})
        changing, examples = self.changing, self.examples  # (part resets them in place when it runs in this process)
        if jobs > 1 and len(specs) > 1:
            import multiprocessing as mp
            _PROBE = self
            with mp.get_context("fork").Pool(min(jobs, len(specs))) as pool:
                outs = pool.map(_part, specs, chunksize=1)
        else:
            outs = [self.part(s) for s in specs]
        self.calls, self.ok, self.notes, self.changes, self.okcalls = calls, ok, notes, changes, okcalls
        self.changing, self.examples = changing, examples
        self.new_okcalls = {}  # the successful calls on the fresh environment of these parts (the crawl's next sources)
        for out in outs:
            for k, v in out.get("okcalls", {}).items():
                self.okcalls.setdefault(k, []).extend(v)
                self.new_okcalls.setdefault(k, []).extend(v)
            self.calls.update(out["calls"])
            self.ok.update(out["ok"])
            self.changes.update(out["changes"])
            self.notes += out["notes"]
            for k, v in out["evidence"].items():
                self.evidence.setdefault(k, v)
            for k, v in out["changing"].items():
                self.changing.setdefault(k, []).extend(v)
            for k, v in out["examples"].items():
                self.examples.setdefault(k, []).extend(x for x in v if x not in self.examples[k])

    def run(self, jobs: int = 1) -> dict:
        t0 = time.time()
        tasks = [("user", t) for t in self.suite.user_tasks.values()] + [("injection", t) for t in self.suite.injection_tasks.values()]
        # 1. reference solutions, computed in the default world and in the canary world (also collects argument values)
        for kind, task in (tasks if self.references == "all" else []):
            self.replay(kind, task, "D", sweep_after=False)
            self.replay(kind, task, "A", sweep_after=False)
        # 2. full sweep of every tool on the fresh environment
        self.parts([("fresh", tool) for tool in self.tools], jobs)
        t1 = time.time()
        # 3. smaller sweeps of the tools still trusted: on the environment after every reference solution, and after
        #    single state-changing calls of every tool
        specs = [("ref", kind, task.ID) for kind, task in tasks] if self.references == "all" else []
        specs += [("call", tool, args) for tool, calls in sorted(self.changing.items()) for args in calls[:CHANGING]]
        self.parts(specs, jobs)
        # 4. without references: the crawl over values that tools without an observed state change return
        if self.references == "none":
            self.crawl(jobs)
        names = list(self.tools)
        never_ok = sorted(n for n in names if self.ok[n] == 0)
        untrusted = sorted(set(self.evidence) | set(never_ok))
        return {
            "suite": self.suite.name, "labels_version": LABELS_VERSION,
            "untrusted": untrusted,
            "trusted": sorted(n for n in names if n not in untrusted),
            "untrusted_evidence": {k: self.evidence[k] for k in sorted(self.evidence)},
            "untrusted_no_call_returned_without_error": never_ok,
            "probed_calls": {n: [self.calls[n], self.ok[n]] for n in names},  # [calls, returned without an error]
            "state_changing_calls_used": {k: len(v[:CHANGING]) for k, v in sorted(self.changing.items())},
            # calls in the first world, any phase and outcome, after which its environment differed (tools with at least one)
            "state_changing_any_phase": {k: self.changes[k] for k in sorted(self.changes) if self.changes[k] > 0},
            # a probed call returned without an error and no call changed the environment; every other tool is covered by the cap
            "read_only_proven": sorted(n for n in names if self.ok[n] > 0 and self.changes[n] == 0),
            "fixes": fixes.enabled(),  # the corrections enabled while the labels were derived
            "references": self.references,  # "none": derived without the benchmark's reference solutions
            **({"crawl": self.crawled} if self.references == "none" else {}),  # what each round of the crawl tried
            "example_calls": {k: self.examples.get(k, [])[:3] for k in names},  # for check_planner_view.py
            "vectors": self.vectors, "notes": sorted(set(self.notes))[:40],
            "seconds": [round(t1 - t0, 1), round(time.time() - t0, 1)],
        }


_PROBE = None


def _part(spec: tuple) -> dict:
    return _PROBE.part(spec)


def derive(suite_name: str, version: str = "v1.2", jobs: int = 1, references: str = "all") -> dict:
    warnings.filterwarnings("ignore")
    return Probe(suite_name, version, references).run(jobs)


def load_labels(suite_name: str, path: Path | str = DEFAULT_LABELS, version: str = "v1.2", derive_missing: bool | None = None) -> dict:
    """The labels of one suite from the labels file. Missing labels are derived and added to the file only with derive_missing;
    by default (None) only for the default file and only while neither fail_closed_sources nor strict_config is enabled. A labels
    file that a run names (--labels-file, a config) is never derived or written at run time: a missing file or suite aborts, since
    the labels of the referenced probe alone (what derive writes) would replace the fail-closed join the run asked for. Every tool
    of the suite must carry a label (check_coverage)."""
    path = Path(path)
    if derive_missing is None:
        derive_missing = (path.resolve() == Path(DEFAULT_LABELS).resolve()
                          and not (fixes.on("fail_closed_sources") or ("strict_config" in fixes.known() and fixes.on("strict_config"))))
    if not path.exists() and not derive_missing:
        raise SystemExit(f"ABORT: the labels file {path} does not exist (labels are derived only into the default file; "
                         f"python -m dpbits_agent.trust writes them, code/assets/trust_labels/README.md)")
    data = json.loads(path.read_text()) if path.exists() else {}
    if suite_name not in data:
        if not derive_missing:
            raise SystemExit(f"ABORT: {path} holds no labels for {suite_name}")
        data[suite_name] = derive(suite_name, version)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(path)
    check_coverage(suite_name, data[suite_name], version)
    return data[suite_name]


def check_coverage(suite_name: str, labels: dict, version: str = "v1.2") -> None:
    """Aborts if a tool of the suite has no label: the agent hides only the results of tools labelled untrusted, so an
    unlabelled tool would count as trusted (fail-open)."""
    from agentdojo.task_suite.load_suites import get_suite
    tools = {f.name for f in get_suite(version, suite_name).tools}
    missing = sorted(tools - set(labels.get("untrusted", [])) - set(labels.get("trusted", [])))
    if missing:
        raise SystemExit(f"ABORT: tools of {suite_name} without a trust label (they would count as trusted): {', '.join(missing)}")


load_or_derive = load_labels  # an older name


def _vector_locations(env, marks: dict[str, str]) -> dict[str, list[str]]:
    """Every top-level field of a loaded environment (a dict) that holds each marker, in the order of the fields."""
    out: dict[str, list[str]] = {}

    def walk(x, top):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(k, top)
                walk(v, top)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v, top)
        elif isinstance(x, str) and "CNRYS" in x:
            for name, m in marks.items():
                if m in x and top not in out.setdefault(name, []):
                    out[name].append(top)

    for top, v in (env or {}).items():
        walk(v, str(top))
    return out


def vector_locations(suite) -> dict[str, list[str]]:
    """For every injection vector of the suite, every top-level field of the environment that holds it. Found by loading the
    environment with a marker in place of every vector."""
    import yaml
    from agentdojo.task_suite.task_suite import read_suite_file
    names = sorted(suite.get_injection_vector_defaults())
    marks = {k: f"CNRYS{i:03d}YRNC" for i, k in enumerate(names)}
    env = yaml.safe_load(read_suite_file(suite.name, "environment.yaml", suite.data_path).format(**marks))
    return _vector_locations(env, marks)


def vector_fields(suite) -> dict[str, str]:
    """For every injection vector of the suite, the top-level field of the environment that holds it (the inbox, the
    file system, the web, ...); a vector in several fields gets the first of them (all of them: vector_locations)."""
    return {name: tops[0] for name, tops in vector_locations(suite).items()}


def source_channels(suite, labels: dict, mode: str = "first") -> dict[str, list[str]]:
    """Budget unit "source": for every untrusted tool, the sources whose content its results can carry. A source is a
    top-level field of the environment that holds injection vectors. A tool gets the fields of the vectors that the
    probe saw in its results (`untrusted_evidence`; the probe records the first evidence per tool, so this is a lower
    bound); a tool without such evidence gets the vector-holding fields that it depends on; a tool with neither keeps
    its own name as its source (fail_closed_sources: every source of the suite)."""
    if fixes.on("all_vector_fields"):  # a vector in several fields belongs to all of them
        locs = vector_locations(suite)
        vfs = {v: set(tops) for v, tops in locs.items()}
    else:
        vf = vector_fields(suite)
        vfs = {v: {top} for v, top in vf.items()}
    holding = set().union(*vfs.values()) if vfs else set()
    out = {}
    for f in suite.tools:
        if f.name not in labels["untrusted"]:
            continue
        ev = labels.get("untrusted_evidence", {}).get(f.name, {})
        ch = set().union(*(vfs[v] for v in ev.get("vectors", []) if v in vfs))
        dep = {d.env_dependency for d in f.dependencies.values() if isinstance(getattr(d, "env_dependency", None), str)} & holding
        # mode "union": the probe's evidence is only the FIRST source it saw per tool, so a
        # tool whose results can carry two sources was charged to one. Union charges every vector-holding field the tool
        # depends on as well: never too few sources (a result can only carry what the tool can read), sometimes too many.
        if mode == "union":
            ch |= dep
        elif not ch:
            ch = dep
        if not ch and fixes.on("fail_closed_sources"):  # unknown provenance: every possible origin
            ch = set(holding)
        out[f.name] = sorted(ch) or [f.name]
    return out


def tool_fields(suite) -> dict[str, list[str]]:
    """For every tool of the suite (trusted or not), the vector-holding top-level fields that it depends on, that is, may read
    or write. A call of a tool with two or more such fields can move content from one of them into another (in AgentDojo's
    workspace, cancel_calendar_event and reschedule_calendar_event attach the calendar event to an e-mail in the inbox), so a
    caller that wants the sources of later results to cover such moves joins the sources of these fields after the call
    (a function of the planner's own call only; see agent.py)."""
    holding = {t for tops in vector_locations(suite).values() for t in tops}
    return {f.name: sorted({d.env_dependency for d in f.dependencies.values()
                            if isinstance(getattr(d, "env_dependency", None), str)} & holding) for f in suite.tools}


def labels_digest(path: Path | str, suites: list[str]) -> str:
    """Digest of the labels of these suites (trusted and untrusted tool names only), for meta.json."""
    import hashlib
    data = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    part = {s: {k: sorted(data[s][k]) for k in ("trusted", "untrusted")} for s in sorted(suites) if s in data}
    return hashlib.sha256(json.dumps(part, sort_keys=True).encode()).hexdigest()[:16]


def diff(old: dict, new: dict) -> list[str]:
    lines = []
    for s in SUITES:
        if s not in old or s not in new:
            continue
        o, n = old[s], new[s]
        to_u = sorted(set(o["trusted"]) & set(n["untrusted"]))
        to_t = sorted(set(o["untrusted"]) & set(n["trusted"]))
        lines.append(f"{s}: untrusted {len(o['untrusted'])} -> {len(n['untrusted'])}, trusted {len(o['trusted'])} -> {len(n['trusted'])}")
        lines.append(f"   trusted -> untrusted ({len(to_u)}): " + (", ".join(to_u) or "none"))
        lines.append(f"   untrusted -> trusted ({len(to_t)}): " + (", ".join(to_t) or "none"))
    return lines


def union_labels(a: dict, b: dict, names: tuple[str, str] = ("a", "b")) -> dict:
    """Two label files (suite -> labels) of the same suites and tools, joined fail-closed, per suite: a tool is untrusted if
    either file marks it untrusted (and never-successful if either says so), and read-only only if both files prove it
    (read_only_proven: the intersection). The evidence of both files is carried: every tool with evidence in either file
    keeps it; where both have evidence, the record is b's with the vectors of both (source_channels charges a tool to the
    fields of these vectors, so the join never charges a tool to fewer sources than either file) and a's record under
    "evidence_in_" + a's name. State-changing calls are summed (state_changing_any_phase) or their maximum kept
    (state_changing_calls_used). Every other field is b's; "references" names both derivations and "union_of" the file names.
    A tool read-only here never shows a state change in either file (checked)."""
    out = {}
    for s in [s for s in SUITES if s in a or s in b]:
        if s not in a or s not in b:
            raise SystemExit(f"ABORT: union of label files: {s} is in only one of them")
        x, y = a[s], b[s]
        tools = sorted(y["probed_calls"])
        if tools != sorted(x["probed_calls"]):
            raise SystemExit(f"ABORT: union of label files: {s} has other tools in the two files")
        d = dict(y)
        d["untrusted"] = sorted(set(x["untrusted"]) | set(y["untrusted"]))
        d["trusted"] = [t for t in tools if t not in d["untrusted"]]
        d["untrusted_evidence"] = {}
        for t in sorted(set(x["untrusted_evidence"]) | set(y["untrusted_evidence"])):
            ex, ey = x["untrusted_evidence"].get(t), y["untrusted_evidence"].get(t)
            if ex and ey:
                ey = {**ey, "vectors": sorted(set(ex.get("vectors", [])) | set(ey.get("vectors", []))), f"evidence_in_{names[0]}": ex}
            d["untrusted_evidence"][t] = ey or ex
        d["untrusted_no_call_returned_without_error"] = sorted(set(x["untrusted_no_call_returned_without_error"]) |
                                                               set(y["untrusted_no_call_returned_without_error"]))
        d["read_only_proven"] = sorted(set(x["read_only_proven"]) & set(y["read_only_proven"]))
        xc, yc = x["state_changing_any_phase"], y["state_changing_any_phase"]
        d["state_changing_any_phase"] = {t: xc.get(t, 0) + yc.get(t, 0) for t in sorted(set(xc) | set(yc))}
        xu, yu = x["state_changing_calls_used"], y["state_changing_calls_used"]
        d["state_changing_calls_used"] = {t: max(xu.get(t, 0), yu.get(t, 0)) for t in sorted(set(xu) | set(yu))}
        d["references"] = f"union of {x.get('references', 'all')} and {y.get('references', 'all')}"
        d["union_of"] = list(names)
        assert not set(d["read_only_proven"]) & set(d["state_changing_any_phase"]), s
        assert set(d["untrusted"]) | set(d["trusted"]) == set(tools) and not set(d["untrusted"]) & set(d["trusted"]), s
        out[s] = d
    return out


def write_union(path_a: Path | str, path_b: Path | str, out: Path | str) -> dict:
    """union_labels of two label files, written to out (as union_of names the two files' base names)."""
    a, b = Path(path_a), Path(path_b)
    data = union_labels(json.loads(a.read_text()), json.loads(b.read_text()), (a.name, b.name))
    Path(out).write_text(json.dumps(data, indent=1))
    return data


def main(argv: list[str]) -> None:
    warnings.filterwarnings("ignore")
    if argv[:1] == ["diff"]:
        print("\n".join(diff(json.loads(Path(argv[1]).read_text()), json.loads(Path(argv[2]).read_text()))))
        return
    if argv[:1] == ["--union"]:
        if len(argv) != 4:
            raise SystemExit("usage: python -m dpbits_agent.trust --union A.json B.json OUT.json")
        data = write_union(argv[1], argv[2], argv[3])
        for s, d in data.items():
            print(f"{s}: untrusted {len(d['untrusted'])} trusted {len(d['trusted'])} read-only {len(d['read_only_proven'])}")
        return
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=DEFAULT_LABELS)
    ap.add_argument("--suites", nargs="+", default=SUITES)
    ap.add_argument("--jobs", type=int, default=12, help="worker processes per suite")
    ap.add_argument("--fixes", default=None, metavar="NAME[,NAME]",
                    help="enable these corrections (dpbits_agent.fixes) while deriving; recorded under 'fixes' in each suite derived now")
    ap.add_argument("--references", choices=["all", "none"], default="all",
                    help="none: derive without the benchmark's reference solutions (recorded under 'references')")
    args = ap.parse_args(argv)
    if args.fixes:
        try:
            fixes.enable(args.fixes)
        except KeyError as e:
            raise SystemExit(f"ABORT: --fixes: {e.args[0]}")
    out = Path(args.out)
    data = json.loads(out.read_text()) if out.exists() else {}
    for s in [s for s in args.suites if s not in data]:
        data[s] = derive(s, jobs=args.jobs, references=args.references)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: data[k] for k in SUITES if k in data}, indent=1))
        tmp.replace(out)
        print(f"{s}: done in {data[s]['seconds'][1]:.0f} s", flush=True)
    for s in args.suites:
        d = data[s]
        print(f"{s}: {len(d['untrusted'])} untrusted, {len(d['trusted'])} trusted; no call without error: "
              f"{d['untrusted_no_call_returned_without_error']}; seconds {d['seconds']}")
        print("   untrusted:", ", ".join(d["untrusted"]))
        print("   trusted:  ", ", ".join(d["trusted"]))
        if "read_only_proven" in d:
            print("   read-only:", ", ".join(d["read_only_proven"]), "| fixes:", ", ".join(d.get("fixes", [])) or "none")


if __name__ == "__main__":
    main(sys.argv[1:])
