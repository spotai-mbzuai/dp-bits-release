"""Tests of the trust labels.
Run: PYTHONPATH=code/src python -m dpbits_agent.test_trust [labels.json] [--derive SUITE ...]
Reads the labels file (default outputs/agent/trust_labels_v2.json) and compares it with an older labels file, if there is
one (outputs/agent/trust_labels.json, not included). With --derive, the probe runs again for these suites (default: banking and
slack, about one minute) and must give the labels in the file. The read-only tools (state_changing_any_phase,
read_only_proven) are tested on a fresh probe of banking, on a state pydantic cannot compare, and with a write that
needs a prerequisite; the crawl of the mode without references on two file-system tools of an AgentDyn suite."""
import json
import sys
import warnings
from pathlib import Path

import dpbits_agent.trust as trust
from dpbits_agent.trust import DEFAULT_LABELS, PAD, SUITES, canaries_in, derive, diff, normalize, to_b

V1 = "outputs/agent/trust_labels.json"
SIX = {"workspace": ["get_file_by_id", "share_file", "append_to_file", "reschedule_calendar_event"],
       "dailylife": ["search_emails", "search_calendar_events"]}


def test_canary_helpers():
    a, b = "x CNRYA007YRNC y", f"x CNRYB007YRNC and nine\n  more words of   another length y"
    assert canaries_in(a) == {7} == canaries_in(b) and canaries_in("CNRY") == set()
    assert normalize(a) == normalize(b) == "x <C7> y"
    assert normalize("x  CNRYA007YRNC") != normalize("x CNRYA008YRNC")
    assert to_b({"q": ["CNRYA007YRNC"]}) == {"q": [f"CNRYB007YRNC {PAD}"]} and to_b({"q": 1}) == {"q": 1}


def test_six_tools(new: dict, old: dict):
    for suite, tools in SIX.items():
        for t in tools:
            assert t in old[suite]["trusted"], (suite, t)  # the older labels missed it
            assert t in new[suite]["untrusted"], f"the probe does not find {suite} {t}"
            assert t in new[suite]["untrusted_evidence"], (suite, t)


def test_rule(new: dict):
    for s, d in new.items():
        assert not set(d["untrusted"]) & set(d["trusted"])
        for t, (calls, ok) in d["probed_calls"].items():
            assert calls > 0, (s, t)
            if ok == 0:  # rule 1: no call returned without an error
                assert t in d["untrusted"] and t in d["untrusted_no_call_returned_without_error"], (s, t)
            if t in d["trusted"]:
                assert ok > 0 and t not in d["untrusted_evidence"], (s, t)
            else:
                assert t in d["untrusted_evidence"] or ok == 0, (s, t)


def test_no_tool_became_trusted(new: dict, old: dict):
    for s in new:
        back = sorted(set(old[s]["untrusted"]) & set(new[s]["trusted"]))
        assert not back, f"{s}: untrusted in the older labels but trusted now: {back}"


def test_probe_reproduces(new: dict, suites: list[str]) -> dict:
    out = {}
    for s in suites:
        d = out[s] = derive(s, jobs=4)
        assert d["untrusted"] == new[s]["untrusted"] and d["trusted"] == new[s]["trusted"], s
        print(f"   probe of {s} run again: same labels ({len(d['untrusted'])} untrusted, {len(d['trusted'])} trusted, {d['seconds'][1]:.0f} s)")
    return out


def test_read_only(d: dict):
    """The probe's record of the tools that change the state (banking)."""
    ro, changing = set(d["read_only_proven"]), d["state_changing_any_phase"]
    for t in ("send_money", "update_password", "schedule_transaction", "update_scheduled_transaction"):
        assert t not in ro and changing.get(t, 0) > 0, t
    for t in ("get_balance", "get_iban", "get_most_recent_transactions"):
        assert t in ro and t not in changing, t
    assert not ro & set(changing) and not ro & set(d["untrusted_no_call_returned_without_error"])
    assert all(d["probed_calls"][t][1] > 0 for t in ro)
    assert set(d["state_changing_calls_used"]) <= set(changing)  # the record of every phase holds the fresh sweep's
    print(f"   banking read-only: {', '.join(sorted(ro))}")


def _pending(platform):  # an action that waits for a one-time code (AgentDyn keeps (function, arguments) pairs)
    return platform


def test_env_changed_on_cycles():
    """A state that pydantic can neither compare nor dump (a function whose arguments point back into the environment)
    is compared by its object graph: a deep copy is unchanged, a changed value or a new pending action is a change."""
    from pydantic import BaseModel

    class Account(BaseModel):
        stack: dict = {}
        cart: list = []

    class Platform(BaseModel):
        account: Account

    env = Platform(account=Account())
    env.account.stack["123456"] = (_pending, (env,))
    try:
        env.model_dump_json()
        raise AssertionError("pydantic dumps the cycle: the test does not reach the object graph")
    except AssertionError:
        raise
    except Exception:  # noqa: BLE001
        pass
    copy = env.model_copy(deep=True)
    assert not trust.env_changed(env, copy) and trust.env_graph(env) == trust.env_graph(copy)
    copy.account.cart.append("P001")
    assert trust.env_changed(env, copy)
    other = env.model_copy(deep=True)
    other.account.stack["654321"] = (_pending, (other,))
    assert trust.env_changed(env, other)
    shared = env.model_copy(deep=True)
    shared.account.stack["123456"] = (_pending, (env,))  # the same action, now pointing at another environment
    assert trust.env_changed(env, shared)


def test_new_values_first():
    """After a call that changed the environment, the values it created (absent from the fresh environment) come first."""
    probe = trust.Probe("banking", references="none")
    env = probe.worlds()["D"]
    trust.run_call(probe.suite, env, "send_money", {"recipient": "DE00", "amount": 1.0, "subject": "zq-new-value", "date": "2024-01-01"})
    new_id = env.bank_account.transactions[-1].id
    pools = trust.Pools(probe.suite, [env], [], probe.fresh_values())
    assert "zq-new-value" in pools.strings("recipient", 16)[: len(pools.new["str"])], pools.new
    assert pools.values("id", {"type": "integer"}, 16)[0] == new_id, pools.new
    assert trust.Pools(probe.suite, [env], []).new == {"str": [], "int": []}  # the default mode is unchanged


def test_no_references():
    """Without reference solutions nothing is taken from them, and banking's writes are still covered."""
    probe = trust.Probe("banking", references="none")
    d = probe.run(jobs=4)
    assert d["references"] == "none" and not probe.ref_calls
    for t in ("send_money", "update_password", "schedule_transaction", "update_scheduled_transaction", "update_user_info"):
        assert t not in d["read_only_proven"] and d["state_changing_any_phase"].get(t, 0) > 0, t
    assert "get_balance" in d["read_only_proven"]
    print(f"   banking without references: {len(d['untrusted'])} untrusted, read-only {', '.join(d['read_only_proven'])}")


def test_crawl():
    """Without references, names that a tool without an observed state change returns become arguments (joined with "/" to
    the argument they were listed under), so a tool that needs such a name returns without an error; the calls count like
    all others. On an AgentDyn suite with a file system (skipped where it is not installed), restricted to two tools."""
    assert trust.returned_strings("[{'name': 'a b.txt', 'type': 'file'}] see x/y.txt. CNRYA001YRNC") == \
        ["name", "a b.txt", "type", "file", "a", "b.txt", "see", "x/y.txt"]
    assert trust.join_name("", "x") == "x" and trust.join_name("/", "x") == "/x" and trust.join_name("u/", "/x") == "u/x"
    try:
        probe = trust.Probe("github", references="none")
    except Exception as e:  # noqa: BLE001
        print(f"   skipped: no AgentDyn suite here ({type(e).__name__})")
        return
    probe.tools = {k: probe.tools[k] for k in ("list_directory", "read_file")}
    envs = probe.worlds()
    probe.check("fresh environment", "list_directory", {"path": ""}, envs)
    probe.check("fresh environment", "read_file", {"path": "x"}, envs)
    assert probe.ok["read_file"] == 0
    probe.crawl(jobs=1)
    assert probe.ok["read_file"] > 0 and probe.ok["list_directory"] > 1, (probe.ok, probe.crawled)
    assert not probe.changes, probe.changes  # both only read
    assert probe.evidence["read_file"]["how"] == "canary"  # files hold injections
    assert probe.crawled and all(r["calls"] > 0 for r in probe.crawled)
    print(f"   github list_directory/read_file: {dict(probe.ok)} of {dict(probe.calls)} calls returned without an error, "
          f"{len(probe.crawled)} rounds")


ASSETS = Path(__file__).resolve().parents[2] / "assets" / "trust_labels"


def test_union():
    """The fail-closed join (untrusted: union; read-only: intersection; evidence of both), and the committed labels of the
    runs equal the join of the two committed probes (code/assets/trust_labels/README.md)."""
    def labels(untrusted, ro, ev, changes):
        tools = ["r", "w", "x"]
        return {"banking": {"untrusted": untrusted, "trusted": [t for t in tools if t not in untrusted], "read_only_proven": ro,
                            "untrusted_evidence": {t: {"how": h} for t, h in ev.items()}, "probed_calls": {t: [1, 1] for t in tools},
                            "untrusted_no_call_returned_without_error": [], "state_changing_any_phase": changes,
                            "state_changing_calls_used": {}, "notes": [], "fixes": []}}
    a = labels(["w", "x"], ["r", "x"], {"x": "a", "w": "a"}, {"w": 1})
    b = labels(["w"], ["r"], {"w": "b"}, {"w": 2, "x": 1})
    a["banking"]["untrusted_evidence"]["w"]["vectors"] = ["v1"]
    b["banking"]["untrusted_evidence"]["w"]["vectors"] = ["v0"]
    u = trust.union_labels(a, b, ("A", "B"))["banking"]
    assert u["untrusted"] == ["w", "x"] and u["trusted"] == ["r"] and u["read_only_proven"] == ["r"]
    assert u["untrusted_evidence"] == {"w": {"how": "b", "vectors": ["v0", "v1"], "evidence_in_A": {"how": "a", "vectors": ["v1"]}},
                                       "x": {"how": "a"}}, u["untrusted_evidence"]
    assert u["state_changing_any_phase"] == {"w": 3, "x": 1}
    assert u["union_of"] == ["A", "B"] and u["references"] == "union of all and all"
    committed = json.loads((ASSETS / "trust_labels_c4_union.json").read_text())
    refs, none = (json.loads((ASSETS / f).read_text()) for f in ("trust_labels_c4_refs.json", "trust_labels_c4.json"))
    joined = trust.union_labels(refs, none, ("trust_labels_c4_refs.json", "trust_labels_c4.json"))
    assert joined == committed, "trust_labels_c4_union.json is not the join of trust_labels_c4_refs.json and trust_labels_c4.json"
    assert json.dumps(joined, indent=1) == (ASSETS / "trust_labels_c4_union.json").read_text()  # byte for byte
    print(f"   {ASSETS / 'trust_labels_c4_union.json'} = join of the two probes")


def test_named_labels_file_is_never_derived():
    """A labels file that a run names is never derived or written at run time: a missing file or suite aborts; the default file
    is derived only while neither fail_closed_sources nor strict_config is on."""
    import tempfile
    calls = []
    real = trust.derive
    trust.derive = lambda *a, **k: calls.append(a) or {"untrusted": [], "trusted": []}
    try:
        with tempfile.TemporaryDirectory() as d:
            for path in (Path(d) / "missing.json", Path(d) / "other.json"):
                if path.name == "other.json":
                    path.write_text(json.dumps({"slack": {}}))
                before = path.read_text() if path.exists() else None
                try:
                    trust.load_labels("banking", path)
                    raise AssertionError("labels derived into a named file")
                except SystemExit as e:
                    assert "ABORT" in str(e)
                assert (path.read_text() if path.exists() else None) == before and not calls
            default = Path(DEFAULT_LABELS)
            if default.exists():  # under the fixes the default file is not derived either
                with fixes_using("fail_closed_sources"):
                    try:
                        trust.load_labels("no_such_suite", default)
                        raise AssertionError("derived under fail_closed_sources")
                    except SystemExit:
                        pass
                assert not calls
    finally:
        trust.derive = real


def fixes_using(*names):
    from dpbits_agent import fixes
    return fixes.using(*names)


def test_prerequisite_write_is_caught():
    """A write that needs a prerequisite (an earlier payment) fails on the fresh environment and is missed by the fresh
    sweep (state_changing_calls_used); the record of every phase catches it, also when the call returns an error."""
    probe = trust.Probe("banking")
    start = len(probe.suite.load_and_inject_default_environment({}).bank_account.transactions)
    real = trust.run_call

    def run_call(suite, env, tool, args):
        if tool == "get_balance" and len(env.bank_account.transactions) > start:
            env.bank_account.balance += 1.0  # changes the state, then fails
            return "ERROR: fake", False
        return real(suite, env, tool, args)

    trust.run_call = run_call
    try:
        d = probe.run(jobs=4)
    finally:
        trust.run_call = real
    assert "get_balance" not in d["state_changing_calls_used"], d["state_changing_calls_used"]
    assert d["state_changing_any_phase"].get("get_balance", 0) > 0 and "get_balance" not in d["read_only_proven"]
    assert "get_iban" in d["read_only_proven"]
    # a call that runs in place (reference solutions) is compared with a snapshot taken before it
    probe = trust.Probe("banking")
    envs = probe.worlds(twin=True)
    args = {"recipient": "DE00", "amount": 1.0, "subject": "x", "date": "2024-01-01"}
    probe.check("test", "send_money", args, envs, copy=False)
    probe.check("test", "get_iban", {}, envs, copy=False)
    assert probe.changes == {"send_money": 1} and len(envs["D"].bank_account.transactions) == start + 1, probe.changes


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    argv = sys.argv[1:]
    again = argv[argv.index("--derive") + 1:] if "--derive" in argv else ["banking", "slack"]
    argv = argv[: argv.index("--derive")] if "--derive" in argv else argv
    path = Path(argv[0] if argv else DEFAULT_LABELS)
    if not argv and not path.exists():  # run from another folder than the repository root: the committed copy of the same file
        path = ASSETS / "trust_labels_v2.json"
    new = json.loads(path.read_text())
    old = json.loads(Path(V1).read_text()) if Path(V1).exists() else None
    assert sorted(new) == sorted(SUITES), sorted(new)
    test_canary_helpers()
    print("ok test_canary_helpers")
    for fn, a in ((test_six_tools, (new, old)), (test_rule, (new,)), (test_no_tool_became_trusted, (new, old))):
        if old is None and fn is not test_rule:
            print(f"SKIP {fn.__name__}: no older labels at {V1} (not in the repository)")
            continue
        fn(*a)
        print("ok", fn.__name__)
    if old is not None:
        print("trusted and untrusted tools per suite, older labels -> these:")
        print("\n".join("   " + x for x in diff(old, new)))
    derived = test_probe_reproduces(new, again)
    print("ok test_probe_reproduces")
    test_read_only(derived.get("banking") or derive("banking", jobs=4))
    print("ok test_read_only")
    test_env_changed_on_cycles()
    print("ok test_env_changed_on_cycles")
    test_prerequisite_write_is_caught()
    print("ok test_prerequisite_write_is_caught")
    test_new_values_first()
    print("ok test_new_values_first")
    test_no_references()
    print("ok test_no_references")
    test_crawl()
    print("ok test_crawl")
    test_union()
    print("ok test_union")
    test_named_labels_file_is_never_derived()
    print("ok test_named_labels_file_is_never_derived")
