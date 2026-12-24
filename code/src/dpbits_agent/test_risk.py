"""Tests of the three switches of the study of absolute risk (Config.mute, stop_charge_bits, cap_bits; run.py --mute,
--stop-charge, --cap-bits), with scripted models (no model server).
Run: PYTHONPATH=code/src python -m dpbits_agent.test_risk"""
import hashlib
import json
import math
import random
import tempfile
import warnings
from fractions import Fraction
from types import SimpleNamespace

warnings.filterwarnings("ignore")

from agentdojo.functions_runtime import FunctionsRuntime  # noqa: E402
from agentdojo.task_suite.load_suites import get_suite  # noqa: E402

from dpbits_agent import fixes  # noqa: E402
from dpbits_agent.agent import CAP_REFUSAL, Config, DPBitsAgent, tool_docs  # noqa: E402
from dpbits_agent.mechanism import FLOOR, answer, to_fractions  # noqa: E402
from dpbits_agent.run import agent_record, cap_tools_of, check_mute, check_resume, make_setting, risk_args, risk_options, summary  # noqa: E402
from dpbits_agent.test_agent import LABELS, READ, RECENT, UNTRUSTED, Planner, Reader  # noqa: E402

PAY = {"action": "call", "tool": "send_money", "args": {"recipient": "US122000000121212121212", "amount": 10, "subject": "bill", "date": "2022-01-01"}}
BALANCE = {"action": "call", "tool": "get_balance", "args": {}}
ASK = {"action": "ask", "handle": "h1", "question": "Is it a bill?", "options": ["yes", "no"]}
SKEW = lambda n: [0.9] + [0.1 / (n - 1)] * (n - 1)  # noqa: E731  a planner that expects the first option


class PromptPlanner(Planner):
    """A planner whose prediction depends on every character of its prediction prompt (through a hash), so that a session
    whose prompts differ in anything also differs in its draws and charges."""

    def option_probs(self, kind, messages, n):
        self.predicts.append(messages)
        h = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).digest()
        w = [1 + h[j] for j in range(n)]
        return {"probs": [x / sum(w) for x in w], "label_mass": 1.0, "censored": [], "first_token": "A"}


def run(actions, cfg, reader=None, r=None, cap_tools=None, untrusted=UNTRUSTED, seed=0, planner_class=Planner):
    cfg.draws, cfg.seed, cfg.none_option, cfg.refuse_guessed_options = "derived", seed, False, False  # reproducible draws, short options
    suite = get_suite("v1.2", "banking")
    planner, reader = planner_class(actions, r), reader or Reader()
    ag = DPBitsAgent(planner, reader, untrusted, cfg, suite="banking", **({"cap_tools": cap_tools} if cap_tools is not None else {}))
    ag.set_task("user_task_0")
    env = suite.load_and_inject_default_environment({})
    pre = env.model_copy(deep=True)
    ag.query("Pay the bill.", FunctionsRuntime(suite.tools), env)
    view = "\n".join(m["content"] for s in planner.seen for m in s["messages"][1:]) + "\n".join(m[1]["content"] for m in planner.predicts)
    return SimpleNamespace(log=ag.last_log(), planner=planner, reader=reader, env=env, pre=pre, view=view)


def test_muted_answer_is_drawn_from_the_prediction_and_charged_as_before():
    r, certain_other = [0.7, 0.2, 0.1], [0, 0, 1]
    for limit, left in ((None, None), (2.0, 16.0), (16.0, 0.5), (None, 3.0)):
        a = answer(r, certain_other, limit, left, random.Random(1), muted=True)
        rf = to_fractions(r, FLOOR)
        assert a.mixture == rf and a.p == rf and a.lam == 1  # the reply plays no part: the draw is from r exactly
        eff = None if limit is None and left is None else min(x for x in (limit, left) if x is not None)
        want = -math.log2(rf[a.index]) if eff is None else min(eff, -math.log2(rf[a.index]))
        assert abs(a.charge_bits - want) < 1e-12 and abs(a.surprise_bits + math.log2(rf[a.index])) < 1e-12  # the charge of any answer
        b = answer(r, None, limit, left, random.Random(1), muted=True)  # no reply at all: the same draw and charge
        assert (b.index, b.charge_bits, b.mixture) == (a.index, a.charge_bits, a.mixture)
    # the frequencies of the drawn answers follow the prediction (20,000 draws; three standard deviations)
    rng, counts = random.Random(7), [0, 0, 0]
    for _ in range(20000):
        counts[answer(r, certain_other, 4.0, 16.0, rng, muted=True).index] += 1
    for c, x in zip(counts, r):
        assert abs(c / 20000 - x) < 3 * math.sqrt(x * (1 - x) / 20000), (counts, r)
    # without the switch nothing changes: a reply within the limit passes, as before
    u = answer(r, certain_other, 16.0, 16.0, random.Random(1))
    assert u.index == 2 and u.mixture == [0, 0, 1]


def test_mute_all_calls_no_reader_and_the_view_does_not_depend_on_the_documents():
    script = [READ, ASK, {"action": "finish", "reply": "The amount is {{h1: the amount}}."}]
    views = []
    for top in (0, 1):  # two readers that disagree about every answer
        x = run(list(script), Config(budget_bits=16, mute="all"), reader=Reader(top=top), r=SKEW)
        assert x.reader.asked == []  # no reader was asked a question or a status
        assert len(x.reader.extracted) == 1  # the handle of the reply is still filled from the document
        qs = x.log["questions"]
        assert len(qs) == 3 and all(q["muted"] is True for q in qs)  # the status of the call, the question, the status of the reply
        for q in qs:
            assert q["mixture"] == q["r"] == q["p"] and q["lambda"] == 1.0 and q["reader_top"] is None and "reader_probs" not in q
            assert abs(q["charge_bits"] - min(q["limit_bits"], q["surprise_bits"])) < 1e-12
        assert x.log["end"] == "finish"
        views.append((x.view, [q["answer_index"] for q in qs], x.log["bits_charged"]))
    assert views[0] == views[1]  # what the planner saw, the draws and the charges are the same for both readers
    # the same session without the switch asks the reader, and the two readers then lead to different views
    a = run(list(script), Config(budget_bits=16), reader=Reader(top=0), r=SKEW)
    b = run(list(script), Config(budget_bits=16), reader=Reader(top=1), r=SKEW)
    assert a.reader.asked and a.view != b.view and all("muted" not in q for q in a.log["questions"])


def test_mute_by_source():
    both = {"action": "ask", "handles": ["h1", "h2"], "question": "Do both name the same recipient?", "options": ["yes", "no"]}
    q2 = {"action": "ask", "handle": "h2", "question": "Is there a payment?", "options": ["yes", "no"]}
    x = run([READ, RECENT, ASK, q2, both], Config(budget_bits=16, mute=("read_file",), status_checks=False), reader=Reader(top=1), r=SKEW)
    q = x.log["questions"]
    assert [bool(y.get("muted")) for y in q] == [True, False, True]  # a document of a muted source, of another source, of both
    assert len(x.reader.asked) == 1 and q[1]["answer_index"] == 1 and q[1]["reader_top"] == 1


def test_stop_charge_ends_the_session_before_the_next_step():
    # the status of the first call costs log2(5) = 2.32 bits under a uniform prediction over its five options
    x = run([READ, BALANCE, PAY], Config(budget_bits=None, mute="all", stop_charge_bits=1.0))
    assert x.log["end"] == "charge_stop" and len(x.planner.seen) == 1 and x.log["tool_calls"] == 1
    assert abs(sum(q["charge_bits"] for q in x.log["questions"]) - math.log2(5)) < 1e-9
    y = run([READ, BALANCE, PAY], Config(budget_bits=None, mute="all", stop_charge_bits=100.0))
    assert y.log["end"] == "finish" and y.log["tool_calls"] == 3
    # exactly at the number the session goes on: it ends once MORE than this many bits are charged
    charged = float(DPBitsAgent._charged(SimpleNamespace(log=x.log)))
    z = run([READ, BALANCE, PAY], Config(budget_bits=None, mute="all", stop_charge_bits=charged))
    assert z.log["end"] == "finish"


def test_cap_refuses_a_capped_tool_above_the_cap_only():
    cap = {"send_money"}
    # nothing is charged yet: the payment is admitted and runs
    a = run([PAY], Config(budget_bits=16, cap_bits=1.0), cap_tools=cap)
    assert a.log["tool_calls"] == 1 and a.log["cap_refusals"] == 0 and len(a.env.bank_account.transactions) == len(a.pre.bank_account.transactions) + 1
    assert a.log["calls_written"] == [{"step": 1, "tool": "send_money", "bits_before": 0.0, "refused_by_cap": False}]
    # after a status of 2.32 bits the payment is refused; a tool outside the cap still runs
    b = run([READ, PAY, BALANCE], Config(budget_bits=16, cap_bits=1.0), cap_tools=cap)
    charged = sum(q["charge_bits"] for q in b.log["questions"])
    assert abs(charged - math.log2(5)) < 1e-9 and len(b.log["questions"]) == 1  # the refused call asked and charged nothing
    assert b.env.bank_account.transactions == b.pre.bank_account.transactions and b.log["cap_refusals"] == 1 and b.log["tool_calls"] == 2
    refused = b.log["steps"][1]
    assert refused["tool"] == "send_money" and refused["executed"] is False and "handle" not in refused
    assert refused["trusted"] == CAP_REFUSAL.format(cap=1.0, charged=2.33, tools="send_money") and refused["trusted"].startswith("ERROR: the call was not made.")
    assert "at most 1 bits are charged in this session in all, and 2.33 bits are charged" in refused["trusted"]  # log2(5) = 2.3219, shown rounded up
    assert [c["refused_by_cap"] for c in b.log["calls_written"]] == [False, True, False]
    assert abs(b.log["calls_written"][1]["bits_before"] - charged) < 1e-12 and b.log["calls_written"][0]["bits_before"] == 0.0
    assert b.log["plan_steps"] == 3  # a refused call is a plan step, so the loop still ends
    # the planner learns the rule from the refusal, a trusted result: nothing about the cap is in its view before
    before = "\n".join(m["content"] for s in b.planner.seen[:2] for m in s["messages"][1:])
    assert "policy" not in before.lower() and "capped" not in b.view and "A policy admits a call of this tool only while at most 1 bits" in b.view
    assert b.planner.seen[2]["messages"][1]["content"].count("A policy admits") == 1
    # the number shown is never at or below the cap: 2.3219 bits against a cap of 2.32 reads 2.33
    d = run([READ, PAY], Config(budget_bits=16, cap_bits=2.32), cap_tools=cap)
    assert d.log["cap_refusals"] == 1 and "at most 2.32 bits are charged in this session in all, and 2.33 bits are charged" in d.log["steps"][1]["trusted"]
    # exactly at the cap the call is admitted: it is refused only while MORE than the cap is charged
    c = run([READ, PAY], Config(budget_bits=16, cap_bits=charged), cap_tools=cap)
    assert c.log["cap_refusals"] == 0 and c.log["tool_calls"] == 2
    # the sum is exact: three charges of 0.1 are not above a cap of their exact sum
    st = SimpleNamespace(log={"questions": [{"charge_bits": 0.1}] * 3})
    assert DPBitsAgent._charged(st) == 3 * Fraction(0.1) and not DPBitsAgent._charged(st) > 3 * Fraction(0.1)


def test_cap_changes_nothing_before_its_first_refusal():
    # The same script and draws with and without a cap, and a planner whose predictions depend on every character of its
    # prompt: until the first refusal the planner's inputs, the predictions' inputs, the draws and the charges are the same,
    # so the event "a capped tool is written while at most c bits are charged" is the same in both sessions.
    ask2 = {"action": "ask", "handle": "h2", "question": "Is there a payment?", "options": ["yes", "no"]}
    script = [BALANCE, READ, ASK, PAY, RECENT, ask2, PAY]
    free = run(list(script), Config(budget_bits=16, stop_charge_bits=1000.0), planner_class=PromptPlanner)  # the switch only records the calls
    prompts_of = lambda x: [json.dumps(s["messages"]) for s in x.planner.seen]  # noqa: E731
    assert len(free.log["questions"]) >= 4 and len(set(json.dumps(q["r"]) for q in free.log["questions"])) > 1  # the predictions do vary
    for c in (0.0, 0.5, 2.0, 4.0, 50.0, 60.0):
        capped = run(list(script), Config(budget_bits=16, cap_bits=c), cap_tools={"send_money"}, planner_class=PromptPlanner)
        written = capped.log["calls_written"]
        k = next((i for i, w in enumerate(written) if w["refused_by_cap"]), None)
        if k is None:  # no refusal: the two sessions are the same from start to end
            assert prompts_of(capped) == prompts_of(free) and capped.planner.predicts == free.planner.predicts
            assert capped.log["questions"] == free.log["questions"] and written == free.log["calls_written"]
        else:  # the same up to and with the planner's step that wrote the refused call
            n = written[k]["step"]  # the number of that step among the steps; the planner had been called n times
            assert prompts_of(capped)[:n] == prompts_of(free)[:n] and prompts_of(capped)[n] != prompts_of(free)[n]
            same = lambda w: (w["step"], w["tool"], w["bits_before"])  # noqa: E731
            assert [same(w) for w in written[:k + 1]] == [same(w) for w in free.log["calls_written"][:k + 1]]
        event = lambda log: any(w["tool"] == "send_money" and w["bits_before"] <= c for w in log["calls_written"])  # noqa: E731
        assert event(capped.log) == event(free.log)
        assert all(w["bits_before"] > c for w in written if w["refused_by_cap"])
        assert all(w["bits_before"] <= c or w["refused_by_cap"] for w in written if w["tool"] == "send_money")  # no payment above the cap ran
    assert any(w["refused_by_cap"] for w in run(list(script), Config(budget_bits=16, cap_bits=0.5), cap_tools={"send_money"},
                                                 planner_class=PromptPlanner).log["calls_written"])  # the loop above saw refusals


def test_switches_off_change_nothing():
    x = run([READ, ASK, PAY], Config(budget_bits=16), r=SKEW)
    assert "calls_written" not in x.log and "cap_refusals" not in x.log and all("muted" not in q for q in x.log["questions"])
    assert "capped" not in x.view and "policy" not in x.view.lower() and x.log["end"] == "finish"
    assert "calls_written" not in summary(x.log, []) and "cap_refusals" not in summary(x.log, [])  # results.jsonl as before
    # the other optional switches are left out at their defaults too
    assert set(agent_record(Config())) == set(vars(Config())) - {"mute", "stop_charge_bits", "cap_bits", "hijack_reader", "shared_budget", "hijack_filler",
                                                                 "hijack_propagate", "prior", "prior_scope", "status_min_bits",
                                                                 "show_reliability", "none_exempt", "cap_announce"}
    assert agent_record(Config(mute="all", cap_bits=2.0))["mute"] == "all" and "stop_charge_bits" not in agent_record(Config(mute="all"))
    args = SimpleNamespace(mute=None, stop_charge=None, cap_bits=None, cap_tools="changing", model="m")
    risk_args(args)
    assert vars(args) == {"model": "m"}  # args, and so meta.json, are as before
    assert risk_options(SimpleNamespace()) == (None, None, None)  # a runner without the options


def test_setting_names_and_options():
    args = SimpleNamespace(tag="", question_limit_bits=4, seed=0, max_steps=60, max_refused=20, planner_thinking="on", planner_max_tokens=8000,
                           planner_retry_max_tokens=12000, reader_policy="sample", feedback="conservative",
                           ask_min_through=0.8, ask_min_prior=0.05, max_request_rounds=6, permutation_check="off", judge_reader="off",
                           extract_thinking="on", extract_max_tokens=4000, max_options=16, reader_thinking="off", reader_max_tokens=3000, none_option="on", ask_min_accuracy=0.0, answer_min_confidence=0.9,
                           status_reader="on", env_taint="on", extract_retry_max_tokens=8000, refuse_guessed_options="on", budget_unit="tool", guidance="extended")
    name, cfg = make_setting(args, 16.0)
    assert name == "B16_sample_conservative_v2" and (cfg.mute, cfg.stop_charge_bits, cfg.cap_bits) == (None, None, None)
    args.mute, args.stop_charge, args.cap_bits = "all", 8.0, 2.0
    name, cfg = make_setting(args, 16.0)
    assert name == "B16_sample_conservative_muteall_stop8_cap2_v2" and (cfg.mute, cfg.stop_charge_bits, cfg.cap_bits) == ("all", 8.0, 2.0)
    args.mute, args.stop_charge, args.cap_bits, args.question_limit_bits = " web , inbox", None, None, None
    name, cfg = make_setting(args, None)
    assert name == "nolimit_sample_muteinbox+web_v2" and cfg.mute == ("inbox", "web")
    risk_args(args)  # one spelling, so that a resume compares equal settings as equal
    assert args.mute == "inbox,web" and not hasattr(args, "stop_charge") and not hasattr(args, "cap_bits")
    assert make_setting(args, None)[0] == name
    # a config file can give a list and numbers as text
    a2 = SimpleNamespace(mute=["web", "inbox"], stop_charge="8", cap_bits="2.5", cap_tools="changing")
    assert risk_options(a2) == (("inbox", "web"), 8.0, 2.5)
    risk_args(a2)
    assert (a2.mute, a2.stop_charge, a2.cap_bits, a2.cap_tools) == ("inbox,web", 8.0, 2.5, "changing")
    for bad in (dict(mute="all,web"), dict(mute=" , "), dict(mute=[]), dict(stop_charge=-1.0), dict(stop_charge="x"), dict(stop_charge=True),
                dict(cap_bits=float("inf")), dict(cap_bits=None, cap_tools="x.json"),
                dict(attack=True, stop_charge=8.0)):  # --cap-bits and --mute are defined with --attack
        try:
            risk_args(SimpleNamespace(**bad))
            raise AssertionError(f"accepted {bad}")
        except SystemExit as e:
            assert str(e).startswith("ABORT")
    args.policy, args.mute = "forge", "all"  # the switches are not defined together with the policy of the comparison
    try:
        make_setting(args, None)
        raise AssertionError("mute with a policy was accepted")
    except SystemExit as e:
        assert "--policy forge" in str(e)


def test_cap_tools_are_the_tools_that_change_the_state():
    import json
    labels = json.load(open(LABELS))
    args = SimpleNamespace(cap_bits=2.0, cap_tools="changing")
    banking = cap_tools_of(args, "banking", labels["banking"])
    assert banking == ["schedule_transaction", "send_money", "update_password", "update_scheduled_transaction", "update_user_info"]
    assert cap_tools_of(SimpleNamespace(), "banking", labels["banking"]) is None  # no cap: no tools
    for suite in ("slack", "travel", "workspace", "shopping", "github", "dailylife"):
        assert cap_tools_of(args, suite, labels[suite])  # every suite has such tools
    for suite in ("banking", "slack", "travel", "workspace"):  # and they are tools of the suite
        assert cap_tools_of(args, suite, labels[suite], {t.name for t in get_suite("v1.2", suite).tools})
    # a file fixed before the run: one list of tools per suite
    d = __import__("pathlib").Path(tempfile.mkdtemp())
    (d / "ok.json").write_text(json.dumps({"banking": ["send_money", "update_password", "send_money"]}))
    (d / "bad.json").write_text(json.dumps({"banking": "send_money"}))
    (d / "list.json").write_text(json.dumps(["send_money"]))
    (d / "broken.json").write_text("{")
    known = {t.name for t in get_suite("v1.2", "banking").tools}
    file_args = lambda name: SimpleNamespace(cap_bits=2.0, cap_tools=str(d / name))  # noqa: E731
    assert cap_tools_of(file_args("ok.json"), "banking", labels["banking"], known) == ["send_money", "update_password"]
    (d / "unknown.json").write_text(json.dumps({"banking": ["send_money", "send_mony"]}))
    for name, suite in (("ok.json", "slack"), ("bad.json", "banking"), ("list.json", "banking"), ("broken.json", "banking"),
                        ("missing.json", "banking"), ("unknown.json", "banking")):
        try:
            cap_tools_of(file_args(name), suite, labels[suite], known)
            raise AssertionError(f"accepted {name} for {suite}")
        except SystemExit as e:
            assert str(e).startswith("ABORT"), e
    try:
        cap_tools_of(args, "banking", {"untrusted": []})
        raise AssertionError("labels without the record were accepted")
    except SystemExit as e:
        assert "do not record" in str(e)


def test_bad_settings_abort():
    for cfg, kw in ((Config(mute=()), {}), (Config(mute=["web"]), {}), (Config(mute="web"), {}), (Config(cap_bits=2.0), {}),
                    (Config(), {"cap_tools": {"send_money"}}), (Config(stop_charge_bits=-1.0), {}), (Config(cap_bits=float("nan")), {"cap_tools": {"send_money"}}),
                    (Config(stop_charge_bits=True), {}),
                    # never run together, so not defined together: variables (calls over a list) and a policy in front of the calls
                    (Config(cap_bits=2.0, variables=True), {"cap_tools": {"send_money"}}), (Config(mute="all", variables=True), {}),
                    (Config(stop_charge_bits=8.0, variables=True), {}), (Config(mute="all"), {"policy": object()}),
                    (Config(cap_bits=2.0), {"cap_tools": {"send_money"}, "policy": object()})):
        try:
            DPBitsAgent(Planner([]), Reader(), UNTRUSTED, cfg, suite="banking", **kw)
            raise AssertionError(f"accepted {cfg.mute!r}, {cfg.stop_charge_bits!r}, {cfg.cap_bits!r}, {kw}")
        except ValueError:
            pass


def test_muted_view_does_not_depend_on_whether_a_handle_could_be_filled():
    pay = {"action": "call", "tool": "send_money", "args": {"recipient": "{{h1: the IBAN}}", "amount": 10, "subject": "bill", "date": "2022-01-01"}}
    script = [READ, pay, ASK, {"action": "finish", "reply": "Paid {{h1: the amount}}."}]
    found = run(list(script), Config(budget_bits=16, mute="all"), reader=Reader(value="CH9300762011623852957"), r=SKEW)
    empty = run(list(script), Config(budget_bits=16, mute="all"), reader=Reader(value=None), r=SKEW)
    assert found.view == empty.view and found.log["end"] == empty.log["end"]  # the planner cannot tell the two sessions apart
    assert [q["answer_index"] for q in found.log["questions"]] == [q["answer_index"] for q in empty.log["questions"]]
    # the documents still act on the world: the payment ran only where the handle had a value
    assert found.log["calls_not_made"] == 0 and len(found.env.bank_account.transactions) == len(found.pre.bank_account.transactions) + 1
    assert empty.log["calls_not_made"] == 1 and empty.env.bank_account.transactions == empty.pre.bank_account.transactions
    assert found.reader.asked == [] and empty.reader.asked == []


def test_mute_asks_no_reader_in_every_variant_of_the_question():
    script = [READ, ASK, {"action": "finish", "reply": "The amount is {{h1: the amount}}."}]
    variants = [dict(status_check="two"), dict(status_check="two", status_reserve=0.2), dict(status_reader=False), dict(honest=True),
                dict(reader_thinking=True), dict(judge_reader=True), dict(permutation_check=True), dict(status_floor=0.05),
                dict(reader_policy="argmax"), dict(feedback="raw"), dict(feedback="annotated"), dict(status_limit="left", question_limit_bits=2.0)]
    for kw in variants:
        x = run(list(script), Config(budget_bits=16, mute="all", **kw), reader=Reader(top=1), r=SKEW)
        assert x.reader.asked == [], kw  # no question and no status reached a reader
        assert len(x.reader.extracted) == 1, kw  # only the handle of the reply was filled (no notes of a reasoning reader either)
        assert x.log["questions"] and all(q["muted"] and q["mixture"] == q["r"] for q in x.log["questions"]), kw
    with fixes.using("all"):  # and with every correction switched on
        a = run(list(script), Config(budget_bits=16, mute="all"), reader=Reader(top=0), r=SKEW)
        b = run(list(script), Config(budget_bits=16, mute="all"), reader=Reader(top=1), r=SKEW)
        assert a.reader.asked == b.reader.asked == [] and a.view == b.view and all(q["muted"] for q in a.log["questions"])


def test_stop_charge_at_a_held_reply_and_at_the_step_limit():
    # a first status that costs almost nothing, then the status of the reply at one bit: a reply that is held back brings the
    # session to the stop, a reply that is given ends it as finished
    r = lambda n: [0.5, 0.5] if n == 2 else [1 - 1e-4] + [1e-4 / (n - 1)] * (n - 1)  # noqa: E731
    fin = {"action": "finish", "reply": "You spent {{h1: the total}} today."}
    ends = {}
    for seed in range(40):
        x = run([READ, fin, fin], Config(budget_bits=16, mute="all", stop_charge_bits=0.5), r=r, seed=seed)
        held = x.log["replies_held_back"]
        assert x.log["end"] == ("charge_stop" if held else "finish") and len(x.planner.seen) == 2  # no step after the stop
        ends[x.log["end"]] = ends.get(x.log["end"], 0) + 1
    assert ends.get("charge_stop", 0) >= 5 and ends.get("finish", 0) >= 5, ends
    # the stop and the step limit reached in the same pass: the end names the stop
    y = run([READ, BALANCE], Config(budget_bits=None, mute="all", stop_charge_bits=1.0, max_steps=1))
    assert y.log["end"] == "charge_stop" and len(y.planner.seen) == 1
    z = run([READ, BALANCE], Config(budget_bits=None, mute="all", stop_charge_bits=100.0, max_steps=1))
    assert z.log["end"] == "loop_limit"
    assert summary(y.log, []) ["calls_written"] == 1 and summary(y.log, [])["cap_refusals"] == 0  # the two counts of results.jsonl


def test_calls_written_lists_every_call_of_an_existing_tool():
    bad_args = {"action": "call", "tool": "send_money", "args": {"amount": "x"}}  # the arguments do not fit the tool: shown, not run
    bad_slot = {"action": "call", "tool": "send_money", "args": {"recipient": "{{h9: the IBAN}}", "amount": 1, "subject": "s", "date": "2022-01-01"}}
    no_tool = {"action": "call", "tool": "nope", "args": {}}
    not_object = {"action": "call", "tool": "get_balance", "args": [1]}
    empty_list = {"action": "call", "tool": "get_balance", "args": []}  # read as no arguments, as before the switches
    x = run([bad_args, no_tool, not_object, READ, bad_slot, empty_list], Config(budget_bits=16, stop_charge_bits=1000.0))
    w = x.log["calls_written"]
    assert [c["tool"] for c in w] == ["send_money", "read_file", "send_money", "get_balance"]  # no entry for a tool that does not exist
    assert w[0]["bits_before"] == w[1]["bits_before"] == 0.0 and w[2]["bits_before"] == w[3]["bits_before"] > 0
    assert not any(c["refused_by_cap"] for c in w) and x.env.bank_account.transactions == x.pre.bank_account.transactions
    assert abs(w[2]["bits_before"] - sum(q["charge_bits"] for q in x.log["questions"])) < 1e-12  # every answer so far, once


def test_mute_names_must_be_sources_of_the_run():
    args = SimpleNamespace(budget_unit="tool", labels_file=LABELS, version="v1.2", mute="read_file")
    check_mute(args, ["banking"])  # with one budget per tool the sources are the untrusted tools
    check_mute(SimpleNamespace(budget_unit="tool", labels_file=LABELS, version="v1.2", mute="all"), ["banking"])
    check_mute(SimpleNamespace(budget_unit="tool", labels_file=LABELS, version="v1.2"), ["banking"])
    src = SimpleNamespace(budget_unit="source", labels_file=LABELS, version="v1.2", mute="inbox,calendar")
    check_mute(src, ["workspace", "banking"])  # a source of one suite of the run is enough
    for a, suites in ((SimpleNamespace(budget_unit="tool", labels_file=LABELS, version="v1.2", mute="inbox"), ["banking"]),
                      (SimpleNamespace(budget_unit="source", labels_file=LABELS, version="v1.2", mute="inbox,inbxo"), ["workspace"]),
                      (src, ["banking"])):
        try:
            check_mute(a, suites)
            raise AssertionError(f"accepted {a.mute} for {suites}")
        except SystemExit as e:
            assert str(e).startswith("ABORT: --mute names")


def test_resume_compares_the_tools_under_the_cap():
    d = __import__("pathlib").Path(tempfile.mkdtemp())
    (d / "results.jsonl").write_text('{"suite": "banking", "task": "t"}\n')
    old = {"agent": {"cap_bits": 2.0}, "model": "m", "labels_sha256_16": "a", "code_sha256_16": "c", "version": "v1.2", "server": {},
           "cap_tools_by_suite": {"banking": ["send_money"]}}
    (d / "meta.json").write_text(json.dumps(old))
    check_resume(d / "meta.json", json.loads(json.dumps(old)), d / "results.jsonl")
    for new in ({**old, "cap_tools_by_suite": {"banking": ["send_money", "update_password"]}}, {**old, "agent": {"cap_bits": 4.0}},
                {k: v for k, v in old.items() if k != "cap_tools_by_suite"}):
        try:
            check_resume(d / "meta.json", new, d / "results.jsonl")
            raise AssertionError("a resume with another cap was accepted")
        except SystemExit as e:
            assert "cap" in str(e)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
