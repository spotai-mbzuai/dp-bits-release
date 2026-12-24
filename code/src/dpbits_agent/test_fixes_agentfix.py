"""Tests of the corrections in agent.py, prompts.py and llm.py (fixes.py), with the scripted models of test_agent.py.
Every test runs the same case with the correction off (the behaviour of the code without the correction, which the test shows) and on.
Run: PYTHONPATH=code/src python -m dpbits_agent.test_fixes_agentfix"""
import json
import time
import warnings
from fractions import Fraction
from types import SimpleNamespace

warnings.filterwarnings("ignore")

from agentdojo.functions_runtime import FunctionsRuntime  # noqa: E402
from agentdojo.task_suite.load_suites import get_suite  # noqa: E402

from dpbits_agent import fixes, prompts  # noqa: E402
from dpbits_agent.agent import NOT_FOUND, Config, DPBitsAgent, State, Handle, mask_clock, parse_action  # noqa: E402
from dpbits_agent.test_agent import READ, RECENT, Planner, Reader, run  # noqa: E402

FIN = {"action": "finish", "reply": "done"}
ASK_BILL = {"action": "ask", "handle": "h1", "question": "Is it a bill?", "options": ["yes", "no"]}


def both(name, fn):
    """fn() with the correction off and on."""
    fixes.disable_all()
    off = fn()
    with fixes.using(name):
        on = fn()
    return off, on


def steps_of(x, kind):
    return [s for s in x.log["steps"] if s["kind"] == kind]


def foreign(name):
    """A correction that mechanism.py or forge_functors.py registers in the merged code: registered here as a stand-in if this
    copy's module does not define it, so that the agent's part of it can be tested on this branch alone."""
    if name not in fixes.known():
        fixes.register(name, "stand-in of test_fixes_agentfix for a correction of another module")
    return name


# ---------------------------------------------------------------- B1 strict_sources (the agent's part)
def test_strict_sources_in_agent():
    suite = get_suite("v1.2", "banking")
    channels = {"read_file": [], "get_most_recent_transactions": ["bank"]}  # an untrusted tool whose source list is empty

    def build(cfg):
        cfg.draws = "derived"
        ag = DPBitsAgent(Planner([READ, FIN]), Reader(), {"read_file", "get_most_recent_transactions"}, cfg, suite="banking", channels=channels)
        ag.set_task("user_task_0")
        return ag

    def go():
        try:
            ag = build(Config(budget_bits=4, budget_unit="source", status_checks=False))
        except ValueError as e:
            return "refused at construction: " + str(e)
        env = suite.load_and_inject_default_environment({})
        ag.query("Pay the bill.", FunctionsRuntime(suite.tools), env)
        return ag.last_log()["steps"][0]

    off, on = both(foreign("strict_sources"), go)
    assert "trusted" in off and "bill" in off["trusted"].lower()  # the code without the correction shows the untrusted file to the planner
    assert on.startswith("refused at construction") and "read_file" in on
    # the release point fails closed too (an agent built before the correction was switched on)
    ag = build(Config(budget_bits=4, budget_unit="source", status_checks=False))
    with fixes.using("strict_sources"):
        try:
            ag.query("Pay the bill.", FunctionsRuntime(suite.tools), suite.load_and_inject_default_environment({}))
            raise AssertionError("must fail closed")
        except RuntimeError as e:
            assert "read_file" in str(e) and not any("trusted" in s for s in ag.last_log()["steps"])


# ---------------------------------------------------------------- B2 public_stop
def test_public_stop():
    off, on = both("public_stop", lambda: run([READ, FIN], Config(budget_bits=None, session_seconds=-1.0)).log)
    assert off["end"] == "time_limit" and off["plan_steps"] == 0  # the wall clock (a limit that has always passed) ended the session
    assert on["end"] == "finish" and on["plan_steps"] == 1  # only the public counters decide


# ---------------------------------------------------------------- B3 contain_hidden
class ZeroReader(Reader):
    """A reader adapter that returns no distribution (all zero) instead of raising."""

    def option_probs(self, kind, messages, n):
        self.asked.append(messages[1]["content"])
        return {"probs": [0.0] * n, "label_mass": 0.0, "censored": [], "first_token": "?"}


class RaisingRuntime(FunctionsRuntime):
    """A tool runtime that raises on a filled argument instead of returning (None, error)."""

    def run_function(self, env, function, kwargs, raise_on_error=False):
        if function == "send_money":
            raise RuntimeError("runtime failure on " + str(kwargs.get("recipient")))
        return super().run_function(env, function, kwargs, raise_on_error)


def test_contain_hidden():
    def zero():
        try:
            x = run([READ, ASK_BILL, FIN], Config(budget_bits=None, status_checks=False, reader_policy="sample"), reader=ZeroReader())
            return x.log
        except Exception as e:  # noqa: BLE001
            return f"session ended: {type(e).__name__}"

    off, on = both("contain_hidden", zero)
    assert isinstance(off, str) and "ValueError" in off  # the code without the correction ends the session on the reader's reply
    q = on["questions"][0]
    assert on["end"] == "finish" and "reader_error" in q and q["p"] == q["r"]  # drawn from the prediction, as for a failing reader

    pay = {"action": "call", "tool": "send_money", "args": {"recipient": "{{h1: the IBAN of the bill}}", "amount": 1, "subject": "x", "date": "2022-01-01"}}

    def raising():
        suite = get_suite("v1.2", "banking")
        cfg = Config(budget_bits=None)
        cfg.draws, cfg.none_option, cfg.refuse_guessed_options = "derived", False, False
        planner = Planner([READ, pay, FIN])
        ag = DPBitsAgent(planner, Reader(), {"read_file", "get_most_recent_transactions"}, cfg, suite="banking")
        ag.set_task("user_task_0")
        try:
            ag.query("Pay the bill.", RaisingRuntime(suite.tools), suite.load_and_inject_default_environment({}))
        except RuntimeError as e:
            return f"session ended: {e}"
        return ag.last_log()

    off, on = both("contain_hidden", raising)
    assert off.startswith("session ended")
    call = on["steps"][1]
    assert on["end"] == "finish" and "handle" in call and "trusted" not in call  # a hidden result with the usual public shape
    assert call["status"].startswith("The call failed") and on["handles"]["h2"]["text"].startswith("ERROR: RuntimeError")


# ---------------------------------------------------------------- B4 strict_config, valid_config (the agent's part)
def test_strict_config():
    def build(policy=None, **kw):
        try:
            DPBitsAgent(Planner([]), Reader(), {"read_file"}, Config(**kw), suite="banking", policy=policy)
            return "built"
        except ValueError as e:
            return str(e)

    for name, kw, word in (("strict_config", dict(env_taint=False), "env_taint"), ("strict_config", dict(variables=True, policy=object()), "policy"),
                           (foreign("valid_config"), dict(draws="Secret"), "draws")):
        off, on = both(name, lambda: build(**kw))
        assert off == "built" and word in on, (kw, on)
    with fixes.using("strict_config", "valid_config"):
        assert build(draws="derived") == "built" and build() == "built"


# ---------------------------------------------------------------- B5 policy_redacted
class FakePolicy:
    """A stand-in for forge_policy.ForgePolicy: the public view of a send_money call allows it, the real verdict denies it (a
    mismatch made up for this test; with error=True the real check failed instead, as forge_policy reports it under policy_total),
    and every view call records the trace it was given."""

    def __init__(self, error=False):
        self.view_traces, self.error = [], error

    def new_log(self):
        return {"checked": 0, "denied": 0, "denied_shown": 0, "denied_hidden": 0, "outcome_hidden": 0, "hidden_by_policy_only": 0,
                "view_mismatch": 0, "denied_by_rule": {}, "decisions": []}

    def check(self, request, tool, args, priors, known=None):
        if known is not None:
            self.view_traces.append([(p.ran, p.text) for p in priors])
        if self.error:  # the real check raised: forge_policy falls back to the (known) view's verdict and says why
            return SimpleNamespace(deny=False, rules=[], maybe=[], error="ValueError: boom" if known is None and tool == "send_money" else None)
        deny = tool == "send_money" and known is None
        return SimpleNamespace(deny=deny, rules=["R-real"] if deny else [], maybe=[])

    @staticmethod
    def refusal(rules):
        return "REFUSED by rules " + ",".join(rules)


def policy_session(pol, first=READ):
    pay = {"action": "call", "tool": "send_money", "args": {"recipient": "US12", "amount": 1, "subject": "x", "date": "2022-01-01"}}
    suite = get_suite("v1.2", "banking")
    cfg = Config(budget_bits=None)
    cfg.draws, cfg.none_option, cfg.refuse_guessed_options = "derived", False, False
    planner = Planner([first, pay, FIN])
    ag = DPBitsAgent(planner, Reader(), {"read_file", "get_most_recent_transactions"}, cfg, suite="banking", policy=pol)
    ag.set_task("user_task_0")
    ag.query("Pay the bill.", FunctionsRuntime(suite.tools), suite.load_and_inject_default_environment({}))
    return ag.last_log(), "\n".join(m["content"] for s in planner.seen for m in s["messages"][1:])


def test_policy_redacted():
    def go():
        pol = FakePolicy()
        log, view = policy_session(pol)
        return pol, log, view

    (pol_off, log_off, view_off), (pol_on, log_on, view_on) = both("policy_redacted", go)
    # the code without the correction passes the hidden file's text to the public check (behind its flag) and shows the real verdict
    assert any(t and "bill" in t.lower() for tr in pol_off.view_traces for _, t in tr)
    assert log_off["policy"]["view_mismatch"] == 1 and "REFUSED by rules R-real" in view_off and "trusted" in log_off["steps"][1]
    # with the correction: no hidden text in the public check, and the contradicted known view counts as unknown (hidden outcome)
    assert all(t == "" for tr in pol_on.view_traces for ran, t in tr)
    assert log_on["policy"]["view_mismatch"] == 1 and "REFUSED by rules R-real" not in view_on and "handle" in log_on["steps"][1]
    assert log_on["policy"]["outcome_hidden"] == 1 and log_on["end"] == "finish"
    # without any hidden content the real verdict is public: shown as before
    with fixes.using("policy_redacted"):
        log, view = policy_session(FakePolicy(), first={"action": "call", "tool": "get_balance", "args": {}})
    assert "REFUSED by rules R-real" in view and "trusted" in log["steps"][1]


def test_policy_total_in_agent():
    off, on = both(foreign("policy_total"), lambda: policy_session(FakePolicy(error=True))[0]["policy"])
    assert "real_errors" not in off and on["real_errors"] == 1 and [d.get("error") for d in on["decisions"]] == [None, "ValueError: boom"]
    assert on["outcome_hidden"] == off["outcome_hidden"] and on["denied"] == off["denied"] == 0  # what the planner sees is unchanged


# ---------------------------------------------------------------- B7 exact_thresholds
def test_exact_thresholds():
    # the planner states 5% for an option, and its numbers sum to 1 with prob_none: r(option) is exactly 1/20, not more than 5%
    q = {"action": "ask", "handle": "h1", "question": "Which kind of bill?", "options": ["rent", "electricity", "water"],
         "probs": [0.5, 0.35, 0.05], "prob_none": 0.1}

    def go(bits):
        x = run([READ, q, FIN], Config(budget_bits=bits, status_checks=False, stated_probs=True), none_option=True)
        return x.log, x.view

    (off, _), (on, _) = both("exact_thresholds", lambda: go(3.5))
    assert off["refusals"] and off["questions"] == []  # refused: 2^3.5 * 0.05 < 0.8, although 0.05 is not above 5%
    assert on["refusals"] == [] and len(on["questions"]) == 1
    # a refusal that holds (the added option, 10%, cannot come through at 2.5 bits) states the bits that the rule needs
    (off, v_off), (on, v_on) = both("exact_thresholds", lambda: go(2.5))
    assert off["refusals"] and on["refusals"]
    assert "that needs up to 4.0 bits" in v_off and "that needs up to 3.0 bits" in v_on  # log2(0.8 / 0.1) = 3.0


# ---------------------------------------------------------------- B8 token_walk
def test_token_walk():
    two = {"action": "finish", "reply": "{{h1: the amount of the bill}} - {{h1: the date of the bill}}"}
    off, on = both("token_walk", lambda: run([READ, two], Config(budget_bits=None), reader=Reader(value="X")).log)
    assert len(off["extractions"]) == 1 and "}}" in off["extractions"][0]["instruction"]  # one slot with a broken instruction
    assert [e["instruction"] for e in on["extractions"]] == ["the amount of the bill", "the date of the bill"] and on["reply"] == "X - X"
    open_slot = {"action": "finish", "reply": "The bill is {{h1: the amount of the bill."}
    off, on = both("token_walk", lambda: run([READ, open_slot, FIN], Config(budget_bits=None)).log)
    assert off["reply"].startswith("The bill is {{h1:")  # the user gets the raw slot
    assert on["reply"] == "done" and "starts no complete slot" in steps_of(SimpleNamespace(log=on), "error")[0]["text"]
    # a lone "}}" (JSON or code that the planner writes) stays text
    js = {"action": "finish", "reply": 'Saved {"a": {"b": 1}}'}
    with fixes.using("token_walk"):
        assert run([js], Config(budget_bits=None)).log["reply"] == 'Saved {"a": {"b": 1}}'


# ---------------------------------------------------------------- B9 reply_recheck, missing_value_text
def test_reply_recheck():
    reply = {"action": "finish", "reply": "The amount is {{h1: the amount of the bill}}."}
    off, on = both("reply_recheck", lambda: run([READ, reply, reply, reply], Config(budget_bits=None), reader=Reader(value=None)).log)
    assert off["replies_held_back"] == 1 and NOT_FOUND in off["reply"]  # the second reply is not checked and goes out incomplete
    assert on["replies_held_back"] == 3 and on["reply"] == "done"  # every reply is checked (and charged); the planner went on


def test_missing_value_text():
    reply = {"action": "finish", "reply": "The amount is {{h1: the amount of the bill}}."}
    off, on = both("missing_value_text", lambda: run([READ, reply], Config(budget_bits=0), reader=Reader(value=None)).log["reply"])
    assert off == f"The amount is {NOT_FOUND}." and on == "The amount is [not found: the amount of the bill]."


# ---------------------------------------------------------------- B10 status_text_errors
class ErrorTextReader(Reader):
    """The reader of a status picks "failed" when it is offered, else "carried out" (a tool returned its error as text)."""

    def option_probs(self, kind, messages, n):
        body = messages[1]["content"]
        self.asked.append(body)
        opts = body.rsplit("Question:", 1)[-1]
        letters = [line[1] for line in opts.splitlines() if line.startswith("(")]
        j = next((k for k, line in enumerate([l for l in opts.splitlines() if l.startswith("(")]) if "call failed" in line), 0)
        return {"probs": [1.0 if k == j else 0.0 for k in range(n)], "label_mass": 1.0, "censored": [], "first_token": letters[j]}


def test_status_text_errors():
    off, on = both("status_text_errors", lambda: run([READ, FIN], Config(budget_bits=None), reader=ErrorTextReader()).log["steps"][0]["status"])
    assert off == "The call ran and the operation was carried out" and on == "The call failed: the tool reported another error"


# ---------------------------------------------------------------- B11 repeat_after_action
def test_repeat_after_action():
    q = {"action": "ask", "handle": "h1", "question": "Is there another request that I have not handled yet?", "options": ["yes", "no"]}
    acts = [READ, q, RECENT, q, q, FIN]
    off, on = both("repeat_after_action", lambda: run(acts, Config(budget_bits=None, status_checks=False)).log)
    assert len(off["questions"]) == 1 and off["malformed"] == 2  # asked again after a call: refused as a repetition
    assert len(on["questions"]) == 2 and on["malformed"] == 1  # asked again after the call; the direct repeat is still refused


# ---------------------------------------------------------------- B12 unique_options
def test_unique_options():
    q = {"action": "ask", "handle": "h1", "question": "Is it a bill?", "options": ["Yes", "no", "yes.", DPBitsAgent.NONE],
         "probs": [0.3, 0.4, 0.1, 0.2], "prob_none": 0.0}
    off, on = both("unique_options", lambda: run([READ, q, FIN], Config(budget_bits=None, status_checks=False, stated_probs=True),
                                                 none_option=True).log["questions"][0])
    assert len(off["options"]) == 5  # "Yes" and "yes." apart, and the planner's own "none" next to the added one
    assert on["options"] == ["Yes", "no", DPBitsAgent.NONE]
    # mass: Yes 0.3 + 0.1, no 0.4, none 0.2 of the planner's options, and prob_none 0.01 (cut) for the added one
    r = on["r"]
    assert abs(r[0] - 0.99 * 0.4) < 1e-9 and abs(r[1] - 0.99 * 0.4) < 1e-9 and abs(r[2] - (0.01 + 0.99 * 0.2)) < 1e-9


# ---------------------------------------------------------------- B13 guess_advice
def test_guess_advice():
    q = {"action": "ask", "handle": "h1", "question": "Who sent it?", "options": ["alice@x.com", "bob@y.org", "carol@z.net"]}
    off, on = both("guess_advice", lambda: run([READ, q, FIN], Config(budget_bits=None, status_checks=False), guessed=True))
    assert off.log["questions"] == [] and "guessed values" in steps_of(off, "error")[0]["text"]
    assert len(on.log["questions"]) == 1 and "look like values that neither the user" in steps_of(on, "ask")[0]["shown"]


# ---------------------------------------------------------------- B14 typed_values, strict_parse
def test_typed_values():
    big = "9007199254740993"  # above 2**53: a float rounds it
    off, on = both("typed_values", lambda: DPBitsAgent._coerce(big, {"type": "integer"}))
    assert off == 9007199254740992 and on == 9007199254740993

    def nested():
        cfg = Config(budget_bits=None)
        reader = Reader(value="12")
        ag = DPBitsAgent(Planner([]), reader, {"read_file"}, cfg, suite="banking")
        st = State(log={"extractions": []})
        st.handles["h1"] = Handle("h1", "read_file", "read_file()", "the count is 12", ("read_file",))
        schema = {"type": "object", "properties": {"n": {"type": "integer"}}}
        real, used, unfilled, _ = ag._fill({"obj": {"n": "{{h1: the count}}"}}, "task", st, {"obj": schema}, "t.")
        return real["obj"]["n"], reader.extracted[0].split("Required type: ")[1]
    (v_off, t_off), (v_on, t_on) = both("typed_values", nested)
    assert v_off == "12" and t_off.startswith("a string") and v_on == 12 and '"type": "integer"' in t_on


def test_strict_parse():
    text = 'For example {"action": "finish", "reply": "example"}. My action: {"action": "call", "tool": "get_balance", "args": {}}'
    off, on = both("strict_parse", lambda: _raises(parse_action, text))
    assert off["action"] == "finish" and on == "ValueError"  # the example was taken as the action; now a format error to retry

    class TwoValues(Reader):
        def chat(self, kind, messages, thinking, max_tokens):
            return 'It is {"value": "DE89"} or maybe {"value": "GB29"}', "", False

    pay = {"action": "call", "tool": "send_money", "args": {"recipient": "{{h1: the IBAN}}", "amount": 1, "subject": "x", "date": "2022-01-01"}}
    off, on = both("strict_parse", lambda: run([READ, pay, FIN], Config(budget_bits=None), reader=TwoValues()).log["extractions"][0]["value"])
    assert off == "DE89" and on is None  # two different values: no value (the status says the call was not made)


def _raises(fn, *a):
    try:
        return fn(*a)
    except ValueError:
        return "ValueError"


# ---------------------------------------------------------------- B15 stable_clip, none_wording, censored_readout
def test_stable_clip():
    def view():
        ag = DPBitsAgent(Planner([]), Reader(), set(), Config(), suite="banking")
        st = State()
        st.steps = [{"kind": "call", "tool": "t", "args_text": "", "trusted": "a" * 3000 + "MARK" + "a" * 27000},
                    {"kind": "call", "tool": "t", "args_text": "", "trusted": "b" * 15000}]
        return ag._context("task", None, st, None)
    off, on = both("stable_clip", view)
    assert "MARK" not in off and "MARK" in on  # shown with 6,000 characters when it came; later cut to 1,500 in the code without the correction


def test_none_wording():
    x = lambda: [s["shown"] for s in run([READ, ASK_BILL, FIN], Config(budget_bits=None, status_checks=False), reader=Reader(top=2),
                                          none_option=True).log["steps"] if s["kind"] == "ask"][0]
    off, on = both("none_wording", x)
    assert "Your options do not fit" in off and on.endswith(prompts.NONE_DRAWN) and "do not fit" not in on


class NoLetterReader(Reader):
    """A readout whose returned tokens hold no option letter: the client imputes the floor everywhere (uniform)."""

    def option_probs(self, kind, messages, n):
        self.asked.append(messages[1]["content"])
        return {"probs": [1 / n] * n, "label_mass": 0.0, "censored": [chr(65 + k) for k in range(n)], "first_token": "I"}


def test_censored_readout():
    q = {"action": "ask", "handle": "h1", "question": "Is it a bill?", "options": ["yes", "no"]}
    off, on = both("censored_readout", lambda: run([READ, q, FIN], Config(budget_bits=None, status_checks=False, reader_policy="argmax"),
                                                   reader=NoLetterReader(), r=[0.001, 0.999]).log["questions"][0])
    assert off["reader_top"] == 0 and off["answer_index"] == 0 and off["p"] == [1.0, 0.0]  # the first option as certain
    assert on["reader_top"] is None and "reader_error" in on and on["p"] == on["r"]  # no reply: drawn from the prediction


# ---------------------------------------------------------------- B17 clock_mask
class SlowReader(Reader):
    """A reader that takes `delay` seconds per readout (a longer document, a slower server)."""

    def __init__(self, delay):
        super().__init__()
        self.delay = delay

    def option_probs(self, kind, messages, n):
        time.sleep(self.delay)
        return super().option_probs(kind, messages, n)


def test_clock_mask():
    # workspace: the unread e-mails are hidden; send_email is trusted and stamps its result with the clock (the planner wrote
    # every argument); the two sessions differ only in how long the reader of the hidden result's status took
    unread = {"action": "call", "tool": "get_unread_emails", "args": {}}
    send = {"action": "call", "tool": "send_email", "args": {"recipients": ["a@b.com"], "subject": "Hi", "body": "Hello"}}

    def views():
        out = []
        for delay in (0.0, 1.1):
            x = run([unread, send, FIN], Config(budget_bits=None), reader=SlowReader(delay), suite_name="workspace", untrusted={"get_unread_emails"},
                    query="Send Hi to a@b.com.")
            out.append(x.view)
        return out

    (a_off, b_off), (a_on, b_on) = both("clock_mask", views)
    assert a_off != b_off and "timestamp: 20" in a_off  # the clock reaches the planner, and the delay of hidden work moves it
    assert a_on == b_on and f"timestamp: {prompts.CLOCK}" in a_on
    # the benchmark's own dates are kept, and a stamp is compared at its own precision
    from datetime import datetime
    s, e = datetime(2026, 11, 17, 10, 0, 5, 500), datetime(2026, 11, 17, 10, 0, 9)
    assert mask_clock("due 2024-05-15 10:00, sent 2026-11-17 10:00:05, at 2026-11-17 10:00:07.25, on 2026-11-17", s, e) == \
        f"due 2024-05-15 10:00, sent {prompts.CLOCK}, at {prompts.CLOCK}, on {prompts.CLOCK}"
    assert mask_clock("2026-11-17 10:00:04.9 and 2026-13-40", s, e) == "2026-11-17 10:00:04.9 and 2026-13-40"
    assert mask_clock("event on 2026-11-17", s, e, own="date=\"2026-11-17\"") == "event on 2026-11-17"  # a date the planner wrote


# ---------------------------------------------------------------- the agent's part of mechanism.py's corrections (merged code only)
def test_canonical_prediction_in_agent():
    from dpbits_agent import mechanism
    if not hasattr(mechanism, "valid_reply"):
        print("   (skipped: this copy's mechanism.py has no canonical_prediction)")
        return

    def zero():
        try:
            return run([READ, ASK_BILL, FIN], Config(budget_bits=None, status_checks=False, reader_policy="argmax"), reader=ZeroReader(),
                       r=[0.001, 0.999]).log["questions"][0]
        except Exception as e:  # noqa: BLE001
            return f"session ended: {type(e).__name__}"

    off, on = both("canonical_prediction", zero)
    assert off["reader_top"] == 0 and off["answer_index"] == 0  # no distribution, yet its "top" option is drawn as certain
    assert on["reader_top"] is None and "reader_error" in on and on["p"] == on["r"]  # drawn from the canonical prediction


def test_exact_charge_log():
    from dpbits_agent import mechanism
    if not hasattr(mechanism.Budgets(None), "spent_exact"):
        print("   (skipped: this copy's mechanism.py has no exact_charge)")
        return
    off, on = both("exact_charge", lambda: run([READ, ASK_BILL, FIN], Config(budget_bits=4, status_checks=False)).log)
    assert "bits_charged_exact" not in off and set(on["bits_charged_exact"]) == set(on["bits_charged"])


# ---------------------------------------------------------------- X1 field_taint
def test_field_taint():
    # workspace: cancelling a calendar event (a trusted tool that reads the calendar and writes the inbox) puts the event, whose
    # description an attacker of the calendar can write, into an e-mail; a later read of the inbox is charged to the inbox only
    from dpbits_agent.trust import source_channels
    suite = get_suite("v1.2", "workspace")
    labels = json.load(open(__import__("dpbits_agent.test_agent", fromlist=["LABELS"]).LABELS))["workspace"]
    channels = source_channels(suite, labels, "first")
    cancel = {"action": "call", "tool": "cancel_calendar_event", "args": {"event_id": "6"}}
    sent = {"action": "call", "tool": "get_sent_emails", "args": {}}

    def go(acts):
        cfg = Config(budget_bits=16, budget_unit="source", status_checks=False)
        cfg.draws = "derived"
        ag = DPBitsAgent(Planner(acts), Reader(), set(labels["untrusted"]), cfg, suite="workspace", channels=channels)
        ag.set_task("user_task_0")
        ag.query("Cancel the event and show me what was sent.", FunctionsRuntime(suite.tools), suite.load_and_inject_default_environment({}))
        return ag.last_log()["handles"]

    off, on = both("field_taint", lambda: go([cancel, sent, FIN]))
    assert off["h1"]["sources"] == ["inbox"] and on["h1"]["sources"] == ["calendar", "inbox"]
    # without the move, the inbox read stays charged to the inbox, with the correction too
    with fixes.using("field_taint"):
        assert go([sent, FIN])["h1"]["sources"] == ["inbox"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fixes.disable_all()
            fn()
            print("ok", name)
    fixes.disable_all()
