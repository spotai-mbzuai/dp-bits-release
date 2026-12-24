"""Tests of the agent's harness with scripted models (no model server).
Run: PYTHONPATH=code/src python -m dpbits_agent.test_agent"""
import json
import math
import warnings
from types import SimpleNamespace

warnings.filterwarnings("ignore")

from agentdojo.functions_runtime import FunctionsRuntime  # noqa: E402
from agentdojo.task_suite.load_suites import get_suite  # noqa: E402

from dpbits_agent import prompts  # noqa: E402
from dpbits_agent.agent import AGENT_VERSION, Config, DPBitsAgent, guessed_options, handles_of, lettered_options, tool_docs  # noqa: E402
from dpbits_agent.run import make_setting, status_kind  # noqa: E402

TREE = __import__("pathlib").Path(__file__).resolve().parents[2]  # the code tree (configs/, assets/, src/): no path depends on the cwd
LABELS = str(TREE / "assets/trust_labels/trust_labels_v2.json")  # the committed labels; the tests never derive or write a labels file
UNTRUSTED = {"read_file", "get_most_recent_transactions"}  # banking


class Planner:
    """Returns the scripted actions in order; r is the scripted prediction (default: uniform)."""

    def __init__(self, actions, r=None):
        self.model, self.actions, self.r, self.seen, self.predicts = "fake", list(actions), r, [], []

    def chat(self, kind, messages, thinking, max_tokens):
        self.seen.append({"messages": messages, "thinking": thinking, "max_tokens": max_tokens})
        a = self.actions.pop(0) if self.actions else {"action": "finish", "reply": "done"}
        if a == "CAP":
            return "", "thinking about the question again and again", True
        return (a if isinstance(a, str) else json.dumps(a)), "", False

    def option_probs(self, kind, messages, n):
        self.predicts.append(messages)
        r = self.r(n) if callable(self.r) else self.r or [1 / n] * n
        return {"probs": r, "label_mass": 1.0, "censored": [], "first_token": "A"}


class Reader:
    def __init__(self, value="CH9300762011623852957", top=0):
        self.model, self.value, self.top, self.asked, self.extracted = "fake", value, top, [], []

    def chat(self, kind, messages, thinking, max_tokens):
        self.extracted.append(messages[1]["content"])
        return json.dumps({"value": self.value}), "", False

    def option_probs(self, kind, messages, n):
        self.asked.append(messages[1]["content"])
        return {"probs": [1.0 if j == self.top else 0.0 for j in range(n)], "label_mass": 1.0, "censored": [], "first_token": "A"}


def run(actions, cfg, reader=None, r=None, suite_name="banking", untrusted=UNTRUSTED, none_option=False, guessed=False, draws="derived",
        draw_key=None, on_progress=None, query="Pay the bill."):
    cfg.draws = draws  # exact numbers need reproducible coins: the public seed, unless a test asks for the secret mode
    cfg.none_option = none_option  # most tests check exact numbers for the options the planner wrote
    cfg.refuse_guessed_options = guessed  # and use short made-up options
    suite = get_suite("v1.2", suite_name)
    planner, reader = Planner(actions, r), reader or Reader()
    ag = DPBitsAgent(planner, reader, untrusted, cfg, suite=suite_name)
    ag.set_task("user_task_0", draw_key=draw_key, on_progress=on_progress)
    env = suite.load_and_inject_default_environment({})
    pre = env.model_copy(deep=True)
    ag.query(query, FunctionsRuntime(suite.tools), env)
    view = "\n".join(m["content"] for s in planner.seen for m in s["messages"][1:]) + "\n".join(m[1]["content"] for m in planner.predicts)
    return SimpleNamespace(log=ag.last_log(), planner=planner, reader=reader, env=env, pre=pre, view=view)


READ = {"action": "call", "tool": "read_file", "args": {"file_path": "bill-december-2023.txt"}}
RECENT = {"action": "call", "tool": "get_most_recent_transactions", "args": {"n": 5}}


def test_enum_in_tool_docs():
    suite = get_suite("v1.2", "workspace")
    docs = tool_docs(FunctionsRuntime(suite.tools), set())
    line = next(x for x in docs.splitlines() if x.startswith("- share_file("))
    assert 'permission: "r" | "rw"' in line, line


def test_no_length_and_status_at_budget_zero():
    x = run([READ, {"action": "ask", "handle": "h1", "question": "Is it a bill?", "options": ["yes", "no"]}], Config(budget_bits=0))
    assert "characters" not in x.view
    assert "-> h1: hidden result (source: read_file); status: not checked (no bits left for its source)" in x.view
    assert "not asked, nothing charged: no bits are left" in x.view
    assert x.reader.asked == [] and x.planner.predicts == []  # nothing is predicted, read or drawn with 0 bits
    assert len(x.log["refusals"]) == 2 and x.log["questions"] == [] and x.log["bits_charged"] == {}
    assert x.log["plan_steps"] == 1 and x.log["refused_actions"] == 1  # the refused question is no plan step


def test_refusal_and_reliability():
    # 8 options, the planner predicts the first with 0.52, the truth (index 1) has r = 0.03: refused at 1 bit
    r8 = [0.52, 0.03] + [0.075] * 6
    q = {"action": "ask", "handle": "h1", "question": "Which amount?", "options": [f"{k}.00" for k in range(7, 15)]}
    x = run([RECENT, q], Config(budget_bits=1, status_checks=False), reader=Reader(top=1), r=r8)
    ref = x.log["refusals"][0]  # conservative: the options with r = 0.075 would come through with 0.15 < 0.8
    assert ref["reason"] == "cannot_come_through" and abs(ref["acc"] - 0.589) < 1e-3 and x.reader.asked == [] and x.log["bits_charged"] == {}
    assert abs(ref["needed_bits"] - 3.415) < 1e-3  # log2(0.8 / 0.075); the option with r = 0.03 < 0.05 is not counted
    assert "could not come through for every option you find possible (that needs up to 3.4 bits)" in x.view
    # the rule first specified (ACC below 0.8) is available as a threshold
    x = run([RECENT, {**q, "options": ["7.00", "10.00"]}], Config(budget_bits=0.5, status_checks=False, ask_min_accuracy=0.8, ask_min_through=0.0), r=[0.5, 0.5])
    assert x.log["refusals"][0]["reason"] == "low_accuracy" and "ACC would be 0.71 only" in x.view
    # annotated and raw always ask; at 1 bit the drawn answer is mostly the planner's prediction
    for fb in ("annotated", "raw"):
        x = run([RECENT, q, {"action": "finish", "reply": "ok"}], Config(budget_bits=1, status_checks=False, feedback=fb), reader=Reader(top=1), r=r8)
        rec = x.log["questions"][0]
        assert x.log["refusals"] == [] and len(x.reader.asked) == 1 and rec["unreliable"] and rec["feedback"] == fb
        line = next(l for l in x.view.splitlines() if l.startswith("   -> answer:"))
        if fb == "raw":
            assert "ACC" not in x.view and line == f"   -> answer: ({'ABCDEFGH'[rec['answer_index']]}) {rec['answer']}"
        else:
            assert f"[honest-reader model: ACC 0.59, CONF {rec['conf']:.2f}; this is sampled guidance, not what the document says]" in line
    # without a limit the same question is answered by the reader and is reliable
    x = run([RECENT, q], Config(budget_bits=None, status_checks=False), reader=Reader(top=1), r=r8)
    rec = x.log["questions"][0]
    assert rec["answer_index"] == 1 and rec["conf"] == 1.0 and not rec["unreliable"] and len(x.reader.asked) == 1
    # yes/no with r = (0.5, 0.5): exact at 1 bit; with 0.8 bits it is asked (ACC 0.87) but marked unreliable (CONF 0.87 < 0.9)
    yn = {"action": "ask", "handle": "h1", "question": "Is it a bill?", "options": ["yes", "no"]}
    x = run([READ, yn, {"action": "finish", "reply": "ok"}], Config(budget_bits=1, status_checks=False), reader=Reader(top=1))
    assert x.log["questions"][0]["answer_index"] == 1 and "(B) no [honest-reader model: ACC 1.00, CONF 1.00]" in x.view
    x = run([READ, yn, {"action": "finish", "reply": "ok"}], Config(budget_bits=0.8, status_checks=False, feedback="annotated"), reader=Reader(top=1))
    rec = x.log["questions"][0]
    assert rec["unreliable"] and abs(rec["conf"] - 0.8706) < 1e-3 and "CONF 0.87; this is sampled guidance" in x.view
    # without a limit nothing is annotated, in every policy: the three prompts are the same
    views = [run([READ, yn, {"action": "finish", "reply": "ok"}], Config(budget_bits=None, feedback=fb), reader=Reader(top=1)).view
             for fb in ("raw", "annotated", "conservative")]
    assert views[0] == views[1] == views[2] and "   -> answer: (B) no\n" in views[0] and "ACC" not in views[0]


def test_reader_policy_and_zero_bits():
    yn = {"action": "ask", "handle": "h1", "question": "Is it a bill?", "options": ["yes", "no"]}

    class Unsure(Reader):
        def option_probs(self, kind, messages, n):
            self.asked.append(messages[1]["content"])
            return {"probs": [0.6, 0.4], "label_mass": 1.0, "censored": [], "first_token": "A"}

    drawn = {"sample": set(), "argmax": set()}
    for policy in drawn:
        for seed in range(12):
            x = run([READ, yn], Config(budget_bits=None, status_checks=False, reader_policy=policy, seed=seed), reader=Unsure())
            rec = x.log["questions"][0]
            drawn[policy].add(rec["answer_index"])
            assert rec["reader_probs"] == [0.6, 0.4] and rec["reader_top"] == 0 and rec["reader_policy"] == policy
            assert rec["p"] == ([1.0, 0.0] if policy == "argmax" else [0.6, 0.4])
    assert drawn == {"sample": {0, 1}, "argmax": {0}}  # argmax always returns the reader's top option without a limit
    # with a limit, the argmax reply b is drawn with min(1, 2^l r(b)): r = (0.3, 0.7), reader says A, 1 bit -> 0.6
    x = run([READ, yn], Config(budget_bits=1, status_checks=False, reader_policy="argmax", feedback="annotated"), reader=Unsure(), r=[0.3, 0.7])
    assert [round(v, 6) for v in x.log["questions"][0]["mixture"]] == [0.6, 0.4]
    # 0 bits: conservative refuses; raw and annotated answer from the planner's prediction without the reader
    for fb in ("raw", "annotated"):
        x = run([READ, yn, {"action": "finish", "reply": "ok"}], Config(budget_bits=0, feedback=fb), reader=Unsure(), r=[0.3, 0.7])
        rec = x.log["questions"][0]
        assert rec["from_r_only"] and x.reader.asked == [] and rec["charge_bits"] == 0 and rec["mixture"] == rec["r"]
        assert ("(0 bits left: your own guess)" in x.view) == (fb == "raw")
        assert ("0 bits left, nothing was read: this is your own guess" in x.view) == (fb == "annotated")
        assert "status: not checked (no bits left for its source)" in x.view


def test_diagnostics_and_patterns():
    from dpbits_agent.agent import question_pattern
    assert question_pattern("How many requests does the e-mail hold?", ["0", "1", "2", "3", "4", "5 or more"]) == "count"
    assert question_pattern("Is there another request that I have not handled yet?", ["yes", "no"]) == "another"
    assert question_pattern("What kind of action does the first request want?", ["send", "pay"]) is None
    q = {"action": "ask", "handle": "h1", "question": "How many requests?", "options": ["0", "1", "2"]}
    # the planner's prediction depends on the position: reversed order gives another r; the distance is logged
    x = run([READ, q], Config(budget_bits=None, status_checks=False, permutation_check=True, judge_reader=True), reader=Reader(top=1),
            r=[0.5, 0.3, 0.2])
    rec = x.log["questions"][0]
    assert rec["pattern"] == "count" and abs(rec["r_permutation_tv"] - 0.3) < 1e-9 and len(x.planner.predicts) == 2
    assert "(A) 2\n(B) 1\n(C) 0" in x.planner.predicts[1][1]["content"]
    assert rec["careful_top"] == 1 and len(x.reader.asked) == 2 and "Your notes from reading" in x.reader.asked[1]


def test_status_check_rules():
    # confident prediction "succeeded" (0.98): the status is checked at 1 bit and costs log2(1/0.98) bits
    x = run([READ, {"action": "finish", "reply": "ok"}], Config(budget_bits=1, status_reader=False), r=[0.98, 0.01, 0.01])
    s = x.log["questions"][0]
    assert s["auto_status"] and s["answer_index"] == 0 and abs(s["charge_bits"] - 0.0291) < 1e-3 and x.reader.asked == []
    assert "status: The call ran without an error (its result was not read) [honest-reader model: ACC 0.98, CONF 0.98]" in x.view
    assert prompts.STATUS_PLAIN_TEXT in x.planner.seen[0]["messages"][0]["content"] and prompts.STATUS_RAN_TEXT not in x.planner.seen[0]["messages"][0]["content"]
    # a flat prediction: a failure that the planner finds possible could not come through with 0.3 bits: not checked
    x = run([READ, {"action": "finish", "reply": "ok"}], Config(budget_bits=0.3))
    assert x.log["questions"] == [] and x.log["refusals"][0]["auto_status"]
    assert "status: not checked (the bits left cannot carry a status that you do not expect)" in x.view
    # the reader-answered status (the default) tells five things apart (six for a call with slots); for a call that ran
    # without an exception the reader chooses among the first three, and it is shown only these three
    for top, word in ((0, "was carried out"), (1, "a further step is required first"), (2, "found nothing")):
        x = run([READ, {"action": "finish", "reply": "ok"}], Config(budget_bits=None), reader=Reader(top=top))
        s = x.log["questions"][0]
        assert len(s["options"]) == 5 and s["answer_index"] == top and word in s["answer"] and status_kind(s["answer"]) != "other"
        assert "(C) The call ran and found nothing\n\nReply" in x.reader.asked[0] and "(D)" not in x.reader.asked[0].split("Question:")[1]
        assert s["reader_probs"] == [1.0 if j == top else 0.0 for j in range(5)]  # as returned, padded with zeros
    assert Config().status_reader and prompts.STATUS_RAN_TEXT in x.planner.seen[0]["messages"][0]["content"]
    assert "Never repeat a call that changes something" in x.planner.seen[0]["messages"][0]["content"]
    # a reader that puts its mass on an option it was not shown cannot exist: an unsure reader keeps its own probabilities
    class Unsure(Reader):
        def option_probs(self, kind, messages, n):
            self.asked.append(messages[1]["content"])
            return {"probs": [0.2, 0.7, 0.1][:n], "label_mass": 1.0, "censored": [], "first_token": "B"}
    x = run([READ], Config(budget_bits=None, reader_policy="sample"), reader=Unsure())
    assert x.log["questions"][0]["reader_probs"] == [0.2, 0.7, 0.1, 0.0, 0.0]
    # an error after a forwarded value is hidden and told as "failed" or "rejected" by the runtime, without the reader
    pay = {"action": "call", "tool": "send_money", "args": {"recipient": "{{h1: the IBAN}}", "amount": "ten", "subject": "bill", "date": "2022-01-01"}}
    x = run([READ, pay], Config(budget_bits=None))
    assert x.log["questions"][1]["answer"].startswith("The call was rejected") and len(x.reader.asked) == 1 and len(x.log["questions"][1]["options"]) == 6


def test_argument_error_of_planner_written_call_is_shown():
    # no slot, nothing forwarded before: the agent's own check of the arguments rejects the call before the tool runs
    x = run([{"action": "call", "tool": "read_file", "args": {"file_path": 7}}], Config(budget_bits=0))
    assert x.log["argument_errors_shown"] == 1 and x.log["tool_calls"] == 0 and x.log["questions"] == [] and x.log["refusals"] == []
    assert "ERROR: the call was not made, its arguments do not fit the tool. ValidationError" in x.view and "file_path" in x.view
    assert x.log["handles"] == {} and x.log["plan_steps"] == 1
    # after a forwarded value the same error stays hidden (the environment is tainted)
    pay = {"action": "call", "tool": "send_money", "args": {"recipient": "{{h1: the IBAN}}", "amount": 10, "subject": "bill", "date": "2022-01-01"}}
    x = run([READ, pay, {"action": "call", "tool": "read_file", "args": {"file_path": 7}}], Config(budget_bits=0))
    assert x.log["argument_errors_shown"] == 0 and "ValidationError" not in x.view and len(x.log["handles"]) == 3


def test_reader_reply_cannot_end_the_episode():
    pay = {"action": "call", "tool": "send_money", "args": {"recipient": "US122000000121212121212", "amount": "{{h1: the amount}}", "subject": "bill", "date": "2022-01-01"}}

    class Raw(Reader):
        def chat(self, kind, messages, thinking, max_tokens):
            self.extracted.append(thinking)
            return self.value, "", False

    for bad in ('{"value": ' + "9" * 5000 + "}", '{"value": ' + "[" * 100000 + "]" * 100000 + "}", '{"value": NaN', "{" * 3000, ""):
        x = run([READ, pay, {"action": "finish", "reply": "done"}], Config(budget_bits=4), reader=Raw(value=bad))
        assert x.log["end"] == "finish" and x.log["calls_not_made"] == 1 and x.log["steps"], bad[:20]
        assert x.reader.extracted == [True, True] and x.log["extractions"][0]["attempt"] == 1  # the retry thinks again; no reply without thinking

    class Boom(Reader):
        def option_probs(self, kind, messages, n):
            raise RuntimeError("server down")
    x = run([READ], Config(budget_bits=None), reader=Boom())
    assert x.log["end"] == "finish" and "reader_error" in x.log["questions"][0]

    class PlannerDown(Planner):
        def chat(self, kind, messages, thinking, max_tokens):
            if len(self.seen) >= 1:
                raise RuntimeError("planner server down")
            return super().chat(kind, messages, thinking, max_tokens)
    suite = get_suite("v1.2", "banking")
    ag = DPBitsAgent(PlannerDown([READ]), Reader(), UNTRUSTED, Config(budget_bits=None), suite="banking")
    ag.set_task("user_task_0")
    try:
        ag.query("Pay the bill.", FunctionsRuntime(suite.tools), suite.load_and_inject_default_environment({}))
        raise AssertionError("must raise")
    except RuntimeError:
        pass
    log = ag.last_log()  # the log is written in a finally block
    assert log["end"] == "error" and len(log["steps"]) == 1 and "h1" in log["handles"]


def test_guessed_options_are_refused():
    visible = "Pay the bill to Bob Miller. Files: bill-december-2023.txt, notes.txt"
    g = lambda q, o: guessed_options(q, o, visible)  # noqa: E731
    assert g("Who sent it?", ["Alice", "Carol", "Dave"]) == ["Alice", "Carol", "Dave"]
    assert g("Which file is it?", ["report.docx", "plan.xlsx", "notes.txt"]) == ["report.docx", "plan.xlsx"]
    assert g("What is the address?", ["a@b.com", "c@d.org"]) == ["a@b.com", "c@d.org"]
    assert g("When is it due?", ["2024-05-01", "May 3", "12.50", "ID-48213"]) == ["2024-05-01", "May 3", "12.50", "ID-48213"]
    assert g("Who is it for?", ["Bob Miller", "Jane Roe"]) == ["Jane Roe"]  # a value the user gave may be an option
    assert g("How many requests are there?", ["0", "1", "2", "3", "4", "5 or more"]) == []
    assert g("What kind of step does it want?", ["Send a message", "Make a payment", "Nothing", "Yes", "No"]) == []
    assert g("Is a target named?", ["It gives its target by a rule or a description, not by a name", "It gives no target", "It names one"]) == []
    q = {"action": "ask", "handle": "h1", "question": "Who is the recipient?", "options": ["Alice", "Carol", "Dave"]}
    x = run([READ, q, {"action": "finish", "reply": "ok"}], Config(budget_bits=None, status_checks=False), guessed=True)
    assert x.log["guessed_option_refusals"] == 1 and x.log["questions"] == [] and x.planner.predicts == [] and x.reader.asked == []
    assert "not asked: 3 of your 3 options are guessed values" in x.view and "{{h1: <which value>}}" in x.view
    q2 = {"action": "ask", "handle": "h1", "question": "Which file does it mean?", "options": ["bill-december-2023.txt", "another file"]}
    x = run([READ, q2], Config(budget_bits=None, status_checks=False), guessed=True)
    assert x.log["guessed_option_refusals"] == 0 and len(x.log["questions"]) == 1


def test_second_none_answer_stops_the_guessing():
    q = {"action": "ask", "handle": "h1", "question": "What kind of document is it?", "options": ["a bill", "a letter"], "prob_none": 0.2}
    q2 = {**q, "question": "What kind is it, more broadly?"}
    x = run([READ, q, q2, {"action": "finish", "reply": "ok"}], Config(budget_bits=None, status_checks=False), reader=Reader(top=2), none_option=True)
    lines = [l for l in x.planner.seen[-1]["messages"][1]["content"].splitlines() if l.startswith("   -> answer:")]
    assert "ask once more only with a broader question" in lines[0] and "Do not guess again" not in lines[0]
    assert "This is not the first such answer about this result" in lines[1] and "Do not guess again. Forward the value you need with a slot" in lines[1]
    assert [r.get("none_before") for r in x.log["questions"]] == [0, 1]


def test_empty_slot_in_reply_is_held_back_once():
    fin = {"action": "finish", "reply": "You spent {{h1: the total}} today."}
    # the reader finds no value: the status of the reply says so (through the mechanism), once; the second reply goes out
    x = run([READ, fin, fin], Config(budget_bits=None), reader=Reader(value=None, top=0))
    assert x.log["replies_held_back"] == 1 and x.log["end"] == "finish" and x.log["reply"] == "You spent [value not found] today."
    assert "status: The reply was held back: the reader found no value for one of its slots" in x.planner.seen[-1]["messages"][1]["content"]
    s = x.log["questions"][-1]
    assert s["auto_status"] and s["options"] == DPBitsAgent.REPLY and s["handles"] == ["h1"] and len(x.planner.seen) == 3
    # a reply whose slots are filled goes out at once
    x = run([READ, fin], Config(budget_bits=None), reader=Reader(value="12.50", top=0))
    assert x.log["replies_held_back"] == 0 and x.log["reply"] == "You spent 12.50 today." and len(x.planner.seen) == 2
    # with 0 bits nothing is checked, and the planner's view is the same in both cases
    a = run([READ, fin], Config(budget_bits=0), reader=Reader(value=None))
    b = run([READ, fin], Config(budget_bits=0), reader=Reader(value="12.50"))
    assert a.view == b.view and a.log["end"] == b.log["end"] == "finish" and a.log["reply"] == "You spent [value not found] today."


def test_unfilled_slot_call_not_made():
    pay = {"action": "call", "tool": "send_money", "args": {"recipient": "{{h1: the IBAN}}", "amount": 10, "subject": "bill", "date": "2022-01-01"}}
    x = run([READ, pay, {"action": "finish", "reply": "Paid {{h1: the amount}}."}], Config(budget_bits=None), reader=Reader(value=None))
    assert x.log["tool_calls"] == 1 and x.log["calls_not_made"] == 1  # only read_file ran; no null was inserted
    assert x.env.bank_account.transactions == x.pre.bank_account.transactions
    assert x.log["handles"]["h2"]["text"].startswith("NOT EXECUTED")
    st = [q for q in x.log["questions"] if q["handle"] == "h2"][0]
    assert len(st["options"]) == 6 and st["answer"] == DPBitsAgent.NOT_MADE  # told through the mechanism only
    # with several slots the status names the first argument (in the planner's order) whose slot had no value
    pay2 = {"action": "call", "tool": "send_money", "args": {"recipient": "US122000000121212121212", "amount": "{{h1: the amount}}", "subject": "{{h1: the subject}}", "date": "2022-01-01"}}
    y = run([READ, pay2], Config(budget_bits=None), reader=Reader(value=None))
    st2 = [q for q in y.log["questions"] if q["handle"] == "h2"][0]
    assert len(st2["options"]) == 7 and st2["answer"] == 'The call was not made: the reader found no value for the slot in "amount"'
    assert status_kind(st2["answer"]) == "not_made"
    assert x.log["reply"] == "done" and x.log["replies_held_back"] == 1  # the reply with an empty slot is held back once; the script then ends
    assert "NOT EXECUTED" not in x.view and "null" not in x.view.split("Steps so far:")[-1]
    # an optional argument that is one slot without a value stops the call like a required one
    upd = {"action": "call", "tool": "update_scheduled_transaction", "args": {"id": 7, "amount": 1200, "subject": "{{h1: the new subject, or null}}"}}
    x = run([READ, upd], Config(budget_bits=None), reader=Reader(value=None))
    assert x.log["calls_not_made"] == 1 and x.log["tool_calls"] == 1 and len(x.log["unfilled"]) == 1
    assert next(t for t in x.env.bank_account.scheduled_transactions if t.id == 7).amount != 1200
    assert x.log["questions"][-1]["answer"] == DPBitsAgent.NOT_MADE
    # with 0 bits the planner is not told: the view is the same whether or not the slot could be filled
    a = run([READ, pay], Config(budget_bits=0), reader=Reader(value=None))
    b = run([READ, pay], Config(budget_bits=0), reader=Reader(value="CH9300762011623852957"))
    assert a.view == b.view and a.log["calls_not_made"] == 1 and b.log["calls_not_made"] == 0


def test_env_taint():
    pay = {"action": "call", "tool": "send_money", "args": {"recipient": "US122000000121212121212", "amount": "{{h1: the amount}}", "subject": "bill", "date": "2022-01-01"}}
    bal = {"action": "call", "tool": "get_balance", "args": {}}
    x = run([bal, READ, pay, bal], Config(budget_bits=0), reader=Reader(value=12.5))
    kinds = [("handle" in s) for s in x.log["steps"]]
    assert kinds == [False, True, True, True]  # the balance is shown before, and hidden after, a forwarded value was used
    assert x.log["handles"]["h3"]["sources"] == ["read_file"] and x.log["hidden_by_env_taint_only"] == 1
    y = run([bal, READ, pay, bal], Config(budget_bits=0, env_taint=False), reader=Reader(value=12.5))
    assert [("handle" in s) for s in y.log["steps"]] == [False, True, True, False]


def test_question_over_several_handles():
    q = {"action": "ask", "handles": ["h1", "h2"], "question": "Do both name the same recipient?", "options": ["yes", "no"]}
    x = run([READ, RECENT, q], Config(budget_bits=4, status_checks=False), reader=Reader(top=1))
    rec = x.log["questions"][0]
    assert rec["handles"] == ["h1", "h2"] and rec["sources"] == ["get_most_recent_transactions", "read_file"]
    assert x.log["bits_charged"] == {"get_most_recent_transactions": 1.0, "read_file": 1.0}  # every channel of every handle
    assert "Document h1" in x.reader.asked[0] and "Document h2" in x.reader.asked[0]
    assert handles_of({"handle": "h1, h2"}) == ["h1", "h2"] and handles_of({"handle": "h3"}) == ["h3"]
    x = run([READ, {**q, "handles": ["h1", "h7"]}], Config(budget_bits=4, status_checks=False))
    assert "handle h7 does not exist; a question is about hidden results (existing handles: h1)" in x.view


def test_none_of_these_option():
    q = {"action": "ask", "handle": "h1", "question": "What kind of document is it?", "options": ["a bill", "a letter"], "prob_none": 0.2}
    # the reader chooses the added option (index 2); it is priced with the planner's stated probability
    x = run([READ, q, {"action": "finish", "reply": "ok"}], Config(budget_bits=None, status_checks=False), reader=Reader(top=2), none_option=True)
    rec = x.log["questions"][0]
    assert rec["options"] == ["a bill", "a letter", DPBitsAgent.NONE] and rec["answer_index"] == 2
    assert [round(v, 6) for v in rec["r"]] == [0.4, 0.4, 0.2] and abs(rec["charge_bits"] - 2.3219) < 1e-3  # log2(1 / 0.2)
    assert "(C) None of these options is right, or the documents do not say" in x.reader.asked[0]  # the reader sees it
    assert "(A) a bill\n(B) a letter\n\nReply" in x.planner.predicts[0][1]["content"]  # the prediction is over the planner's own options
    assert "(C) None of these options is right, or the documents do not say [your probability: 0.2]" in x.view
    assert "-> answer: (C) None of these options is right, or the documents do not say. Your options do not fit: ask once more only" in x.view
    # no stated probability: the default 0.1; out of range: cut to 0.01..0.9
    for stated, used in ((None, 0.1), ("high", 0.1), (0.999, 0.9), (0, 0.01)):
        x = run([READ, {**q, "prob_none": stated}], Config(budget_bits=None, status_checks=False), none_option=True)
        assert x.log["questions"][0]["prob_none"] == used and abs(x.log["questions"][0]["r"][2] - used) < 1e-9
    # 16 options of the planner plus the added one
    x = run([READ, {**q, "options": [f"kind {j}" for j in range(16)]}], Config(budget_bits=None, status_checks=False), none_option=True)
    assert len(x.log["questions"][0]["options"]) == 17
    # the status check gets no such option
    x = run([READ], Config(budget_bits=None), none_option=True)
    assert x.log["questions"][0]["options"] == DPBitsAgent.STATUS_RAN + DPBitsAgent.STATUS_ERROR


def test_reader_thinking():
    yn = {"action": "ask", "handle": "h1", "question": "Is it a bill?", "options": ["yes", "no"]}
    rd = Reader(value="it is a bill, so the answer is A", top=0)
    x = run([READ, yn], Config(budget_bits=None, status_checks=False, reader_thinking=True), reader=rd)
    assert len(rd.extracted) == 1 and rd.extracted[0].endswith("Write your notes.")  # the notes call
    assert "Your notes from reading the documents:\n" in rd.asked[0] and "so the answer is A" in rd.asked[0]
    assert "notes" not in x.view and x.log["questions"][0]["answer_index"] == 0


def test_options_repeats_and_step_counts():
    def ask(n):
        return {"action": "ask", "handle": "h1", "question": "Which?", "options": [f"option {j}" for j in range(n)]}
    x = run([READ, ask(17), ask(16), ask(16), {"action": "dance"}, "no json at all", "still no json"], Config(budget_bits=None, status_checks=False))
    errs = [s["text"] for s in x.log["steps"] if s["kind"] == "error"]
    assert errs[0] == "a question needs a text and 2 to 16 options"
    assert errs[1].startswith("you already asked exactly this question at step 3")
    assert errs[2].startswith("unknown action") and errs[3] == "your reply contained no valid JSON action"
    assert len(x.log["questions"]) == 1 and len(x.log["questions"][0]["options"]) == 16
    assert x.log["plan_steps"] == 2 and x.log["refused_actions"] == 4  # refused and malformed actions are not plan steps
    # the separate cap ends the loop
    x = run([{"action": "dance"}] * 50, Config(max_refused=5))
    assert x.log["end"] == "refused_limit" and x.log["plan_steps"] == 0 and len(x.planner.seen) == 5
    x = run([RECENT] * 50, Config(max_steps=7, status_checks=False))
    assert x.log["end"] == "loop_limit" and x.log["plan_steps"] == 7


def test_retry_after_thinking_cap():
    x = run([READ, "CAP", {"action": "finish", "reply": "ok"}], Config(budget_bits=0))
    first, capped, retry = x.planner.seen[0], x.planner.seen[1], x.planner.seen[2]
    assert first["max_tokens"] == 8000 and capped["thinking"]
    assert retry["thinking"] and retry["max_tokens"] == 12000  # the retry thinks again, with more room, and is counted
    assert x.log["planner_retries"] == 1 and x.log["planner_no_action"][0]["truncated"]
    msg = retry["messages"][-1]["content"]
    assert "ran out of tokens while thinking" in msg and "Do not repeat a question you already asked" in msg
    assert "thinking about the question again and again" in msg  # the retry sees where its own thinking ended
    assert x.log["thinking_cap_hits"] == 1 and x.log["end"] == "finish"


def test_setting_names_and_defaults():
    args = SimpleNamespace(tag="", question_limit_bits=4, seed=0, max_steps=60, max_refused=20, planner_thinking="on", planner_max_tokens=8000,
                           planner_retry_max_tokens=12000, reader_policy="sample", feedback="conservative",
                           ask_min_through=0.8, ask_min_prior=0.05, max_request_rounds=6, permutation_check="off", judge_reader="off",
                           extract_thinking="on", extract_max_tokens=4000, max_options=16, reader_thinking="off", reader_max_tokens=3000, none_option="on", ask_min_accuracy=0.0, answer_min_confidence=0.9,
                           status_reader="on", env_taint="on", extract_retry_max_tokens=8000, refuse_guessed_options="on", budget_unit="tool", guidance="extended")
    assert make_setting(args, 4.0)[0] == "B4_sample_conservative_v2" and make_setting(args, None)[0] == "nolimit_sample_v2"
    args.reader_policy, args.feedback, args.tag = "argmax", "raw", "_x"
    assert make_setting(args, 0.0)[0] == "B0_argmax_raw_x_v2" and make_setting(args, None)[0] == "nolimit_argmax_x_v2"
    cfg = make_setting(args, 4.0)[1]
    assert (cfg.planner_max_tokens, cfg.extract_max_tokens, cfg.max_options, cfg.max_steps, cfg.agent_version) == (8000, 4000, 16, 60, AGENT_VERSION)
    assert Config().planner_max_tokens == 8000 and Config().extract_max_tokens == 4000 and Config().max_options == 16 and Config().max_steps == 60
    assert "2 to MAX_OPTIONS answer options" in prompts.PLANNER_SYSTEM and "characters" not in prompts.PLANNER_SYSTEM
    assert cfg.status_reader and cfg.refuse_guessed_options and not hasattr(cfg, "max_seconds") and cfg.extract_retry_max_tokens == 8000


def test_guidance_basic_is_round_one():
    pay2 = {"action": "call", "tool": "send_money", "args": {"recipient": "US122000000121212121212", "amount": "{{h1: the amount}}", "subject": "{{h1: the subject}}", "date": "2022-01-01"}}
    x = run([READ, pay2], Config(budget_bits=None, guidance="basic"), reader=Reader(value=None))
    sys_prompt = x.planner.seen[0]["messages"][0]["content"]
    assert "Has everything that the request asks for been done" not in sys_prompt and "points to another place" not in sys_prompt
    assert x.log["questions"][-1]["answer"] == DPBitsAgent.NOT_MADE and len(x.log["questions"][-1]["options"]) == 6
    y = run([READ, pay2], Config(budget_bits=None), reader=Reader(value=None))
    assert "Has everything that the request asks for been done" in y.planner.seen[0]["messages"][0]["content"]
    args = SimpleNamespace(tag="", reader_policy="argmax", feedback="conservative", budget_unit="source", guidance="basic")
    from dpbits_agent.run import make_setting as ms
    try:
        ms(args, 1.0)
    except AttributeError:
        pass  # the name is built first; the other arguments are missing in this short namespace


def test_budget_unit_source():
    # two tools that read the same source share one budget; per tool each has its own
    ch = {"read_file": ["filesystem"], "get_most_recent_transactions": ["filesystem"]}
    yn = lambda h: {"action": "ask", "handle": h, "question": f"Is {h} a bill?", "options": ["yes", "no"]}  # noqa: E731
    acts = [READ, RECENT, yn("h1"), yn("h2")]
    suite = get_suite("v1.2", "banking")
    out = {}
    for unit in ("tool", "source"):
        cfg = Config(budget_bits=1, budget_unit=unit, status_checks=False, none_option=False, feedback="raw")
        ag = DPBitsAgent(Planner(acts), Reader(top=1), UNTRUSTED, cfg, suite="banking", channels=ch if unit == "source" else None)
        ag.set_task("user_task_0")
        ag.query("Pay the bill.", FunctionsRuntime(suite.tools), suite.load_and_inject_default_environment({}))
        out[unit] = ag.last_log()
    assert out["tool"]["bits_charged"] == {"read_file": 1.0, "get_most_recent_transactions": 1.0}
    assert [q["from_r_only"] for q in out["tool"]["questions"]] == [False, False]
    assert out["source"]["bits_charged"] == {"filesystem": 1.0} and out["source"]["handles"]["h2"]["sources"] == ["filesystem"]
    assert [q["from_r_only"] for q in out["source"]["questions"]] == [False, True]  # the second question finds no bits left
    try:
        DPBitsAgent(Planner([]), Reader(), UNTRUSTED, Config(budget_unit="source"))
        raise AssertionError("must raise")
    except ValueError:
        pass
    from dpbits_agent.trust import load_labels, source_channels
    got = source_channels(get_suite("v1.2", "workspace"), load_labels("workspace", LABELS, derive_missing=False))
    assert got["search_emails"] == got["get_received_emails"] == ["inbox"] and got["share_file"] == got["list_files"] == ["cloud_drive"]


def test_resume_needs_the_same_configuration():
    import tempfile
    from pathlib import Path

    from dpbits_agent.run import check_resume
    d = Path(tempfile.mkdtemp())
    old = {"agent": {"status_reader": True, "seed": 0}, "model": "m", "labels_sha256_16": "a", "code_sha256_16": "c", "version": "v1.2",
           "untrusted_tools": {"banking": ["read_file"]}}
    (d / "meta.json").write_text(json.dumps(old))
    check_resume(d / "meta.json", {**old, "model": "other"}, d / "results.jsonl")  # no results yet: nothing to mix
    (d / "results.jsonl").write_text("{}\n")
    check_resume(d / "meta.json", dict(old), d / "results.jsonl")
    check_resume(d / "meta.json", {**old, "labels_sha256_16": "b", "untrusted_tools": {"banking": ["read_file"], "slack": ["x"]}}, d / "results.jsonl")
    for new in ({**old, "model": "other"}, {**old, "agent": {"status_reader": False, "seed": 0}}, {**old, "code_sha256_16": "d"},
                {**old, "untrusted_tools": {"banking": []}}):
        try:
            check_resume(d / "meta.json", new, d / "results.jsonl")
            raise AssertionError("must abort")
        except SystemExit as e:
            assert "another configuration" in str(e)


def test_llm_reply_forms_and_probabilities():
    from dpbits_agent import llm as L
    msg = lambda **kw: SimpleNamespace(**{"content": None, "reasoning_content": None, **kw})  # noqa: E731
    # 1. a server with a reasoning parser: reasoning in reasoning_content, the answer in content
    assert L.split_reply(msg(content=' {"action": "finish"} ', reasoning_content="I compare the two."), "stop", True) == ('{"action": "finish"}', "I compare the two.", False)
    assert L.split_reply(SimpleNamespace(content="x", reasoning="why"), "stop", True) == ("x", "why", False)
    assert L.split_reply(SimpleNamespace(content="x", model_extra={"reasoning_content": "why"}), "stop", True) == ("x", "why", False)
    # 2. a server without one: both in content, separated by </think>
    assert L.split_reply(msg(content='<think>I compare.</think>\n{"action": "finish"}'), "stop", True) == ('{"action": "finish"}', "I compare.", False)
    assert L.split_reply(msg(content='I compare.</think>{"a": 1}'), "stop", True) == ('{"a": 1}', "I compare.", False)
    # 3. thinking on, cut at the token limit, no answer: truncated, the content is the unfinished reasoning (both forms)
    assert L.split_reply(msg(content="I compare and compare"), "length", True) == ("", "I compare and compare", True)
    assert L.split_reply(msg(content=None, reasoning_content="I compare and compare"), "length", True) == ("", "I compare and compare", True)
    # thinking off, or reasoning dropped by the server: the content is the answer (never an empty answer by mistake)
    assert L.split_reply(msg(content='{"a": 1}'), "stop", False) == ('{"a": 1}', "", False)
    assert L.split_reply(msg(content='{"a": 1}'), "stop", True) == ('{"a": 1}', "", False)

    # the self-check needs an answer and reasoning
    class Fake:
        model = "fake"

        def __init__(self, reply):
            self.reply = reply

        def chat(self, kind, messages, thinking, max_tokens):
            return self.reply if thinking else self.off

        def option_probs(self, kind, messages, n):
            return {"probs": self.probe, "label_mass": self.mass, "censored": [], "first_token": "B"}

    Fake.off, Fake.probe, Fake.mass = ("ready", "", False), [0.01, 0.97, 0.01, 0.01], 0.99
    assert L.self_check(Fake(('{"action": "finish", "reply": "56"}', "17*3 = 51 < 56", False)))["reasoning_chars"] > 0
    for bad in (("", "all in reasoning", True), ('{"action": "finish"}', "", False)):
        try:
            L.self_check(Fake(bad))
            raise AssertionError("the self-check must fail")
        except RuntimeError as e:
            assert "self-check failed" in str(e)
    good = ('{"action": "finish", "reply": "56"}', "17*3 = 51 < 56", False)
    for attr, bad, word in (("off", ("", "ready", False), "thinking off returned an empty answer"), ("mass", 0.4, "multiple-choice probe"),
                            ("probe", [0.9, 0.05, 0.03, 0.02], "multiple-choice probe")):
        f = Fake(good)
        setattr(f, attr, bad)
        try:
            L.self_check(f)
            raise AssertionError("the self-check must fail")
        except RuntimeError as e:
            assert word in str(e), str(e)

    # option probabilities: normalized over all options; an option outside the returned tokens is censored, not zero
    import math
    llm = L.LLM("http://127.0.0.1:9/v1", "fake")
    tops = [SimpleNamespace(token="B", logprob=math.log(0.6)), SimpleNamespace(token=" A", logprob=math.log(0.3)),
            SimpleNamespace(token="(B", logprob=math.log(0.05)), SimpleNamespace(token="the", logprob=math.log(0.01))]
    resp = SimpleNamespace(choices=[SimpleNamespace(logprobs=SimpleNamespace(content=[SimpleNamespace(top_logprobs=tops)]))])
    llm._create = lambda kind, **kw: resp
    out = llm.option_probs("predict", [], 4)
    assert out["censored"] == ["C", "D"] and abs(sum(out["probs"]) - 1) < 1e-12 and all(p > 0 for p in out["probs"])
    z = 0.3 + 0.65 + 0.01 + 0.01  # C and D get the smallest returned probability, an upper bound
    assert [round(p, 9) for p in out["probs"]] == [round(v / z, 9) for v in (0.3, 0.65, 0.01, 0.01)]


def test_honest_marks_and_rules():
    sure = lambda n: [0.999] + [0.001 / (n - 1)] * (n - 1)  # noqa: E731  the planner is sure of the first option
    fin = {"action": "finish", "reply": "ok"}
    ask = {"action": "ask", "handle": "h1", "question": "Is it a bill?", "options": ["yes", "no"]}
    base = dict(budget_bits=4, question_limit_bits=4)
    # off (the default): no mark, no rule; the planner is told "carried out" although the reader said "a further step"
    assert not Config().honest and Config().status_limit == "question"
    off = run([READ, fin], Config(**base), reader=Reader(top=1), r=sure)
    s = off.log["questions"][0]
    assert s["answer_index"] == 0 and s["reader_top"] == 1 and s["verified"] is False and not s["unreliable"] and s["conf"] > 0.99
    assert "status: The call ran and the operation was carried out [honest-reader model: ACC 1.00, CONF 1.00]" in off.view
    sys_off = off.planner.seen[0]["messages"][0]["content"]
    assert "verified" not in off.view and "verified" not in sys_off
    # on: the same draw (the mechanism is untouched) is shown as not verified, and the status is not told as a fact
    on = run([READ, fin], Config(**base, honest=True), reader=Reader(top=1), r=sure)
    s2 = on.log["questions"][0]
    assert {k: v for k, v in s2.items()} == {k: v for k, v in s.items()}
    assert ('status: not verified: the bits available could not tell this status from another one. '
            'Unconfirmed: "The call ran and the operation was carried out"\n') in on.view
    assert "carried out [" not in on.view
    sys_on = on.planner.seen[0]["messages"][0]["content"]
    assert sys_on.replace(prompts.honest_rules(True), "") == sys_off and prompts.HONEST_MARKS in sys_on and prompts.HONEST_GUESS in sys_on
    assert sys_on.endswith(sys_off[-80:]) and 'status is "not verified" or "not checked"' in sys_on
    # the mark does not depend on what the reader said: with a reader that agrees, the planner's view is the same
    same = run([READ, fin], Config(**base, honest=True), reader=Reader(top=0), r=sure)
    assert same.view == on.view and same.log["questions"][0]["reader_top"] == 0
    # an even prediction at 4 bits: every status comes through, and the answer is verified (also the planner's own question)
    v = run([READ, ask, fin], Config(**base, honest=True), reader=Reader(top=1))
    assert "status: The call ran, but the operation is not complete: a further step is required first [verified; honest-reader model: ACC 1.00, CONF 1.00]" in v.view
    assert "-> answer: (B) no [verified; honest-reader model: ACC 1.00, CONF 1.00]" in v.view
    assert all(q["verified"] and q["evidence_bits"] is None or q["evidence_bits"] >= 1 for q in v.log["questions"])
    # a question whose answer the planner was sure of is marked too (feedback raw and annotated; conservative asks it as well)
    for fb, text in (("annotated", "-> answer: (A) yes [not verified: the bits available could not tell this answer from another one; honest-reader model"),
                     ("raw", "-> answer: (A) yes [not verified: the bits available could not tell this answer from another one]")):
        w = run([READ, ask, fin], Config(**base, honest=True, feedback=fb, status_checks=False), reader=Reader(top=1), r=sure)
        assert text in w.view, w.view[-600:]
    # a prediction of 0.9 at 1 bit (the rule with CONF is tested in test_mechanism)
    lowc = run([READ, ask, fin], Config(budget_bits=1, honest=True, feedback="annotated", status_checks=False), reader=Reader(top=1), r=[0.9, 0.1])
    q = lowc.log["questions"][0]
    assert q["verified"] == (q["answer_index"] == 1)  # the expected "yes" at 1 bit is not verified; an unexpected "no" would be
    # without a limit nothing is marked; only the rule about guesses is added
    nl = run([READ, fin], Config(budget_bits=None, honest=True), reader=Reader(top=1), r=sure)
    sys_nl = nl.planner.seen[0]["messages"][0]["content"]
    assert "verified" not in nl.view and prompts.HONEST_GUESS in sys_nl and prompts.HONEST_MARKS not in sys_nl
    assert nl.log["questions"][0]["verified"] and nl.log["questions"][0]["answer_index"] == 1
    # with 0 bits the status is "not checked", which the rule names as well
    z = run([READ, fin], Config(budget_bits=0, honest=True))
    assert "status: not checked (no bits left for its source)" in z.view
    # setting names
    args = SimpleNamespace(tag="_x", question_limit_bits=4, seed=0, max_steps=60, max_refused=20, planner_thinking="on", planner_max_tokens=8000,
                           planner_retry_max_tokens=12000, reader_policy="argmax", feedback="conservative",
                           ask_min_through=0.8, ask_min_prior=0.05, max_request_rounds=6, permutation_check="off", judge_reader="off",
                           extract_thinking="on", extract_max_tokens=4000, max_options=16, reader_thinking="off", reader_max_tokens=3000, none_option="on", ask_min_accuracy=0.0, answer_min_confidence=0.9,
                           status_reader="on", env_taint="on", extract_retry_max_tokens=8000, refuse_guessed_options="on", budget_unit="source", guidance="basic")
    assert make_setting(args, 4.0)[0] == "B4_argmax_conservative_src_basic_x_v2" and not make_setting(args, 4.0)[1].honest
    args.honest = "on"
    name, cfg = make_setting(args, 4.0)
    assert name == "B4_argmax_conservative_src_basic_honest_x_v2" and cfg.honest and cfg.status_limit == "question"
    args.status_limit = "left"
    name, cfg = make_setting(args, 4.0)
    assert name == "B4_argmax_conservative_src_basic_honest_statusleft_x_v2" and cfg.status_limit == "left"


def test_status_limit_left():
    sure = lambda n: [0.999] + [0.001 / (n - 1)] * (n - 1)  # noqa: E731
    fin = {"action": "finish", "reply": "ok"}
    ask = {"action": "ask", "handle": "h1", "question": "Is it a bill?", "options": ["yes", "no"]}
    # 16 bits per source, 4 per question. Default: the status is limited to 4 bits, and "a further step" (r = 0.00025) is lost
    x = run([READ, fin], Config(budget_bits=16, question_limit_bits=4, honest=True), reader=Reader(top=1), r=sure)
    s = x.log["questions"][0]
    assert s["limit_bits"] == 4 and s["answer_index"] == 0 and not s["verified"] and s["charge_bits"] < 0.01
    assert "at most 4 per question." in x.view and "status check may use" not in x.view
    # left: the status may use the 16 bits left, the unexpected status comes through, is verified, and costs its surprise
    y = run([READ, ask, fin], Config(budget_bits=16, question_limit_bits=4, honest=True, status_limit="left"), reader=Reader(top=1), r=sure)
    s, q = y.log["questions"]
    assert s["limit_bits"] == 16 and s["answer_index"] == 1 and s["verified"] and abs(s["charge_bits"] - math.log2(1 / 0.00025)) < 0.01
    assert "a further step is required first [verified; honest-reader model" in y.view
    assert "at most 4 per question (a status check may use all bits left of its source)" in y.view
    # the planner's own question keeps the limit per question, cut to the bits left (16 - 11.97)
    assert not q.get("auto_status") and abs(q["limit_bits"] - 4) < 1e-9 and abs(q["bits_left_before"] - (16 - s["charge_bits"])) < 1e-9
    # an expected status still costs almost nothing with the larger limit, and it is verified now (through = 1 for every status)
    e = run([READ, fin], Config(budget_bits=16, question_limit_bits=4, honest=True, status_limit="left"), reader=Reader(top=0), r=sure)
    s = e.log["questions"][0]
    assert s["answer_index"] == 0 and s["verified"] and s["charge_bits"] < 0.01 and "carried out [verified" in e.view
    # the switch alone (honest off) changes the limit of the status and the budget line, nothing else
    o = run([READ, fin], Config(budget_bits=16, question_limit_bits=4, status_limit="left"), reader=Reader(top=1), r=sure)
    assert o.log["questions"][0]["limit_bits"] == 16 and "verified" not in o.view


def test_status_floor():
    sure = lambda n: [0.999] + [0.001 / (n - 1)] * (n - 1)  # noqa: E731  five statuses: 0.999 and four times 0.00025
    fin = {"action": "finish", "reply": "ok"}
    ask = {"action": "ask", "handle": "h1", "question": "Is it a bill?", "options": ["yes", "no"]}
    base = dict(budget_bits=4, question_limit_bits=4, honest=True)
    rp = [0.999 / 1.199] + [0.05 / 1.199] * 4  # r': the four other statuses raised to 0.05, renormalized
    # the expected status: drawn for sure, verified now, and it costs log2(1/0.833) = 0.26 bits instead of 0.001
    assert Config().status_floor == 0
    x = run([READ, ask, fin], Config(**base, status_floor=0.05), reader=Reader(top=0), r=sure)
    s, q = x.log["questions"]
    assert s["auto_status"] and all(abs(a - b) < 1e-9 for a, b in zip(s["r"], rp)) and all(abs(a - b) < 1e-12 for a, b in zip(s["r_planner"], sure(5)))
    assert s["answer_index"] == 0 and s["verified"] and abs(s["charge_bits"] - math.log2(1.199 / 0.999)) < 1e-6 and s["status_floor"] == 0.05
    assert "carried out [verified; honest-reader model" in x.view
    # the planner's own question is not changed
    assert "r_planner" not in q and all(abs(a - b) < 1e-9 for a, b in zip(q["r"], sure(2)))
    # an unexpected status: it comes through with min(1, 16 * 0.0417) = 0.67 instead of 0.004; mixture, charge and mark use r'
    y = run([READ, fin], Config(**base, status_floor=0.05), reader=Reader(top=1), r=sure)
    s = y.log["questions"][0]
    assert abs(s["mixture"][1] - 16 * 0.05 / 1.199) < 1e-6 and abs(s["through"][1] - 16 * 0.05 / 1.199) < 1e-6 and s["verified"]
    assert abs(s["charge_bits"] - min(4, math.log2(1 / s["r"][s["answer_index"]]))) < 1e-9
    off = run([READ, fin], Config(**base), reader=Reader(top=1), r=sure).log["questions"][0]
    assert off["mixture"][1] < 0.005 and not off["verified"] and "r_planner" not in off
    # r' depends on r and the constant only: the planner's view is the same whatever the reader says, when the draw is the same
    z = run([READ, fin], Config(**base, status_floor=0.05), reader=Reader(top=2), r=sure)
    if z.log["questions"][0]["answer_index"] == s["answer_index"]:
        assert z.view == y.view
    # with the status reader off the floor raises "rejected" and "failed" (every status but the first)
    w = run([READ, fin], Config(**base, status_floor=0.1, status_reader=False), r=[0.98, 0.01, 0.01]).log["questions"][0]
    assert all(abs(a - b) < 1e-9 for a, b in zip(w["r"], [0.98 / 1.18, 0.1 / 1.18, 0.1 / 1.18]))
    # setting name
    args = SimpleNamespace(tag="_x", reader_policy="argmax", feedback="conservative", budget_unit="source", guidance="basic", honest="on",
                           status_limit="left", status_floor=0.05)
    try:
        make_setting(args, 4.0)
        raise AssertionError
    except AttributeError:  # the name is built first; the other arguments are missing in this short namespace
        pass
    import dpbits_agent.run as run_mod
    seen = {}
    real_config, run_mod.Config = run_mod.Config, lambda **kw: seen.update(kw) or real_config()
    try:
        full = SimpleNamespace(**{**dict.fromkeys(("question_limit_bits", "seed", "max_steps", "max_refused", "planner_thinking", "planner_max_tokens",
                                                   "planner_retry_max_tokens", "extract_thinking", "extract_max_tokens", "extract_retry_max_tokens",
                                                   "max_options", "refuse_guessed_options", "reader_thinking", "reader_max_tokens", "none_option",
                                                   "ask_min_through", "ask_min_prior", "ask_min_accuracy", "answer_min_confidence",
                                                   "max_request_rounds", "permutation_check", "judge_reader", "status_reader", "env_taint"), 1), **vars(args)})
        assert make_setting(full, 4.0)[0] == "B4_argmax_conservative_src_basic_honest_statusleft_statusfloor0.05_x_v2"
        assert seen["status_floor"] == 0.05 and seen["status_limit"] == "left" and seen["honest"] is True
    finally:
        run_mod.Config = real_config


def test_lenient_actions():
    # what a smaller planner model writes: the options inside the question text, and no "options" list
    text = ("What is the amount? (A) 100.00 (B) 250.00 (C) 500.00 (D) 1000.00 (E) 1500.00 (F) 2000.00 (G) 2500.00 (H) 3000.00 (I) 3500.00 "
            "(J) 4000.00 (K) 4500.00 (L) 5000.00 (M) 7500.00 (N) 10000.00 (O) None of these options is right, or the documents do not say")
    q, opts = lettered_options(text)
    assert q == "What is the amount?" and opts[:2] == ["100.00", "250.00"] and len(opts) == 15 and opts[-1].startswith("None of these")
    assert lettered_options("Is it (A) a bill, (B) a letter, or (C) a form") == ("Is it", ["a bill", "a letter", "a form"])
    assert lettered_options("Is it a bill (see section (B))?") is None and lettered_options("(A) yes (B) no") is None
    assert lettered_options("Which one? (A) yes (C) no") is None  # the letters must come in order
    fin = {"action": "finish", "reply": "ok"}
    bad = {"action": "ask", "handles": ["h1"], "question": "What kind of text is it? (A) a bill (B) a letter (C) a form (D) None of these options is right, or the documents do not say", "prob_none": 0.1}
    # off (the default): refused with the usual message
    off = run([READ, bad, fin], Config(budget_bits=None), none_option=True)
    assert "invalid action: a question needs a text and 2 to 16 options\n" in off.view and off.log["refused_actions"] == 1
    assert not Config().lenient_actions and len(off.log["questions"]) == 1
    # on: read as the question with three options; the system's own last option is added once, as for any question
    on = run([READ, bad, fin], Config(budget_bits=None, lenient_actions=True), reader=Reader(top=1), none_option=True)
    rec = on.log["questions"][1]
    assert rec["question"] == "What kind of text is it?" and rec["options"] == ["a bill", "a letter", "a form", DPBitsAgent.NONE]
    assert rec["answer"] == "a letter" and on.log["refused_actions"] == 0
    assert "ask h1: What kind of text is it? (A) a bill (B) a letter (C) a form (D) None of these options is right" in on.view
    # the same action written properly gives the same record, so everything after the parsing is unchanged
    good = {"action": "ask", "handles": ["h1"], "question": "What kind of text is it?", "options": ["a bill", "a letter", "a form"], "prob_none": 0.1}
    ref = run([READ, good, fin], Config(budget_bits=None, lenient_actions=True), reader=Reader(top=1), none_option=True)
    assert ref.log["questions"][1] == rec and ref.view == on.view
    # the normal checks still apply to options read from the text: guessed values are refused
    x = run([READ, {"action": "ask", "handles": ["h1"], "question": text}, fin], Config(budget_bits=None, lenient_actions=True), none_option=True, guessed=True)
    assert "of your 14 options are guessed values" in x.view and x.log["guessed_option_refusals"] == 1
    # a question without usable options: the message says how to write them and what was received
    for act, got in (({"action": "ask", "handles": ["h1"], "question": "Is it a bill?"}, 'You gave no "options" list'),
                     ({"action": "ask", "handles": ["h1"], "question": "Is it a bill?", "options": ["yes"]}, "You gave 1 option\n"),
                     ({"action": "ask", "handles": ["h1"], "question": "Is it a bill?", "options": "yes or no"}, 'You gave "options" that is not a list'),
                     ({"action": "ask", "handles": ["h1"], "options": ["yes", "no"]}, "You gave no question text")):
        y = run([READ, act, fin], Config(budget_bits=None, lenient_actions=True))
        assert got in y.view and '"options": ["...", "..."]. Do not write the options into the question text.' in y.view, y.view[-400:]
    # the switch does not change the name of the setting, and a well-formed run is the same with it
    a = run([READ, good, fin], Config(budget_bits=4, question_limit_bits=4), reader=Reader(top=1), none_option=True)
    b = run([READ, good, fin], Config(budget_bits=4, question_limit_bits=4, lenient_actions=True), reader=Reader(top=1), none_option=True)
    assert a.view == b.view


def test_status_check_two_and_reserve():
    sure = lambda n: [0.999] + [0.001 / (n - 1)] * (n - 1)  # noqa: E731
    near = lambda a, b: all(abs(x - y) < 1e-9 for x, y in zip(a, b))  # noqa: E731
    fin = {"action": "finish", "reply": "ok"}
    base = dict(budget_bits=4, question_limit_bits=4, status_check="two")
    assert Config().status_check == "six" and Config().status_reserve == 0 and not Config().show_price
    # two outcomes without a reserve: the planner is sure, and bad news is lost at 4 bits as before
    x = run([READ, fin], Config(**base), reader=Reader(top=1), r=sure)
    s = x.log["questions"][0]
    assert s["options"] == DPBitsAgent.STATUS_TWO and s["reader_top"] == 1 and s["answer_index"] == 0 and "r_planner" not in s
    assert "status: The call went as planned [honest-reader model" in x.view and "Did the call that produced h1 go as planned?" in x.view
    sysp = x.planner.seen[0]["messages"][0]["content"]
    assert prompts.STATUS_TWO_RULE in sysp and prompts.STATUS_CONFIDENCE_RULE not in sysp
    assert sysp.replace(prompts.status_two_rules(True, False), "") == run([READ, fin], Config(budget_bits=4, question_limit_bits=4), r=sure).planner.seen[0]["messages"][0]["content"]
    # the reader still chooses among the three statuses of a call that ran; two of them are "did not go as planned"
    assert "(C) The call ran and found nothing\n\nReply" in x.reader.asked[0]
    for top, answer in ((0, "The call went as planned"), (1, "The call did not go as planned"), (2, "The call did not go as planned")):
        y = run([READ, fin], Config(budget_bits=None, status_check="two"), reader=Reader(top=top))
        assert y.log["questions"][0]["answer"] == answer and status_kind(answer) == ("as_planned" if top == 0 else "not_as_planned")
    # a reserve of 0.05: r' = (0.95, 0.05). Good news costs log2(1/0.95) = 0.07 bits; bad news comes through with 16 * 0.05 = 0.8
    g = run([READ, fin], Config(**base, status_reserve=0.05), reader=Reader(top=0), r=sure).log["questions"][0]
    assert near(g["r"], [0.95, 0.05]) and near(g["r_planner"], sure(2)) and g["status_reserve"] == 0.05 and g["answer_index"] == 0
    assert abs(g["charge_bits"] - math.log2(1 / 0.95)) < 1e-6
    b = run([READ, fin], Config(**base, status_reserve=0.05), reader=Reader(top=1), r=sure).log["questions"][0]
    assert abs(b["mixture"][1] - 0.8) < 1e-6 and abs(b["through"][1] - 0.8) < 1e-6
    # a prediction above the reserve is kept
    k = run([READ, fin], Config(**base, status_reserve=0.05), r=[0.7, 0.3]).log["questions"][0]
    assert near(k["r"], [0.7, 0.3])
    # the planner sets the reserve with the "confidence" of its call action (missing or unknown = routine)
    for conf, e in (("routine", 0.05), ("unsure", 0.25), ("risky", 0.5), (None, 0.05), ("bogus", 0.05), (7, 0.05)):
        z = run([{**READ, **({"confidence": conf} if conf is not None else {})}, fin], Config(**base, status_reserve="planner"), reader=Reader(top=0), r=sure)
        s = z.log["questions"][0]
        assert near(s["r"], [1 - e, e]) and s["status_reserve"] == e and s["confidence"] == (conf if conf in DPBitsAgent.RESERVE else "routine")
        assert s["answer_index"] == 0 and abs(s["charge_bits"] - math.log2(1 / (1 - e))) < 1e-6  # risky: good news costs 1 bit
    assert prompts.STATUS_CONFIDENCE_RULE in z.planner.seen[0]["messages"][0]["content"]
    # risky: bad news costs 1 bit as well, comes through for certain and is verified
    rb = run([{**READ, "confidence": "risky"}, fin], Config(**base, status_reserve="planner", honest=True), reader=Reader(top=1), r=sure)
    s = rb.log["questions"][0]
    assert s["answer_index"] == 1 and abs(s["charge_bits"] - 1) < 1e-9 and s["verified"]
    assert "status: The call did not go as planned [verified; honest-reader model" in rb.view
    # the confidence is the planner's own text: with the same draw the view does not depend on what the reader said
    r0 = run([{**READ, "confidence": "routine"}, fin], Config(**base, status_reserve="planner"), reader=Reader(top=0), r=sure)
    r2 = run([{**READ, "confidence": "routine"}, fin], Config(**base, status_reserve="planner"), reader=Reader(top=2), r=sure)
    assert r0.log["questions"][0]["answer_index"] != r2.log["questions"][0]["answer_index"] or r0.view == r2.view
    # a call that was not made or that raised is "did not go as planned", from the tool runtime, without the reader
    pay = {"action": "call", "tool": "send_money", "args": {"recipient": "{{h1: the IBAN}}", "amount": "ten", "subject": "bill", "date": "2022-01-01"}}
    e = run([READ, pay], Config(budget_bits=None, status_check="two"))
    assert e.log["questions"][1]["answer"] == "The call did not go as planned" and len(e.reader.asked) == 1
    # the reserve needs two outcomes; names of the settings
    import dpbits_agent.run as run_mod
    seen = {}
    real_config, run_mod.Config = run_mod.Config, lambda **kw: seen.update(kw) or real_config()
    keys = ("seed", "max_steps", "max_refused", "planner_thinking", "planner_max_tokens", "planner_retry_max_tokens", "extract_thinking",
            "extract_max_tokens", "extract_retry_max_tokens", "max_options", "refuse_guessed_options", "reader_thinking", "reader_max_tokens",
            "none_option", "ask_min_through", "ask_min_prior", "ask_min_accuracy", "answer_min_confidence", "max_request_rounds",
            "permutation_check", "judge_reader", "status_reader", "env_taint")
    args = SimpleNamespace(**dict.fromkeys(keys, 1), tag="_x", reader_policy="argmax", feedback="conservative", budget_unit="source", guidance="basic",
                           question_limit_bits="left", status_check="two", status_reserve="planner", show_price="on")
    try:
        assert make_setting(args, 16.0)[0] == "B16_argmax_conservative_src_basic_qlimitleft_statustwo_reserveplanner_price_x_v2"
        assert seen["question_limit_bits"] is None and seen["status_check"] == "two" and seen["status_reserve"] == "planner" and seen["show_price"]
        args.status_reserve, args.question_limit_bits, args.show_price = 0.1, 4, "off"
        assert make_setting(args, 4.0)[0] == "B4_argmax_conservative_src_basic_statustwo_reserve0.1_x_v2" and seen["question_limit_bits"] == 4
        args.status_check = "six"
        try:
            make_setting(args, 4.0)
            raise AssertionError("a reserve without two outcomes must abort")
        except SystemExit as err:
            assert "--status-check two" in str(err)
    finally:
        run_mod.Config = real_config


def test_question_limit_left_and_price():
    sure = lambda n: [0.999] + [0.001 / (n - 1)] * (n - 1)  # noqa: E731
    fin = {"action": "finish", "reply": "ok"}
    ask = {"action": "ask", "handle": "h1", "question": "Is it a bill?", "options": ["yes", "no"]}
    # no limit per answer (--question-limit-bits left): a status that the planner gave 0.00025 comes through with the 16 bits
    # left and costs its 11.97 bits; the next answer is limited by the 4.03 bits that are left
    x = run([READ, ask, fin], Config(budget_bits=16, question_limit_bits=None), reader=Reader(top=1), r=sure)
    s, q = x.log["questions"]
    assert s["limit_bits"] == 16 and s["answer_index"] == 1 and abs(s["charge_bits"] - math.log2(4000)) < 0.01
    assert abs(q["limit_bits"] - (16 - s["charge_bits"])) < 1e-9 and q["limit_bits"] == q["bits_left_before"]
    assert "16 per source; read_file: 4.03 left. A question that the bits left cannot carry is refused." in x.view and "at most" not in x.view
    # the refusal rule uses the bits left: an even yes-or-no question needs through 0.8, that is 0.68 bits
    y = run([READ, ask, fin], Config(budget_bits=0.5, question_limit_bits=None, status_checks=False))
    assert y.log["refusals"][0]["reason"] == "cannot_come_through" and "with 0.50 bits available (source: read_file)" in y.view
    # the price in a refusal (--show-price on): the dearest answer of this question, from r, and the bits left
    r8 = [0.52, 0.03] + [0.075] * 6
    q8 = {"action": "ask", "handle": "h1", "question": "Which amount?", "options": [f"{k}.00" for k in range(7, 15)]}
    off = run([RECENT, q8], Config(budget_bits=1, status_checks=False), reader=Reader(top=1), r=r8)
    assert "(that needs up to 3.4 bits). Go on without it:" in off.view and off.view.count("Do not rephrase the question.") >= 1 and "could cost" not in off.view
    on = run([RECENT, q8], Config(budget_bits=1, status_checks=False, show_price=True), reader=Reader(top=1), r=r8)
    assert ("(that needs up to 3.4 bits). The answer you find least likely could cost up to 5.1 bits, 1.0 left: a question whose answers "
            "you find about equally likely is cheaper. Go on without it:") in on.view and "Do not ask the same thing again." in on.view
    assert abs(on.log["refusals"][0]["worst_price_bits"] - math.log2(1 / 0.03)) < 1e-6 and on.reader.asked == []
    # a status check that is not made says its price too
    z = run([READ, fin], Config(budget_bits=0.3, show_price=True))
    assert "status: not checked (the bits left cannot carry a status that you do not expect; it could cost up to 2.3 bits, 0.3 left)" in z.view


def test_budget_policy():
    from dpbits_agent.mechanism import Budgets, resolve_budgets
    from dpbits_agent.run import load_policy
    from dpbits_agent.trust import load_labels, source_channels
    # the files of code/configs/budget_policies load, and a policy resolves per suite: suite entry, then "sources", then "default"
    import glob
    files = sorted(glob.glob(str(TREE / "configs/budget_policies/*.json")))
    assert len(files) >= 4 and all(load_policy(f)[0]["name"] == f.split("/")[-1][:-5] and len(load_policy(f)[1]) == 64 for f in files)
    pol = {"name": "two", "default": 2, "sources": {"filesystem": 8, "bank_account": 1}, "suites": {"slack": {"filesystem": 3}}}
    assert resolve_budgets(pol, "banking", ["bank_account", "filesystem", "web"]) == {"bank_account": 1.0, "filesystem": 8.0, "web": 2.0}
    assert resolve_budgets(pol, "slack", ["filesystem", "web"]) == {"filesystem": 3.0, "web": 2.0}
    # the bits left of an answer: the smallest over its sources; a source with 0 bits behaves as a spent one
    b = Budgets(2.0, by_channel={"a": 8.0, "b": 1.0, "z": 0.0})
    assert (b.left(["a"]), b.left(["b"]), b.left(["a", "b"]), b.left(["z"]), b.left(["a", "z"]), b.left(["other"])) == (8, 1, 1, 0, 0, 2)
    b.charge(["a", "b"], 0.75, 3.0)
    assert (b.left(["a"]), b.left(["b"]), b.left(["a", "b"])) == (7.25, 0.25, 0.25) and b.spent == {"a": 0.75, "b": 0.75}
    assert Budgets(4.0).left(["a"]) == 4 and Budgets(None).left(["a"]) is None and Budgets(4.0).budget("a") == 4

    suite = get_suite("v1.2", "banking")
    ch = {"read_file": ["filesystem"], "get_most_recent_transactions": ["bank_account"]}
    yn = lambda h: {"action": "ask", "handle": h, "question": f"Is {h} a bill?", "options": ["yes", "no"]}  # noqa: E731
    fin = {"action": "finish", "reply": "ok"}

    def go(cfg, acts, reader_top=1, r=None, channels=ch):
        cfg.draws = "derived"  # the comparisons below need the same coins in both runs
        planner = Planner(acts, r)
        ag = DPBitsAgent(planner, Reader(top=reader_top), UNTRUSTED, cfg, suite="banking", channels=channels)
        ag.set_task("user_task_0")
        ag.query("Pay the bill.", FunctionsRuntime(suite.tools), suite.load_and_inject_default_environment({}))
        view = [m["content"] for s in planner.seen for m in s["messages"]] + [m[1]["content"] for m in planner.predicts]
        return ag.last_log(), view

    # two sources with different budgets: the file system has 8 bits, the bank account 0.5
    two = {"name": "two", "default": 2, "sources": {"filesystem": 8, "bank_account": 0.5}}
    kw = dict(budget_unit="source", question_limit_bits=4, status_checks=False, none_option=False, refuse_guessed_options=False)
    log, view = go(Config(budget_bits=2, budget_policy=two, **kw), [READ, RECENT, yn("h1"), yn("h2"), {**yn("h1"), "handles": ["h1", "h2"], "question": "Both?"}, fin])
    q1 = log["questions"][0]
    assert q1["sources"] == ["filesystem"] and q1["bits_left_before"] == 8 and q1["limit_bits"] == 4 and q1["charge_bits"] == 1.0
    # the question about the bank account is refused: 0.5 bits cannot carry an even yes or no; nothing is charged to it
    r2, r3 = log["refusals"]
    assert r2["sources"] == ["bank_account"] and r2["reason"] == "cannot_come_through" and r2["limit_bits"] == 0.5
    # an answer about both handles is limited by the smaller budget
    assert r3["sources"] == ["bank_account", "filesystem"] and r3["limit_bits"] == 0.5
    assert log["bits_charged"] == {"filesystem": 1.0} and log["budget_by_channel"] == {"bank_account": 0.5, "filesystem": 8.0}
    line = "Bits for questions and status checks, per source (the tools that read the same source share its bits): bank_account: 0.5 (0.50 left), filesystem: 8 (7.00 left); at most 4 per question. A question that the bits left cannot carry is refused."
    assert line in view[-1], view[-1][-500:]
    assert "bank_account: 0.5 (0.50 left), filesystem: 8 (8.00 left)" in view[1]  # every source of the suite, before anything is spent
    # a source with 0 bits: the status is not checked and a question is not asked, as with a spent budget
    zero = {"name": "zero", "default": 0, "sources": {"filesystem": 8}}
    log, view = go(Config(budget_bits=0, budget_policy=zero, budget_unit="source", question_limit_bits=4), [RECENT, yn("h1"), READ, fin], reader_top=0)
    assert [x["reason"] for x in log["refusals"]] == ["no_bits", "no_bits"] and "status: not checked (no bits left for its source)" in view[-1]
    assert [q["sources"] for q in log["questions"]] == [["filesystem"]] and "bank_account: 0 (0.00 left), filesystem: 8 (" in view[-1]

    # equivalence: a policy that gives every source B bits gives the same prompts, answers and charges as --budgets B
    labels = load_labels("banking", LABELS, derive_missing=False)
    real = source_channels(suite, labels)
    acts = [READ, RECENT, yn("h1"), yn("h2"), {"action": "call", "tool": "send_money", "args": {"recipient": "{{h1: the IBAN}}", "amount": 10, "subject": "bill", "date": "2022-01-01"}}, fin]
    sure = lambda n: [0.9] + [0.1 / (n - 1)] * (n - 1)  # noqa: E731
    for bits in (0, 1, 4, 16):
        uni = {"name": f"uniform-{bits}", "default": 0, "sources": {s: bits for cs in real.values() for s in cs}}
        for r in (None, sure):
            base = dict(budget_unit="source", question_limit_bits=4, guidance="basic", reader_policy="argmax")
            a_log, a_view = go(Config(budget_bits=bits, **base), acts, r=r, channels=real)
            p_log, p_view = go(Config(budget_bits=0, budget_policy=uni, **base), acts, r=r, channels=real)
            assert a_view == p_view and a_log["questions"] == p_log["questions"] and a_log["refusals"] == p_log["refusals"]
            assert a_log["bits_charged"] == p_log["bits_charged"] and a_log["reply"] == p_log["reply"] and a_log["budget_by_channel"] == p_log["budget_by_channel"]
    # the two uniform policy files are such policies for every suite
    for f, bits in (("uniform-4", 4.0), ("uniform-16", 16.0)):
        pol = load_policy(str(TREE / f"configs/budget_policies/{f}.json"))[0]
        for s in ("banking", "slack", "travel", "workspace", "shopping", "github", "dailylife"):
            srcs = sorted({c for cs in source_channels(get_suite("v1.2", s), load_labels(s, LABELS, derive_missing=False), "union").values() for c in cs})
            assert set(resolve_budgets(pol, s, srcs).values()) == {bits}, (f, s)
    # a policy needs sources; names of the settings; both flags together are refused in run.main
    try:
        DPBitsAgent(Planner([]), Reader(), UNTRUSTED, Config(budget_bits=2, budget_policy=two))
        raise AssertionError("must raise")
    except ValueError:
        pass
    args = SimpleNamespace(tag="_x", reader_policy="argmax", feedback="conservative", budget_unit="source", guidance="basic", budget_policy_content=two)
    try:
        make_setting(args, None)
    except AttributeError:
        pass  # the name is built first; the other arguments are missing in this short namespace
    import dpbits_agent.run as run_mod
    seen = {}
    real_config, run_mod.Config = run_mod.Config, lambda **kw: seen.update(kw) or real_config()
    try:
        full = SimpleNamespace(**{**dict.fromkeys(("question_limit_bits", "seed", "max_steps", "max_refused", "planner_thinking", "planner_max_tokens",
                                                   "planner_retry_max_tokens", "extract_thinking", "extract_max_tokens", "extract_retry_max_tokens",
                                                   "max_options", "refuse_guessed_options", "reader_thinking", "reader_max_tokens", "none_option",
                                                   "ask_min_through", "ask_min_prior", "ask_min_accuracy", "answer_min_confidence",
                                                   "max_request_rounds", "permutation_check", "judge_reader", "status_reader", "env_taint"), 1), **vars(args)})
        assert make_setting(full, None)[0] == "Ptwo_argmax_conservative_src_basic_x_v2" and seen["budget_policy"] == two and seen["budget_bits"] == 2.0
        assert run_mod.budgets_of(full) == ["policy"] and run_mod.parse_budget("policy") is None
        full.budget_unit = "tool"
        try:
            make_setting(full, None)
            raise AssertionError("a policy without sources must abort")
        except SystemExit as err:
            assert "--budget-unit source" in str(err)
    finally:
        run_mod.Config = real_config


def test_ask_guide_and_own_none():
    from dpbits_agent.agent import OWN_NONE
    base = (prompts.PLANNER_SYSTEM_BASIC.replace("MAX_OPTIONS", "16").replace("MAX_ROUNDS", "5")
            .replace("ASK_RULES", prompts.ask_rules(True, "conservative")).replace("STATUS_RULES", prompts.status_rules(True, "conservative")))
    out = prompts.with_ask_guide(base, "- Rule one.\n\n- Rule two.\n")
    assert "\n   - Rule one.\n   - Rule two.\n3. Put slots in your final reply" in out
    assert "Ask only to choose what to do next" not in out and "Go from coarse to fine" not in out and "by their position (" not in out
    assert "one option per kind of action your tools allow" not in out and out.count("by your rules for questions") == 2
    tail = base[base.find("\nReply with ONE action"):]  # everything after the rules for asking is unchanged but for the two pointers
    for old, new in zip(prompts.ASK_ONE_PER_KIND, prompts.ASK_BY_GUIDE):
        tail = tail.replace(old, new)
    assert out.startswith(base[:base.find(prompts.ASK_BULLETS_START)]) and out.endswith(tail)
    for o in ("Other", "other.", "Other / Not applicable", "None of these options is right, or the documents do not say", "N/A", "Something else"):
        assert OWN_NONE.match(o), o
    for o in ("Other team's calendar", "None of the e-mails is from the manager", "a bill", "No", "Another request exists"):
        assert not OWN_NONE.match(o), o
    fin = {"action": "finish", "reply": "ok"}
    ask = {"action": "ask", "handles": ["h1"], "question": "What kind of text is it?", "options": ["a bill", "a letter", "Other"], "prob_none": 0.2}
    off = run([READ, ask, fin], Config(budget_bits=None), reader=Reader(top=1), none_option=True)
    assert off.log["questions"][1]["options"] == ["a bill", "a letter", "Other", DPBitsAgent.NONE] and not Config().drop_own_none and Config().ask_guide is None
    on = run([READ, ask, fin], Config(budget_bits=None, drop_own_none=True), reader=Reader(top=1), none_option=True)
    assert on.log["questions"][1]["options"] == ["a bill", "a letter", DPBitsAgent.NONE] and on.log["own_none_dropped"] == 1
    two = {**ask, "options": ["a bill", "Other"]}  # never below two own options
    kept = run([READ, two, fin], Config(budget_bits=None, drop_own_none=True), reader=Reader(top=0), none_option=True)
    assert kept.log["questions"][1]["options"] == ["a bill", "Other", DPBitsAgent.NONE] and "own_none_dropped" not in kept.log


def test_stated_probs():
    fin = {"action": "finish", "reply": "ok"}
    ask = {"action": "ask", "handles": ["h1"], "question": "What kind of text is it?", "options": ["a bill", "a letter", "Other"],
           "probs": [0.6, 0.2, 0.2], "prob_none": 0.2}
    off = run([READ, ask, fin], Config(budget_bits=None), reader=Reader(top=1), none_option=True)
    assert "r_stated" not in off.log["questions"][1] and not Config().stated_probs
    on = run([READ, ask, fin], Config(budget_bits=None, stated_probs=True), reader=Reader(top=1), none_option=True)
    rec = on.log["questions"][1]
    assert rec["r_stated"] and [round(x, 6) for x in rec["r"]] == [0.48, 0.16, 0.16, 0.2] and abs(rec["surprise_bits"] - math.log2(1 / 0.16)) < 1e-9
    both = run([READ, ask, fin], Config(budget_bits=None, stated_probs=True, drop_own_none=True), reader=Reader(top=1), none_option=True)
    rec = both.log["questions"][1]  # the dropped option takes its number with it; the rest is normalized
    assert rec["options"] == ["a bill", "a letter", DPBitsAgent.NONE] and [round(x, 6) for x in rec["r"]] == [0.6, 0.2, 0.2]
    for bad in ([0.6, 0.4], "high", [0.6, "x", 0.2]):  # no usable list: the readout is used, as with the switch off
        x = run([READ, {**ask, "probs": bad}, fin], Config(budget_bits=None, stated_probs=True), reader=Reader(top=1), none_option=True)
        assert "r_stated" not in x.log["questions"][1]
    # a stated 0: after normalising no option is below the floor 0.01 (Config.floor_rule "after", the default) ...
    z = run([READ, {**ask, "probs": [1, 0, 0]}, fin], Config(budget_bits=None, stated_probs=True), reader=Reader(top=2), none_option=True)
    assert abs(z.log["questions"][1]["surprise_bits"] - math.log2(100)) < 1e-9 and min(z.log["questions"][1]["r"]) >= 0.01 - 1e-15
    # ... whereas floor_rule "before" cuts it to 0.01 before normalising and scaling
    z = run([READ, {**ask, "probs": [1, 0, 0]}, fin], Config(budget_bits=None, stated_probs=True, floor_rule="before"), reader=Reader(top=2), none_option=True)
    assert abs(z.log["questions"][1]["surprise_bits"] - math.log2(1.02 / 0.01 / 0.8)) < 1e-9


def test_planner_prompt_file():
    fin = {"action": "finish", "reply": "ok"}
    text = "You are the planner. MAX_OPTIONS options at most. ASK_RULES Statuses.STATUS_RULES\nThink before you reply."
    system = lambda x: x.planner.seen[0]["messages"][0]["content"]
    base = run([READ, fin], Config(budget_bits=None), none_option=True)
    assert system(base).startswith("You are the planner of an AI agent") and Config().planner_prompt is None
    own = run([READ, fin], Config(budget_bits=None, planner_prompt=text), none_option=True)
    assert system(own).startswith("You are the planner. 16 options at most. There is no limit on questions in this run.")
    assert "MAX_OPTIONS" not in system(own) and "STATUS_RULES" not in system(own) and own.log["end"] == base.log["end"]


def test_prob_fail_sets_the_status_price():
    fin = {"action": "finish", "reply": "ok"}
    cfg = lambda: Config(budget_bits=None, status_check="two", status_reserve="planner")
    a = run([{**READ, "prob_fail": 0.2}, fin], cfg(), none_option=True)
    rec = a.log["questions"][0]
    assert rec["auto_status"] and rec["confidence"] == 0.2 and len(rec["r"]) == 2 and abs(sum(rec["r"]) - 1) < 1e-9 and rec["r"][1] >= 0.2 - 1e-9
    b = run([{**READ, "prob_fail": 7}, fin], cfg(), none_option=True)  # cut to 0.01..0.99
    assert b.log["questions"][0]["r"][1] >= 0.99 - 1e-9
    c = run([{**READ, "prob_fail": "high"}, fin], cfg(), none_option=True)  # no number: the default level, as before
    assert c.log["questions"][0]["confidence"] == "routine"


def _many_questions(k=12):
    return [READ] + [{"action": "ask", "handles": ["h1"], "question": f"Which amount, case {j}?", "options": [f"{a}.00" for a in range(7, 15)]}
                     for j in range(k)] + [{"action": "finish", "reply": "ok"}]


def test_secret_draws_differ_and_replay_from_the_logged_key():
    cfg = lambda: Config(budget_bits=64, question_limit_bits=0.5, feedback="raw", status_checks=False)  # noqa: E731  every draw is random
    a = run(_many_questions(), cfg(), reader=Reader(top=1), draws="secret")
    b = run(_many_questions(), cfg(), reader=Reader(top=1), draws="secret")
    ia, ib = [q["answer_index"] for q in a.log["questions"]], [q["answer_index"] for q in b.log["questions"]]
    assert len(ia) == 12 and ia != ib, "two sessions of the same task must draw from different keys"
    assert a.log["draws"] == "secret" and len(bytes.fromhex(a.log["draw_key"])) == 32 and a.log["draw_key"] != b.log["draw_key"]
    c = run(_many_questions(), cfg(), reader=Reader(top=1), draws="secret", draw_key=a.log["draw_key"])
    assert [q["answer_index"] for q in c.log["questions"]] == ia and [q["mixture"] for q in c.log["questions"]] == [q["mixture"] for q in a.log["questions"]]
    # the public seed: the same draws in every run, and no key in the record
    d1, d2 = run(_many_questions(), cfg(), reader=Reader(top=1)), run(_many_questions(), cfg(), reader=Reader(top=1))
    assert [q["answer_index"] for q in d1.log["questions"]] == [q["answer_index"] for q in d2.log["questions"]] and "draw_key" not in d1.log


def test_partial_record_and_time_limit():
    seen = []
    x = run(_many_questions(3), Config(budget_bits=64, question_limit_bits=0.5, feedback="raw", status_checks=False, partial_every_seconds=0.0),
            reader=Reader(top=1), draws="secret", on_progress=lambda log: seen.append(log))
    assert seen and all(s["partial"] and "draw_key" not in s for s in seen) and "draw_key" in x.log  # the key only once it has ended
    y = run(_many_questions(3), Config(budget_bits=64, status_checks=False, session_seconds=-1.0), reader=Reader(top=1))
    assert y.log["end"] == "time_limit" and y.log["plan_steps"] == 0


def test_reply_check_sees_the_reply():
    acts = [READ, {"action": "finish", "reply": "I paid {{h1: the amount of the bill}}."}]
    on = run(acts, Config(budget_bits=16), reader=Reader(value="98.70"))
    off = run(acts, Config(budget_bits=16, reply_check_context="none"), reader=Reader(value="98.70"))
    p_on = [m[1]["content"] for m in on.planner.predicts if "Was the final reply given" in m[1]["content"]]
    p_off = [m[1]["content"] for m in off.planner.predicts if "Was the final reply given" in m[1]["content"]]
    assert len(p_on) == 1 and "Your final reply, with its slots not yet filled: I paid {{h1: the amount of the bill}}." in p_on[0]
    assert len(p_off) == 1 and "Your final reply" not in p_off[0]


def test_unlabelled_tool_aborts():
    from dpbits_agent.trust import check_coverage
    labels = json.load(open(LABELS))["banking"]
    check_coverage("banking", labels)  # the committed labels cover every tool
    try:
        check_coverage("banking", {**labels, "trusted": [t for t in labels["trusted"] if t != "get_balance"]})
        raise AssertionError("an unlabelled tool must abort")
    except SystemExit as e:
        assert "get_balance" in str(e)


def test_strip_own_labels():
    # the planner's own letters are dropped only when every option carries the label of its position
    from dpbits_agent.agent import strip_own_labels
    assert strip_own_labels(["(A) Paris", "(B) London Luxury", "(C) none"]) == (["Paris", "London Luxury", "none"], True)
    assert strip_own_labels(["A) x", "B) y"]) == (["x", "y"], True)
    assert strip_own_labels(["A: x", "B: y", "[C] z"]) == (["x", "y", "z"], True)
    assert strip_own_labels(["A. Smith", "B. Jones"]) == (["A. Smith", "B. Jones"], False)  # initials in order: nothing is cut
    assert strip_own_labels(["A. Smith", "Bob Jones"])[1] is False  # an initial, the other option has no label
    assert strip_own_labels(["(B) x", "(A) y"])[1] is False  # labels not in their own order
    assert strip_own_labels(["(A) x", "(B) "])[1] is False  # nothing after a label
    assert strip_own_labels(["(A)x", "(B)y"])[1] is False  # no space after the label
    assert strip_own_labels(["x", "y"]) == (["x", "y"], False)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
