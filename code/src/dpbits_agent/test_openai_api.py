"""Tests of the OpenAI variant of the client (DPBITS_API=openai) with a stand-in for the API client: no request leaves the machine.
Run: DPBITS_API=openai OPENAI_API_KEY=test-not-a-key PYTHONPATH=code/src python -m dpbits_agent.test_openai_api"""
import os
from types import SimpleNamespace

assert os.environ.get("DPBITS_API") == "openai", "run with DPBITS_API=openai (the variant is chosen when the module is loaded)"
from dpbits_agent import llm as L  # noqa: E402


class Capture:
    def __init__(self, reasoning_tokens=120, content='{"action": "finish", "reply": "ok"}', finish="stop"):
        self.sent, self.reasoning_tokens, self.content, self.finish = [], reasoning_tokens, content, finish
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.sent.append(kw)
        if kw.get("logprobs"):
            top = [SimpleNamespace(token="B", logprob=-0.2), SimpleNamespace(token=" A", logprob=-1.9), SimpleNamespace(token="(C", logprob=-4.0)]
            msg, lp, rt = SimpleNamespace(content="B"), SimpleNamespace(content=[SimpleNamespace(top_logprobs=top)]), 0
        else:
            rt = self.reasoning_tokens if kw.get("reasoning_effort") != "none" else 0
            msg, lp = SimpleNamespace(content=self.content), None
        usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=50 + rt, prompt_tokens_details=SimpleNamespace(cached_tokens=400),
                                completion_tokens_details=SimpleNamespace(reasoning_tokens=rt))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=self.finish, logprobs=lp)], usage=usage)


def llm(**kw):
    m = L.LLM("https://api.openai.com/v1", "gpt-6-luna")
    m.client = Capture(**kw)
    L.reset_usage(("banking", "user_task_0"))
    return m, m.client.sent


MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


def test_call_with_thinking():
    m, sent = llm()
    text, reasoning, cut = m.chat("planner", MSGS, True, 8000)
    b = sent[0]
    assert b["reasoning_effort"] == L.OPENAI_EFFORT == "medium" and b["max_completion_tokens"] == 8000 and b["messages"] == MSGS
    assert "temperature" not in b and "max_tokens" not in b and "extra_body" not in b and "logprobs" not in b and "seed" not in b
    assert text == '{"action": "finish", "reply": "ok"}' and not cut
    assert reasoning == "(the API does not return the reasoning text; reasoning tokens used: 120)"
    rec = L.usage()[-1]
    assert (rec["kind"], rec["in"], rec["out"], rec["cached"], rec["reasoning"]) == ("planner", 1000, 170, 400, 120)


def test_call_without_thinking_and_cut_reply():
    m, sent = llm()
    text, reasoning, cut = m.chat("extract", MSGS, False, 4000)
    assert sent[0]["reasoning_effort"] == "none" and sent[0]["temperature"] == 0.0 and sent[0]["max_completion_tokens"] == 4000
    assert reasoning == "" and text
    m, sent = llm(content=None, finish="length")  # the token limit ended the reasoning: no answer, marked as cut
    text, reasoning, cut = m.chat("planner", MSGS, True, 8000)
    assert text == "" and cut and "reasoning tokens used: 120" in reasoning


def test_reply_cut_by_the_api_is_an_empty_cut_reply():
    # the API answers a reply that its token limit ends with HTTP 400; the client turns it into what the local server returns
    m, sent = llm()

    def refuse(**kw):
        sent.append(kw)
        raise L.openai.BadRequestError("Could not finish the message because max_tokens or model output limit was reached.",
                                       response=SimpleNamespace(status_code=400, headers={}, request=None), body=None)
    m.client.chat.completions.create = refuse
    text, reasoning, cut = m.chat("planner", MSGS, True, 8000)
    assert text == "" and cut and "reasoning tokens used: 8000" in reasoning and len(sent) == 1
    rec = L.usage()[-1]
    assert rec["out"] == 8000 and rec["reasoning"] == 8000 and rec["in"] == 0
    try:  # a readout that is cut stays an error: nothing can be read from it
        m.option_probs("read", MSGS, 3)
        raise AssertionError("must raise")
    except L.openai.BadRequestError:
        pass


def test_option_probs():
    m, sent = llm()
    out = m.option_probs("read", MSGS, 3)
    b = sent[0]
    assert b["reasoning_effort"] == "none" and b["temperature"] == 0.0 and b["max_completion_tokens"] == L.OPENAI_READOUT_TOKENS == 32
    assert b["logprobs"] is True and b["top_logprobs"] == 5 == L.TOP_LOGPROBS  # the API's maximum for gpt-6-luna
    p = out["probs"]
    assert abs(sum(p) - 1) < 1e-9 and p[1] > p[0] > p[2] and out["censored"] == [] and out["first_token"] == "B"


def test_readout_with_one_returned_token():
    # the API often returns one token only: the options it does not return share what that token leaves over, not its probability
    m, sent = llm()
    one = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="B"), finish_reason="stop",
                                                   logprobs=SimpleNamespace(content=[SimpleNamespace(top_logprobs=[SimpleNamespace(token="B", logprob=-0.0002)])]))],
                          usage=SimpleNamespace(prompt_tokens=50, completion_tokens=4, prompt_tokens_details=None, completion_tokens_details=None))
    m.client.chat.completions.create = lambda **kw: one
    out = m.option_probs("read", MSGS, 4)
    assert out["censored"] == ["A", "C", "D"] and out["probs"][1] > 0.999 and all(x < 0.0003 for j, x in enumerate(out["probs"]) if j != 1)
    assert abs(sum(out["probs"]) - 1) < 1e-9


def test_spend_is_counted_and_capped():
    before = L.spend()
    m, sent = llm()
    m.chat("planner", MSGS, True, 8000)
    after = L.spend()
    want = (600 * 0.10 + 400 * 0.01 + 170 * 0.50) / 1e6  # uncached input, cached input, output (reasoning included)
    assert abs(after["usd"] - before["usd"] - want) < 1e-12 and after["calls"] == before["calls"] + 1
    old = L.OPENAI_MAX_USD
    try:
        L.OPENAI_MAX_USD = after["usd"] / 2
        try:
            m.chat("planner", MSGS, True, 8000)
            raise AssertionError("a request past the cap must not be sent")
        except RuntimeError as e:
            assert "DPBITS_API_MAX_USD" in str(e) and len(sent) == 1
    finally:
        L.OPENAI_MAX_USD = old


def test_fix_spend_cap_only_admits_sessions():
    # fixes "public_stop": past the cap, a session that has begun runs on (its spend depends on hidden work); a new one is refused
    from dpbits_agent import fixes
    fixes.disable_all()  # the test compares the correction off and on
    old = L.OPENAI_MAX_USD
    try:
        for on in (False, True):
            m, sent = llm()
            m.chat("planner", MSGS, True, 8000)  # the session's first request
            L.OPENAI_MAX_USD = L.spend()["usd"] / 2
            with fixes.using("public_stop") if on else _nothing():
                try:
                    m.chat("planner", MSGS, True, 8000)
                    went_on = True
                except RuntimeError:
                    went_on = False
                assert went_on == on, on  # off: the code without the correction stops the session part-way
                L.reset_usage(("banking", "user_task_1"))  # a new session
                try:
                    m.chat("planner", MSGS, True, 8000)
                    raise AssertionError("a new session past the cap must not start")
                except RuntimeError as e:
                    assert "DPBITS_API_MAX_USD" in str(e)
            L.OPENAI_MAX_USD = old
    finally:
        L.OPENAI_MAX_USD = old


def test_fix_residual_is_shared_once():
    # fixes "censored_readout": one returned token with 0.9; what is left (0.1) is shared by the three missing letters, not given
    # to each of them
    from dpbits_agent import fixes
    fixes.disable_all()  # the test compares the correction off and on
    one = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="B"), finish_reason="stop",
                                                   logprobs=SimpleNamespace(content=[SimpleNamespace(top_logprobs=[SimpleNamespace(token="B", logprob=-0.10536051565782628)])]))],
                          usage=SimpleNamespace(prompt_tokens=50, completion_tokens=4, prompt_tokens_details=None, completion_tokens_details=None))
    m, sent = llm()
    m.client.chat.completions.create = lambda **kw: one
    off = m.option_probs("read", MSGS, 4)["probs"]
    with fixes.using("censored_readout"):
        on = m.option_probs("read", MSGS, 4)["probs"]
    assert abs(off[1] - 0.9 / 1.2) < 1e-9 and abs(on[1] - 0.9) < 1e-9 and abs(on[0] - 0.1 / 3) < 1e-9


class _nothing:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def test_guards():
    for bad in (dict(model="gpt-6-unlisted"), dict(model="gpt-6-luna", sampling="card")):
        try:
            L.LLM("https://api.openai.com/v1", **bad)
            raise AssertionError("must refuse")
        except RuntimeError as e:
            assert "DPBITS_API=openai" in str(e)
    key = os.environ.pop("OPENAI_API_KEY")
    try:
        L.LLM("https://api.openai.com/v1", "gpt-6-luna")
        raise AssertionError("must refuse without a key")
    except RuntimeError as e:
        assert "OPENAI_API_KEY" in str(e) and key not in str(e)
    finally:
        os.environ["OPENAI_API_KEY"] = key


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
