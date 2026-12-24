"""Tests of the temperature-only sampling modes (llm.TEMPERATURES; run.py --sampling t0.3 | t0.7 | t1.0), no model server.
Run: PYTHONPATH=code/src python -m dpbits_agent.test_temperature"""
from types import SimpleNamespace

from dpbits_agent import llm as L


class Capture:
    """Stands in for the OpenAI client: records every request body."""

    def __init__(self):
        self.sent = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.sent.append(kw)
        if kw.get("logprobs"):
            top = [SimpleNamespace(token="A", logprob=-0.1), SimpleNamespace(token="B", logprob=-2.4)]
            msg, lp = SimpleNamespace(content="A"), SimpleNamespace(content=[SimpleNamespace(top_logprobs=top)])
        else:
            msg, lp = SimpleNamespace(content="<think>x</think>ok", reasoning_content=None, reasoning=None, model_extra={}), None
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop", logprobs=lp)],
                               usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2))


def llm(mode, seed=0):
    m = L.LLM("http://127.0.0.1:1/v1", "fake", sampling=mode, seed=seed)
    m.client = Capture()
    L.reset_usage(("banking", "user_task_0"))
    return m, m.client.sent


MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


def test_modes_and_record():
    assert L.SAMPLING_MODES == ("greedy", "card", "t0.3", "t0.7", "t1.0") and L.TEMPERATURES == {"t0.3": 0.3, "t0.7": 0.7, "t1.0": 1.0}
    assert L.sampling_record("greedy") == {"mode": "greedy", "temperature": 0.0}
    rec = L.sampling_record("t0.7")
    assert rec["mode"] == "t0.7" and rec["temperature"] == 0.7 and rec["option_probs"] == {"temperature": 0.0} and "top_p" not in rec
    assert L.sampling_record("card")["mode"] == "card" and "thinking" in L.sampling_record("card")


def test_greedy_is_unchanged_and_temperature_only_adds_two_fields():
    g, gs = llm("greedy")
    g.chat("planner", MSGS, True, 100)
    assert gs[0]["temperature"] == 0.0 and "seed" not in gs[0] and "top_p" not in gs[0]
    for mode, t in L.TEMPERATURES.items():
        m, sent = llm(mode, seed=3)
        m.chat("planner", MSGS, True, 100)
        m.chat("extract", MSGS, False, 100)
        for body, thinking in zip(sent, (True, False)):
            assert body["temperature"] == t and isinstance(body["seed"], int)
            assert set(body) - set(gs[0]) == {"seed"}, set(body) - set(gs[0])  # nothing but the seed is added
            assert body["extra_body"] == L.extra_body(thinking)  # no top_k, min_p or penalty: the server's defaults
            assert {k: v for k, v in body.items() if k not in ("temperature", "seed", "extra_body")} == {k: v for k, v in gs[0].items() if k not in ("temperature", "extra_body")}


def test_readouts_stay_at_temperature_zero_and_seeds_differ_by_run_seed():
    m, sent = llm("t1.0", seed=1)
    m.option_probs("read", MSGS, 2)
    assert sent[0]["temperature"] == 0.0 and "seed" not in sent[0] and sent[0]["max_tokens"] == 1
    seeds = []
    for run_seed in (1, 2):
        m, sent = llm("t1.0", seed=run_seed)
        m.chat("planner", MSGS, True, 100)
        m.chat("planner", MSGS, True, 100)  # the same request a second time in the session: another seed
        seeds.append([b["seed"] for b in sent])
    assert seeds[0][0] != seeds[0][1] and seeds[0] != seeds[1]
    again, sent = llm("t1.0", seed=1)
    again.chat("planner", MSGS, True, 100)
    assert sent[0]["seed"] == seeds[0][0]  # the same run seed asks for the same draw


def test_setting_name():
    from dpbits_agent.run import make_setting
    base = dict(tag="_q38", question_limit_bits="left", seed=0, max_steps=60, max_refused=20, planner_thinking="on", planner_max_tokens=8000,
                planner_retry_max_tokens=12000, reader_policy="argmax", feedback="conservative", ask_min_through=0.8, ask_min_prior=0.05,
                max_request_rounds=6, permutation_check="off", judge_reader="off", extract_thinking="on", extract_max_tokens=4000, max_options=16,
                reader_thinking="off", reader_max_tokens=3000, none_option="on", ask_min_accuracy=0.0, answer_min_confidence=0.9,
                status_reader="on", env_taint="on", extract_retry_max_tokens=8000, refuse_guessed_options="on", budget_unit="source", guidance="basic")
    assert make_setting(SimpleNamespace(**base), 32.0)[0] == "B32_argmax_conservative_src_basic_qlimitleft_q38_v2"
    assert make_setting(SimpleNamespace(**{**base, "sampling": "t0.7"}), 32.0)[0] == "B32_argmax_conservative_src_basic_qlimitleft_samplet0.7_q38_v2"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
