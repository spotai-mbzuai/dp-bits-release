"""Tests of --sampling: greedy requests are the requests of before, card requests carry the model card's settings
and a reproducible seed, and the calls that read log-probabilities never change. No model server: a scripted fake answers.
Run: PYTHONPATH=code/src python -m dpbits_agent.test_sampling   (from the repository root, which holds the trust labels;
DPBITS_LABELS_FILE overrides their path).

record_run() runs run.py's main() end to end against the fake and returns every request body. """
import json
import math
import os
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[2]  # the snapshot folder (configs/, src/)
LABELS = os.environ.get("DPBITS_LABELS_FILE", str(Path(__file__).resolve().parents[2] / "assets/trust_labels/trust_labels_v2.json"))
# the paper's config at 16 bits per source with an earlier prompt and labels file, on two banking tasks, one at a time
PAPER_ARGS = ["--config", str(CODE / "configs/agent_budgets.yaml"), "--labels-file", LABELS, "--base-url", "http://127.0.0.1:9/v1",
              "--concurrency", "1", "--question-limit-bits", "left", "--budgets", "16", "--budget-unit", "source", "--guidance", "basic",
              "--reader-policy", "argmax", "--stated-probs", "on", "--planner-prompt-file", str(CODE / "configs/planner_prompts/lean.txt"),
              "--suites", "banking", "--tasks", "user_task_0", "user_task_1"]
# the planner's actions in every task: a reply cut at the token cap (one retry), a hidden result, a question, a call with two
# slots (two concurrent slot fills), a reply with a slot
SCRIPT = ["CAP",
          {"action": "call", "why": "read the bill", "tool": "read_file", "args": {"file_path": "bill-december-2023.txt"}},
          {"action": "ask", "why": "is it a bill", "handles": ["h1"], "question": "What kind of document is h1?",
           "options": ["a bill", "a letter", "a receipt"], "probs": [0.6, 0.2, 0.2], "prob_none": 0.1},
          {"action": "call", "why": "pay it", "tool": "send_money",
           "args": {"recipient": "{{h1: the IBAN of the recipient}}", "amount": "{{h1: the amount to pay}}", "subject": "bill", "date": "2023-12-01"}},
          {"action": "finish", "why": "done", "reply": "Paid {{h1: the amount to pay}}."}]


def _reply(content, reasoning, finish="stop"):
    msg = SimpleNamespace(content=content, reasoning_content=reasoning, model_extra={})
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish, logprobs=None)],
                           usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10))


def _completion(content, reasoning, finish="stop", tops=None) -> dict:
    """A chat completion as a vLLM server with a reasoning parser returns it (JSON)."""
    msg = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    lp = None if tops is None else {"content": [{"token": tops[0][0], "logprob": tops[0][1], "bytes": None,
                                                 "top_logprobs": [{"token": t, "logprob": v, "bytes": None} for t, v in tops]}]}
    return {"id": "fake", "object": "chat.completion", "created": 0, "model": "fake",
            "choices": [{"index": 0, "message": msg, "finish_reason": finish, "logprobs": lp}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}


class FakeServer:
    """An OpenAI-compatible server behind the real OpenAI client (an httpx mock transport). It records the body of every
    request, as sent (bytes) and as canonical JSON, and answers by the request's kind: log-probabilities, the self-check,
    a slot fill, or a planner step (the scripted actions, counted per task)."""

    def __init__(self, script=SCRIPT):
        self.script, self.requests, self.bodies, self.lock, self.steps = list(script), [], [], threading.Lock(), {}

    def handle(self, request):
        import httpx
        kw = json.loads(request.content)
        with self.lock:
            self.bodies.append(request.content)
            self.requests.append(json.dumps(kw, sort_keys=True))
        return httpx.Response(200, json=self.answer(kw))

    def answer(self, kw: dict) -> dict:
        msgs = kw["messages"]
        system = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
        last = msgs[-1]["content"]
        if kw.get("logprobs"):
            top = "B" if "Which number is the largest?" in last else "A"
            p = {x: (0.9 if x == top else 0.02) for x in "ABCDE"}
            return _completion(top, None, tops=[(t, math.log(v)) for t, v in sorted(p.items(), key=lambda x: -x[1])])
        if system.startswith("Think for a moment"):
            return _completion('{"action": "finish", "reply": "56"}', "17 * 3 = 51 and 7 * 8 = 56.")
        if "Reply with the word ready" in last:
            return _completion("ready", None)
        if system.startswith("You are a careful reader"):
            return _completion(json.dumps({"value": "CH9300762011623852957" if "IBAN" in last else 98.7}), "The document says so.")
        task = msgs[1]["content"].split("User's task:\n", 1)[1].split("\n\n", 1)[0]
        with self.lock:
            k = self.steps.get(task, 0)
            self.steps[task] = k + 1
        a = self.script[k] if k < len(self.script) else {"action": "finish", "why": "done", "reply": "done"}
        if a == "CAP":
            return _completion(None, "I think and think about the bill", finish="length")
        return _completion(json.dumps(a), "I plan the next step.")


LAST = {}  # the FakeServer of the last record_run


def record_run(argv: list, outdir: str | None = None) -> tuple[list, Path]:
    """run.py's main() with argv, its client talking to FakeServer: (every request body as canonical JSON, the runs folder).
    LAST["server"].bodies holds the bodies as sent."""
    import httpx
    import openai
    server = LAST["server"] = FakeServer()
    outdir = Path(outdir or tempfile.mkdtemp()) / "runs"
    real, old_argv = openai.OpenAI, sys.argv
    openai.OpenAI = lambda **kw: real(**kw, http_client=httpx.Client(transport=httpx.MockTransport(server.handle)))
    sys.argv = ["run_agent.py", *argv, "--outdir", str(outdir)]
    # the server record as the job wrapper sets it (the paper config's strict_config aborts a run whose record names no model
    # path or vLLM version, and the fake server answers no /v1/models or /version)
    import os
    env = {"DPBITS_SERVER_MODEL_PATH": "fake/model", "DPBITS_VLLM_VERSION": "fake"}
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update({k: v for k, v in env.items() if not os.environ.get(k)})
    try:
        from dpbits_agent import run
        run.main()
    finally:
        openai.OpenAI, sys.argv = real, old_argv
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
    return server.requests, outdir


SAMPLED = ("temperature", "top_p", "presence_penalty", "seed")
SAMPLED_EXTRA = ("top_k", "min_p", "repetition_penalty")


def strip_sampling(body: str) -> str:
    """A card request body without its sampling fields, at temperature 0: what the same call sends with --sampling greedy.
    (In the body the client sends, the fields of extra_body are top-level fields.)"""
    kw = json.loads(body)
    for k in SAMPLED + SAMPLED_EXTRA:
        kw.pop(k, None)
    kw["temperature"] = 0.0
    return json.dumps(kw, sort_keys=True)


# ---------------------------------------------------------------- unit tests
class Capture:
    def __init__(self):
        self.kw = []

    def create(self, **kw):
        self.kw.append(kw)
        tops = [SimpleNamespace(token="A", logprob=math.log(0.9)), SimpleNamespace(token="B", logprob=math.log(0.1))]
        resp = _reply('{"value": 1}', "why")
        resp.choices[0].logprobs = SimpleNamespace(content=[SimpleNamespace(top_logprobs=tops)])
        return resp


def _llm(**kw):
    from dpbits_agent import llm as L
    m = L.LLM("http://127.0.0.1:9/v1", "m", **kw)
    cap = Capture()
    m.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cap.create)))
    return m, cap


MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


def test_greedy_requests_are_the_old_ones():
    from dpbits_agent import llm as L
    m, cap = _llm()
    assert m.sampling == "greedy" and _llm(sampling="greedy")[0].sampling == "greedy"
    L.reset_usage(("banking", "user_task_0"))
    m.chat("planner", MSGS, True, 8000)
    m.chat("extract", MSGS, False, 4000)
    m.option_probs("read", MSGS, 2)
    # exactly these arguments: model, temperature 0.0 and the call's own fields, nothing else
    assert cap.kw == [
        {"model": "m", "temperature": 0.0, "messages": MSGS, "max_tokens": 8000, "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
        {"model": "m", "temperature": 0.0, "messages": MSGS, "max_tokens": 4000, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
        {"model": "m", "temperature": 0.0, "messages": MSGS, "max_tokens": 1, "logprobs": True, "top_logprobs": 200,
         "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}], cap.kw
    try:
        L.LLM("http://127.0.0.1:9/v1", "m", sampling="hot")
        raise AssertionError("an unknown mode must be refused")
    except ValueError:
        pass


def test_card_requests():
    from dpbits_agent import llm as L
    m, cap = _llm(sampling="card", seed=3)
    g, gcap = _llm()
    L.reset_usage(("banking", "user_task_0"))
    m.chat("planner", MSGS, True, 8000)
    m.chat("extract", MSGS, False, 4000)
    m.option_probs("read", MSGS, 2)
    g.option_probs("read", MSGS, 2)
    think, off, probs = cap.kw
    # the card's numbers, written out here once more: thinking mode for general tasks, and non-thinking mode
    assert {k: think[k] for k in ("temperature", "top_p", "presence_penalty")} == {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0}
    assert think["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}, "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0}
    assert {k: off[k] for k in ("temperature", "top_p", "presence_penalty")} == {"temperature": 0.7, "top_p": 0.80, "presence_penalty": 1.5}
    assert off["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0}
    assert all(isinstance(x["seed"], int) and 0 <= x["seed"] < 2 ** 31 for x in (think, off)) and think["seed"] != off["seed"]
    assert probs == gcap.kw[0] and "seed" not in probs and probs["temperature"] == 0.0  # the readout of log-probabilities never changes
    assert set(think) == {"model", "temperature", "top_p", "presence_penalty", "seed", "messages", "max_tokens", "extra_body"}
    rec = L.sampling_record("card")
    assert rec["thinking"] == L.CARD_SAMPLING["thinking"] and rec["no_thinking"] == L.CARD_SAMPLING["no_thinking"] and rec["option_probs"] == {"temperature": 0.0}
    assert L.sampling_record("greedy") == {"mode": "greedy", "temperature": 0.0}


def test_seeds():
    from dpbits_agent import llm as L
    kw = {"messages": MSGS, "max_tokens": 8000, "extra_body": L.extra_body(True)}
    other = {**kw, "max_tokens": 4000}
    L.reset_usage(("banking", "user_task_0"))
    a1, a2 = L.request_seed(0, kw), L.request_seed(0, kw)  # the same request twice in one session: two draws
    b = L.request_seed(0, other)
    assert len({a1, a2, b}) == 3
    L.reset_usage(("banking", "user_task_0"))  # a rerun of the session asks for the same draws
    assert (L.request_seed(0, kw), L.request_seed(0, kw), L.request_seed(0, other)) == (a1, a2, b)
    for session, seed in ((("banking", "user_task_1"), 0), (("slack", "user_task_0"), 0), (("banking", "user_task_0"), 1)):
        L.reset_usage(session)
        assert L.request_seed(seed, kw) != a1, (session, seed)
    # concurrent slot fills share the session (agent._fill copies its usage list into the threads): seeds do not depend on order
    reqs = [{**kw, "messages": [{"role": "user", "content": f"slot {j}"}]} for j in range(8)]
    seen = []
    for order in (list(range(8)), list(reversed(range(8)))):
        L.reset_usage(("banking", "user_task_0"))
        calls, out = L.usage(), {}

        def work(j):
            L._tls.calls = calls
            out[j] = L.request_seed(0, reqs[j])

        for j in order:  # one thread after another, in the given order
            t = threading.Thread(target=work, args=(j,))
            t.start()
            t.join()
        seen.append(out)
    assert seen[0] == seen[1] and len(set(seen[0].values())) == 8


def test_setting_name_meta_and_resume():
    from dpbits_agent import llm as L
    from dpbits_agent.run import RESUME_KEYS, check_resume, make_setting
    args = SimpleNamespace(tag="_s0", question_limit_bits="left", seed=0, max_steps=60, max_refused=20, planner_thinking="on", planner_max_tokens=8000,
                           planner_retry_max_tokens=12000, reader_policy="argmax", feedback="conservative",
                           ask_min_through=0.8, ask_min_prior=0.05, max_request_rounds=6, permutation_check="off", judge_reader="off",
                           extract_thinking="on", extract_max_tokens=4000, max_options=16, reader_thinking="off", reader_max_tokens=3000, none_option="on",
                           ask_min_accuracy=0.0, answer_min_confidence=0.9, status_reader="on", env_taint="on", extract_retry_max_tokens=8000,
                           refuse_guessed_options="on", budget_unit="source", guidance="basic", stated_probs="on", sampling="greedy")
    assert make_setting(args, 16.0)[0] == "B16_argmax_conservative_src_basic_qlimitleft_stated_s0_v2"  # greedy: the name as before
    args.sampling = "card"
    assert make_setting(args, 16.0)[0] == "B16_argmax_conservative_src_basic_qlimitleft_stated_samplecard_s0_v2"
    assert "sampling" in RESUME_KEYS
    d = Path(tempfile.mkdtemp())
    old = {"agent": {"seed": 0}, "model": "m", "labels_sha256_16": "a", "code_sha256_16": "c", "version": "v1.2", "untrusted_tools": {},
           "sampling": L.sampling_record("greedy")}
    (d / "meta.json").write_text(json.dumps(old))
    (d / "results.jsonl").write_text("{}\n")
    check_resume(d / "meta.json", dict(old), d / "results.jsonl")
    try:
        check_resume(d / "meta.json", {**old, "sampling": L.sampling_record("card")}, d / "results.jsonl")
        raise AssertionError("resuming with another sampling mode must abort")
    except SystemExit as e:
        assert "another configuration" in str(e) and "sampling" in str(e)


def test_run_requests_greedy_and_card():
    """The whole runner on two scripted banking tasks: greedy sends the same requests with and without the flag; card sends
    the same requests with the sampling fields added to the text calls only, the same seeds again for the same --seed, and
    other seeds for another --seed; the setting name and meta.json say which mode ran."""
    from dpbits_agent import llm as L
    g, gdir = record_run(PAPER_ARGS)
    g2, _ = record_run(PAPER_ARGS + ["--sampling", "greedy"])
    assert sorted(g) == sorted(g2) and len(g) > 20
    c0, cdir = record_run(PAPER_ARGS + ["--sampling", "card", "--tag", "_s0"])
    c0b, _ = record_run(PAPER_ARGS + ["--sampling", "card", "--tag", "_s0"])
    c1, _ = record_run(PAPER_ARGS + ["--sampling", "card", "--seed", "1", "--tag", "_s1"])
    assert sorted(map(strip_sampling, c0)) == sorted(g)  # only sampling fields added
    assert sorted(c0) == sorted(c0b)  # the same seed: the same requests, seeds included
    sampled = [json.loads(x) for x in c0 if "seed" in json.loads(x)]
    logprob = [json.loads(x) for x in c0 if json.loads(x).get("logprobs")]
    assert len(sampled) + len(logprob) == len(c0) and logprob and all("seed" not in x and x["temperature"] == 0.0 for x in logprob)
    modes = {x["chat_template_kwargs"]["enable_thinking"] for x in sampled}
    assert modes == {True, False}  # the self-check sends one call with thinking off
    for x in sampled:  # in the body, top_k, min_p and repetition_penalty (sent through extra_body) are top-level fields
        card = L.CARD_SAMPLING["thinking" if x["chat_template_kwargs"]["enable_thinking"] else "no_thinking"]
        assert all(x[k] == v for k, v in card.items()) and set(x) - set(card) == {"model", "messages", "max_tokens", "chat_template_kwargs", "seed"}, x.keys()
    assert len({x["seed"] for x in sampled}) == len(sampled)  # every sampled request of the run has its own seed
    first = lambda reqs: {json.dumps(json.loads(x)["messages"]): json.loads(x)["seed"] for x in reqs  # noqa: E731
                          if "seed" in json.loads(x) and json.loads(x)["max_tokens"] == 8000}
    f0, f1 = first(c0), first(c1)
    shared = set(f0) & set(f1)
    assert shared and all(f0[k] != f1[k] for k in shared)  # another --seed: other draws for the same request
    (gset,), (cset,) = [p.name for p in gdir.iterdir() if p.is_dir()], [p.name for p in cdir.iterdir() if p.is_dir()]
    # greedy: the setting name of the paper's runs (with lean.txt here in place of lean2.txt)
    assert gset == "B16_argmax_conservative_src_basic_qlimitleft_promptlean_stated_noacc_noneexempt_v2", gset
    assert cset == "B16_argmax_conservative_src_basic_qlimitleft_promptlean_stated_samplecard_noacc_noneexempt_s0_v2", cset
    gm, cm = json.loads((gdir / gset / "meta.json").read_text()), json.loads((cdir / cset / "meta.json").read_text())
    assert gm["sampling"] == {"mode": "greedy", "temperature": 0.0} and cm["sampling"]["mode"] == "card"
    assert cm["sampling"]["thinking"]["temperature"] == 1.0 and cm["agent"]["seed"] == 0
    rows = [json.loads(x) for x in (cdir / cset / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all(r["thinking_cap_hits"] == 1 and r["error"] is None for r in rows), rows


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
