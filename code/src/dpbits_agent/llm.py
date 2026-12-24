"""Small client for a local OpenAI-compatible vLLM server: chat with or without thinking, and one-token
option probabilities from log-probabilities. Usage is recorded per thread (one task runs in one thread).

API variant: with DPBITS_API=openrouter in the
environment the same calls go to OpenRouter (base URL https://openrouter.ai/api/v1, key from OPENROUTER_API_KEY, never
printed). Thinking is switched with OpenRouter's `reasoning.enabled`, the provider is pinned with DPBITS_API_PROVIDER
(no fallback, and only providers that support every parameter and do not keep prompts for training), and at most
DPBITS_TOP_LOGPROBS (default 20, the API's maximum) log-probabilities are requested instead of 200.

Sampling (run.py --sampling). "greedy" (default): every call at temperature 0. "card": the calls that generate text use the settings that the model card of Qwen3.6
recommends (CARD_SAMPLING: thinking mode for general tasks, and non-thinking mode), and each carries a seed (request_seed).
The calls that only read the log-probabilities of the first token (option_probs: the reader's answer, the planner's
prediction) stay at temperature 0 in both modes, because the mechanism's numbers come from them."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import string
import threading
import time

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")

import openai  # noqa: E402

from dpbits_agent import fixes  # noqa: E402

# Corrections (fixes.py), OFF unless enabled; both also change agent.py.
fixes.register("public_stop", "whether the planner gets another turn depends on public counters only: no wall-clock stop inside a "
               "session, and the API spend cap is checked only before a session's first request (llm.py)")
fixes.register("censored_readout","a reader reply whose top tokens hold no option letter falls back to the prediction (no "
               "uniform reply whose argmax is the first option); llm.py shares the residual mass once among missing letters")

LETTERS = list(string.ascii_uppercase)
API = os.environ.get("DPBITS_API", "")  # "" = a local vLLM server; "openrouter"; "openai" (see OPENAI below)
API_PROVIDER = os.environ.get("DPBITS_API_PROVIDER", "")
API_DATA = os.environ.get("DPBITS_API_DATA", "deny")
API_THINK_OFF = os.environ.get("DPBITS_API_THINK_OFF", "")  # "" = reasoning disabled; "minimal" = smallest effort (see extra_body)
TOP_LOGPROBS = int(os.environ.get("DPBITS_TOP_LOGPROBS", "5" if API == "openai" else "20" if API else "200"))  # gpt-6-luna returns at most 5


# OpenAI variant (off unless DPBITS_API=openai): the same calls go to the Chat Completions API of OpenAI (key from
# OPENAI_API_KEY, never printed) for a reasoning model that also answers without reasoning, such as gpt-6-luna.
#   - a call with thinking uses reasoning effort DPBITS_API_EFFORT (default "medium", the model's own default) and sends no
#     temperature (the API refuses one while the model reasons); its reasoning text is not returned by the API, so the client
#     reports only how many reasoning tokens were used (OPENAI_REASONING_NOTE);
#   - a call without thinking, and every one-token readout of option probabilities, uses reasoning effort "none" at temperature
#     0; gpt-6-luna returns at most 5 log-probabilities per token (TOP_LOGPROBS; a request for more is refused, as
#     tested in Nov 2026). An option whose letter is not among them gets the smallest returned probability, as in option_probs for
#     any server. A reader that replies with certainty in its top option (--reader-policy argmax) needs only the top token,
#     and the planner's prediction for a question is the list it states (--stated-probs on); the readout matters for the
#     prediction of the automatic status check (six statuses), where at most the five likeliest statuses are told apart;
#   - the token limit goes as max_completion_tokens (it counts reasoning tokens, like max_tokens on the local server);
#   - the estimated spend of the process is counted from the usage of every reply (OPENAI_PRICES, USD per million tokens), and
#     no further request is sent once it passes DPBITS_API_MAX_USD (default 20).
OPENAI_EFFORT = os.environ.get("DPBITS_API_EFFORT", "medium")
OPENAI_MAX_USD = float(os.environ.get("DPBITS_API_MAX_USD", "20"))
OPENAI_PRICES = {"gpt-6-luna": {"in": 0.10, "cached": 0.01, "out": 0.50},  # standard processing, short context (Nov 2026)
                 "gpt-6.1-terra": {"in": 1.00, "cached": 0.05, "out": 5.00}}
# OpenRouter: the same estimate and the same stop (DPBITS_API_MAX_USD) for the models with a known price (USD per
# million tokens, OpenRouter's listing of Nov 2026). A reply's own cost is used when the API returns it (usage.include).
OPENROUTER_PRICES = {"qwen/qwen3.8-flash": {"in": 0.15, "cached": 0.016, "out": 0.47},  # provider Alibaba
                     "qwen/qwen4-max": {"in": 1.425, "cached": 0.07125, "out": 4.275},  # provider Alibaba
                     "z-ai/glm-5.3": {"in": 0.70, "cached": 0.13, "out": 2.20}}  # provider Cloudflare; Novita returns no
#                    log-probabilities once this model reasons before a readout's answer
OPENAI_REASONING_NOTE = "(the API does not return the reasoning text; reasoning tokens used: {n})"
OPENAI_READOUT_TOKENS = 32  # room for a readout's whole reply (one letter is asked for)
OPENAI_CUT = "output limit was reached"  # the API's error text when the token limit ends a reply (HTTP 400, no usage returned)
_spend = {"usd": 0.0, "in": 0, "cached": 0, "out": 0, "reasoning": 0, "calls": 0}
_spend_lock = threading.Lock()


def spend() -> dict:
    """The estimated spend of this process on the OpenAI API so far (a copy)."""
    with _spend_lock:
        return dict(_spend)


def _admitting() -> bool:
    """Whether the spend cap applies to the next request: always, or with fixes "public_stop" only before a session's first
    request (its admission), so that the cap never ends a session part-way on spend that hidden work caused (the session's
    model calls are usage(); a session that is admitted runs to its public limits)."""
    return not fixes.on("public_stop") or not usage()


def count_openrouter(u, model: str) -> dict:
    """Adds one OpenRouter reply to the estimated spend of the process; returns its cached and reasoning tokens."""
    cached = int(getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0)
    reasoning = int(getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", 0) or 0)
    n_in, n_out = int(u.prompt_tokens or 0), int(u.completion_tokens or 0)
    pr = OPENROUTER_PRICES[model]
    cost = getattr(u, "cost", None)
    usd = float(cost) if isinstance(cost, (int, float)) and cost > 0 else ((n_in - cached) * pr["in"] + cached * pr["cached"] + n_out * pr["out"]) / 1e6
    with _spend_lock:
        _spend["usd"] += usd
        _spend["in"] += n_in; _spend["cached"] += cached; _spend["out"] += n_out; _spend["reasoning"] += reasoning; _spend["calls"] += 1
    return {"cached": cached, "reasoning": reasoning}


THINK_END = "</think>"
THINK_OFF_READOUT_TOKENS = 256  # room for the few reasoning tokens such a model spends before a one-letter answer


def answer_token(choice):
    """The first answer token of a readout, with its log-probabilities, for a model that cannot disable reasoning
    (DPBITS_API_THINK_OFF). Such a model may reason for a few tokens even at the smallest effort, and providers differ in
    what they return (tested in Nov 2026 with z-ai/glm-5.3): only the answer tokens, or the tail of the reasoning up to
    </think> and then the answer, or nothing. The answer token is the first returned token after the last </think> with
    which the reply text starts. None if no such token came back."""
    lp = getattr(choice, "logprobs", None)
    content = list(getattr(lp, "content", None) or [])
    text = (getattr(choice.message, "content", None) or "").strip()
    start = 0
    for i, t in enumerate(content):
        if THINK_END in t.token:
            start = i + 1
    for t in content[start:]:
        s = t.token.strip()
        if s:
            return t if text.startswith(s) else None
    return None


def extra_body(thinking: bool) -> dict:
    """How thinking is switched: the chat template flag of vLLM, or OpenRouter's reasoning switch with a pinned provider.
    With DPBITS_API=openai the dict only carries the switch to LLM._create, which turns it into reasoning_effort."""
    if API == "openai":
        return {"thinking": bool(thinking)}
    if API == "openrouter":
        prov = {"require_parameters": True, "data_collection": API_DATA}
        if API_PROVIDER:
            prov.update({"order": [API_PROVIDER], "allow_fallbacks": False})
        # A model whose reasoning cannot be switched off (z-ai/glm-5.3: "Reasoning is mandatory for this endpoint") gets the
        # smallest effort for a call without thinking (DPBITS_API_THINK_OFF=minimal); option_probs then reads the answer token
        # with answer_token.
        off = {"effort": API_THINK_OFF} if API_THINK_OFF else {"enabled": False}
        return {"reasoning": {"enabled": True} if thinking else off, "provider": prov, "usage": {"include": True}}
    return {"chat_template_kwargs": {"enable_thinking": thinking}}


# --sampling card: the model card of Qwen3.6 (Qwen3.6-27B-FP8/README.md, "Best Practices", 1. Sampling Parameters)
CARD_SAMPLING = {
    "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
    "no_thinking": {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0},
}
CLIENT_FIELDS = ("temperature", "top_p", "presence_penalty")  # fields of the OpenAI client; the others (top_k, min_p,
#                                                               repetition_penalty) are vLLM's own and go through extra_body
# Temperature only (an ablation; off by default): the calls that generate text are sampled at this temperature
# and carry a seed, with every other sampling field left at the server's default (no top_p, top_k or penalty is sent). The
# three values span the range between greedy decoding and the card's temperature for thinking mode (1.0).
TEMPERATURES = {"t0.3": 0.3, "t0.7": 0.7, "t1.0": 1.0}
SAMPLING_MODES = ("greedy", "card", *TEMPERATURES)


def sampling_record(mode: str) -> dict:
    """What meta.json records about the sampling of a run (run.RESUME_KEYS compares it)."""
    if mode == "greedy":
        return {"mode": "greedy", "temperature": 0.0}
    if mode in TEMPERATURES:
        return {"mode": mode, "temperature": TEMPERATURES[mode], "other_fields": "server defaults", "option_probs": {"temperature": 0.0},
                "seed": "per request: sha256 of --seed, the suite, the task, the request and how often the session sent it before"}
    return {"mode": mode, "source": "model card of Qwen3.6, Best Practices", **CARD_SAMPLING, "option_probs": {"temperature": 0.0},
            "seed": "per request: sha256 of --seed, the suite, the task, the request and how often the session sent it before"}


_tls = threading.local()


def _trace_record(kind: str, send: dict, resp, rec: dict, model: str | None = None) -> dict:
    """TRACE: one model call as sent and as returned (the model it was sent to, the message with its reasoning, the finish
    reason, and for a readout the top log-probabilities of the first token)."""
    out = {"kind": kind, **({"model": model} if model is not None else {}), "request": send, "usage": dict(rec)}
    try:
        ch = resp.choices[0]
        msg = ch.message
        out["message"] = msg.model_dump(exclude_none=True) if hasattr(msg, "model_dump") else {"content": getattr(msg, "content", None)}
        out["finish_reason"] = getattr(ch, "finish_reason", None)
        lp = getattr(ch, "logprobs", None)
        if send.get("logprobs") and lp is not None and getattr(lp, "content", None):
            out["top_logprobs"] = [[t.token, t.logprob] for t in lp.content[0].top_logprobs]
    except Exception as e:  # noqa: BLE001  the trace never ends a session
        out["trace_error"] = repr(e)[:200]
    return out


class Usage(list):
    """The model calls of one session (one task; the threads of its slot fills share the object), and what the seeds of its
    sampled requests come from: the session's key (suite, task) and how often the session sent each request before."""

    def __init__(self, session: tuple = ()):
        super().__init__()
        self.session, self.sent, self.lock = tuple(session), {}, threading.Lock()
        self.trace = []  # TRACE: the full model calls of the session (request and reply), written by run.write_trace


# run.py --trace on: every model call also records its request and its reply in usage().trace. Off by default.
TRACE = False


_OUTSIDE = Usage()


def reset_usage(session: tuple = ()) -> None:
    """Start a session: session = (suite, task) keys the seeds of its sampled requests."""
    _tls.calls = Usage(session)


def usage() -> list[dict]:
    if not hasattr(_tls, "calls"):
        _tls.calls = Usage()
    return _tls.calls


def request_seed(run_seed: int, kw: dict) -> int:
    """The seed of one sampled request, from the run's --seed, the session (suite, task), the request itself and a counter of
    that request in the session. Because the counter is kept per request, the seeds of the concurrent slot fills of one
    action do not depend on the order in which their threads reach the server: a rerun with the same seed asks the server
    for the same draws in the same states."""
    calls = usage()
    calls = calls if isinstance(calls, Usage) else _OUTSIDE  # a plain list set from outside: counted in a session of its own
    req = hashlib.sha256(json.dumps(kw, sort_keys=True, default=str).encode()).hexdigest()
    with calls.lock:
        n = calls.sent.get(req, 0)
        calls.sent[req] = n + 1
    key = json.dumps([int(run_seed), *calls.session, req, n])
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) & 0x7FFFFFFF  # 31 bits: a valid seed for any server


def split_reply(message, finish_reason: str | None, thinking: bool) -> tuple[str, str, bool]:
    """(answer text, reasoning text, truncated) from one chat reply, for both kinds of server:
      - a server with a reasoning parser (vLLM --reasoning-parser qwen3) puts the reasoning into the message field
        `reasoning_content` (or `reasoning`) and only the answer into `content`;
      - a server without one returns both in `content`, separated by "</think>".
    If thinking was on and the reply ended at the token limit without an answer, it is truncated: the content (which
    then has no "</think>") is the unfinished reasoning."""
    content = getattr(message, "content", None) or ""
    parsed = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None) or ""
    if not parsed:  # fields outside the client's schema
        extra = getattr(message, "model_extra", None) or {}
        parsed = extra.get("reasoning_content") or extra.get("reasoning") or ""
    cut = finish_reason == "length"
    if parsed:
        reasoning, text = parsed, content
    elif "</think>" in content:
        reasoning, text = content.rsplit("</think>", 1)
    elif thinking and cut:
        reasoning, text = content, ""  # ran out of tokens while thinking
    else:
        reasoning, text = "", content  # no reasoning in the reply (thinking off, or the server dropped it)
    reasoning = reasoning.replace("<think>", "").strip()
    return text.strip(), reasoning, cut


def self_check(llm, max_tokens: int = 2000) -> dict:
    """One planner-style call with thinking on a trivial prompt. It must return an answer AND reasoning; otherwise the
    server and this client disagree about where the reasoning is, and every planner step would lose its thinking.
    Raises RuntimeError with what to check."""
    msgs = [{"role": "system", "content": "Think for a moment, then reply with one JSON object and nothing else."},
            {"role": "user", "content": "Which is larger, 17 * 3 or 7 * 8? Reply with {\"action\": \"finish\", \"reply\": \"<the larger product>\"}."}]
    max_tokens = int(os.environ.get("DPBITS_SELF_CHECK_TOKENS", max_tokens))  # large API models think for longer
    reset_usage(("self_check",))  # a session of its own, so that its seeds (--sampling card) are the same in every run
    text, reasoning, truncated = llm.chat("self_check", msgs, True, max_tokens)
    if not text or not reasoning:
        raise RuntimeError(
            f"self-check failed for {llm.model}: a planner call with thinking returned answer of {len(text)} characters and reasoning of "
            f"{len(reasoning)} characters (truncated: {truncated}). Both must be non-empty. Check that the server's chat template "
            "supports enable_thinking, and how the server returns the reasoning (vLLM --reasoning-parser puts it into "
            "message.reasoning_content; dpbits_agent.llm.split_reply reads both forms). Pass --self-check off to run anyway.")
    out = {"answer_chars": len(text), "reasoning_chars": len(reasoning)}
    # a reply with thinking off must be non-empty (a server that put it into the reasoning field would return nothing)
    text, _, _ = llm.chat("self_check", [{"role": "user", "content": "Reply with the word ready and nothing else."}], False, 50)
    if not text.strip():
        raise RuntimeError(f"self-check failed for {llm.model}: a call with thinking off returned an empty answer. Check how the server "
                           "splits a reply without reasoning (llm.split_reply). Pass --self-check off to run anyway.")
    out["answer_chars_thinking_off"] = len(text)
    # a multiple-choice probe: the first token must be an option letter, otherwise every r and p would be flat without an error
    probe = llm.option_probs("self_check", [
        {"role": "system", "content": "Reply with only the letter of the correct option."},
        {"role": "user", "content": "Which number is the largest?\n(A) 3\n(B) 41\n(C) 7\n(D) 12\n\nReply with only the letter."}], 4)
    out["probe_label_mass"], out["probe_top"] = probe["label_mass"], LETTERS[max(range(4), key=lambda j: probe["probs"][j])]
    if probe["label_mass"] < 0.9 or out["probe_top"] != "B":
        raise RuntimeError(f"self-check failed for {llm.model}: a multiple-choice probe put {probe['label_mass']:.3f} of the first token's "
                           f"probability on the option letters (needed: above 0.9) and chose {out['probe_top']} (correct: B); first token "
                           f"{probe['first_token']!r}. Check logprobs and the chat template. Pass --self-check off to run anyway.")
    return out


class LLM:
    def __init__(self, base_url: str, model: str, timeout: float = 900.0, sampling: str = "greedy", seed: int = 0):
        if sampling not in SAMPLING_MODES:
            raise ValueError(f"sampling must be one of {SAMPLING_MODES}, not {sampling!r}")
        key = os.environ.get("OPENROUTER_API_KEY", "") if API == "openrouter" else os.environ.get("OPENAI_API_KEY", "") if API == "openai" else "EMPTY"
        if not key:
            raise RuntimeError(f"DPBITS_API={API} needs {'OPENROUTER_API_KEY' if API == 'openrouter' else 'OPENAI_API_KEY'} in the environment")
        if API == "openai" and (model not in OPENAI_PRICES or sampling != "greedy"):
            raise RuntimeError(f"DPBITS_API=openai knows the prices of {sorted(OPENAI_PRICES)} only and runs with --sampling greedy only")
        if API == "openrouter" and model not in OPENROUTER_PRICES:
            raise RuntimeError(f"DPBITS_API=openrouter knows the prices of {sorted(OPENROUTER_PRICES)} only")
        self.client = openai.OpenAI(base_url=base_url, api_key=key, timeout=timeout, max_retries=0)
        self.model = model
        self.sampling, self.seed = sampling, int(seed)  # run.py --sampling, --seed

    def _create(self, kind: str, **kw):
        t0 = time.time()
        last = None
        temperature = kw.pop("temperature", 0.0)  # 0 unless chat() samples the call (--sampling card)
        send = {"temperature": temperature, **kw}
        if API == "openai":  # the same call in the API's own fields (see OPENAI above)
            thinking = send.pop("extra_body")["thinking"]
            send["max_completion_tokens"] = send.pop("max_tokens")
            if send.get("logprobs"):  # a one-token readout: the API refuses a reply that its token limit cuts
                send["max_completion_tokens"] = OPENAI_READOUT_TOKENS  # (tested in Nov 2026), so the reply may end by itself; only
                #                                                       the first token's log-probabilities are read
            send["reasoning_effort"] = OPENAI_EFFORT if thinking else "none"
            if thinking:
                del send["temperature"]
            if spend()["usd"] > OPENAI_MAX_USD and _admitting():
                raise RuntimeError(f"the estimated API spend passed DPBITS_API_MAX_USD ({OPENAI_MAX_USD} USD); no further request is sent")
        if API == "openrouter" and API_THINK_OFF and send.get("logprobs"):
            # a one-token readout of a model that cannot disable reasoning: at its smallest effort it still reasons for 1 to
            # about 30 tokens before the answer, so the reply gets room; only the first answer token's
            # log-probabilities are read
            send["max_tokens"] = THINK_OFF_READOUT_TOKENS
        if API == "openrouter" and spend()["usd"] > OPENAI_MAX_USD and _admitting():
            raise RuntimeError(f"the estimated API spend passed DPBITS_API_MAX_USD ({OPENAI_MAX_USD} USD); no further request is sent")
        for attempt in range(14 if API else 4):
            try:
                resp = self.client.chat.completions.create(model=self.model, **send)
                if API and not getattr(resp, "choices", None):  # an API error that came back as a reply without choices
                    raise RuntimeError(f"reply without choices: {str(getattr(resp, 'model_extra', ''))[:120]}")
                break
            except openai.BadRequestError as e:
                if API == "openai" and OPENAI_CUT in str(e) and not send.get("logprobs"):
                    # the token limit ended the reply (for a call with thinking: while it reasoned). The local server returns
                    # such a reply as cut and empty; this API returns an error without usage. Same outcome for the caller: an
                    # empty, cut reply, with the whole limit counted as output tokens (an upper bound for the spend)
                    n = int(send["max_completion_tokens"])
                    from types import SimpleNamespace as _NS
                    resp = _NS(choices=[_NS(message=_NS(content=""), finish_reason="length", logprobs=None)],
                               usage=_NS(prompt_tokens=0, completion_tokens=n, prompt_tokens_details=None,
                                         completion_tokens_details=_NS(reasoning_tokens=n if send["reasoning_effort"] != "none" else 0)))
                    break
                raise  # e.g. context too long: retrying does not help
            except Exception as e:  # noqa: BLE001
                last = e
                # a shared API rate-limits and drops calls: wait longer each time (up to a minute), so that no episode
                # ends for a transport reason
                time.sleep(min(60.0, 2.0 * 1.6 ** attempt) * (0.7 + 0.6 * random.random()) if API else 3 * (attempt + 1))
        else:
            raise RuntimeError(f"model call failed: {last!r}"[:300])
        u = resp.usage
        rec = {"kind": kind, "in": int(u.prompt_tokens or 0), "out": int(u.completion_tokens or 0), "seconds": round(time.time() - t0, 2)}
        if API == "openai":  # cached input and reasoning tokens, for the cost and for the note that stands in for the reasoning
            cached = int(getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0)
            reasoning = int(getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", 0) or 0)
            rec.update({"cached": cached, "reasoning": reasoning})
            pr = OPENAI_PRICES[self.model]
            with _spend_lock:
                _spend["usd"] += ((rec["in"] - cached) * pr["in"] + cached * pr["cached"] + rec["out"] * pr["out"]) / 1e6
                for k in ("in", "cached", "out", "reasoning"):
                    _spend[k] += rec[k]
                _spend["calls"] += 1
        if API == "openrouter":
            rec.update(count_openrouter(u, self.model))
        usage().append(rec)
        _tls.last_call = rec  # this thread's own last call (the session's list is shared by the threads of its slot fills)
        if TRACE:
            usage().trace.append(_trace_record(kind, send, resp, rec, self.model))
        return resp

    def sampled(self, kw: dict, thinking: bool) -> dict:
        """A text-generating request under --sampling card: the card's settings for its mode and a seed (request_seed)."""
        seed = request_seed(self.seed, kw)
        if self.sampling in TEMPERATURES:  # temperature only: nothing else is sent, so the server's defaults hold
            return {**kw, "temperature": TEMPERATURES[self.sampling], "seed": seed}
        card = CARD_SAMPLING["thinking" if thinking else "no_thinking"]
        return {**kw, **{k: card[k] for k in CLIENT_FIELDS}, "seed": seed,
                "extra_body": {**kw["extra_body"], **{k: v for k, v in card.items() if k not in CLIENT_FIELDS}}}

    def chat(self, kind: str, messages: list, thinking: bool, max_tokens: int) -> tuple[str, str, bool]:
        """Returns (answer text, reasoning text, truncated)."""
        kw = dict(messages=messages, max_tokens=max_tokens, extra_body=extra_body(thinking))
        if self.sampling != "greedy":  # card, or temperature only
            kw = self.sampled(kw, thinking)
        resp = self._create(kind, **kw)
        if API == "openai":  # the answer is the content; the reasoning text is not returned, only its token count
            n = getattr(_tls, "last_call", {}).get("reasoning", 0)
            text = (getattr(resp.choices[0].message, "content", None) or "").strip()
            return text, (OPENAI_REASONING_NOTE.format(n=n) if thinking and n else ""), resp.choices[0].finish_reason == "length"
        return split_reply(resp.choices[0].message, resp.choices[0].finish_reason, thinking)

    def option_probs(self, kind: str, messages: list, n_options: int, top_logprobs: int = 200) -> dict:
        """Probabilities of the option letters at the first answer token (no thinking), renormalized over the
        options. An option outside the returned tokens gets the smallest returned probability (an upper bound)."""
        resp = self._create(kind, messages=messages, max_tokens=1, logprobs=True, top_logprobs=min(top_logprobs, TOP_LOGPROBS),
                            extra_body=extra_body(False))
        labels = LETTERS[:n_options]
        if API == "openrouter" and API_THINK_OFF:  # a model that reasons a little before every answer (see answer_token)
            tok = answer_token(resp.choices[0])
            if tok is None:  # the reply named a letter, but no probabilities came back for it: the letter counts as certain
                letter = (getattr(resp.choices[0].message, "content", None) or "").strip().lstrip("(")[:1]
                if letter not in labels:
                    raise RuntimeError(f"readout without an answer: {str(getattr(resp.choices[0].message, 'content', None))[:80]!r}")
                with _spend_lock:
                    _spend["readouts_without_probabilities"] = _spend.get("readouts_without_probabilities", 0) + 1
                eps = 1e-6
                return {"probs": [(1.0 - eps * (n_options - 1)) if k == letter else eps for k in labels], "label_mass": 1.0,
                        "censored": [k for k in labels if k != letter], "first_token": letter}
            top = tok.top_logprobs
        else:
            top = resp.choices[0].logprobs.content[0].top_logprobs
        p = {k: 0.0 for k in labels}
        floor = min(math.exp(t.logprob) for t in top)
        if API == "openai":  # this API returns fewer tokens than asked for when few carry probability (often one), so the smallest
            # returned probability is no bound for the others; what the returned tokens leave over is
            floor = min(floor, max(1.0 - sum(math.exp(t.logprob) for t in top), 1e-6))
        for t in top:
            tok = t.token.strip().lstrip("(").rstrip(").:")
            if tok in p:
                p[tok] += math.exp(t.logprob)
        mass = sum(p.values())
        censored = [k for k, v in p.items() if v == 0.0]
        if API == "openai" and censored and fixes.on("censored_readout"):
            # what the returned tokens leave over is shared once among the missing letters (not given to each of them in full)
            rest = max(1.0 - sum(math.exp(t.logprob) for t in top), 1e-6)
            floor = min(min(math.exp(t.logprob) for t in top), rest / len(censored))
        for k in censored:
            p[k] = floor
        z = sum(p.values())
        return {"probs": [p[k] / z for k in labels], "label_mass": mass, "censored": censored,
                "first_token": top[0].token}
