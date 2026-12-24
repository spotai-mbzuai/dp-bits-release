"""Ask a model for its probability of each option of a multiple-choice question (one forward pass each).

The model replies with a single letter. We read the probabilities of the option letters from the
log-probabilities of that first token and renormalize over the options. With thinking=True the model
first reasons, and we read the same probabilities at the answer position after the reasoning (below).
With thinking="stated" the model reasons and then writes its probabilities, as the DP-Bits agent's
planner does (below); the config key `thinking` selects the mode, default false.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time

from openai import AsyncOpenAI


async def _one(client, sem, model, messages, labels, top_logprobs, thinking):
    async with sem:
        for attempt in range(4):
            try:
                r = await client.chat.completions.create(
                    model=model, messages=messages, max_tokens=1, temperature=0.0,
                    logprobs=True, top_logprobs=top_logprobs,
                    extra_body={"chat_template_kwargs": {"enable_thinking": thinking}},
                )
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 3:
                    return {"error": repr(e)[:300]}
                await asyncio.sleep(2 * (attempt + 1))
    top = r.choices[0].logprobs.content[0].top_logprobs
    p = {k: 0.0 for k in labels}
    floor = min(math.exp(t.logprob) for t in top)
    for t in top:
        tok = t.token.strip().lstrip("(").rstrip(").")
        if tok in p:
            p[tok] += math.exp(t.logprob)
    mass = sum(p.values())
    # An option outside the returned tokens has at most the smallest returned probability.
    censored = [k for k, v in p.items() if v == 0.0]
    for k in censored:
        p[k] = floor
    z = sum(p.values())
    return {"r": {k: v / z for k, v in p.items()}, "label_mass": mass, "censored": censored,
            "first_token": top[0].token}


# ---------------------------------------------------------------------------------------------------
# Reason first, then answer (thinking=True). Two calls per question:
#   1. chat call with enable_thinking=True (the Qwen3.6 template opens "<think>\n" itself), temperature
#      0, at most THINK_BUDGET tokens, stopped at the end-of-thinking token. It returns the token ids of
#      the prompt and of the reasoning (vLLM's return_token_ids).
#   2. completions call on those exact ids + "</think>\n\n", max_tokens=1 with log-probabilities: the
#      answer position, read exactly as in the no-thinking path (whose template ends "</think>\n\n").
# If the reasoning hits the budget (or ends without closing the think block), call 2 first inserts
# the stop-thinking sentence that the Qwen3 technical report uses for thinking budgets, then closes the block,
# so the answer is forced from the reasoning so far ("forced": true in the result).
# ---------------------------------------------------------------------------------------------------
THINK_BUDGET = 512
_THINK_END = "</think>"
_FORCE_TEXT = ("\n\nConsidering the limited time by the user, I have to give the solution based on "
               "the thinking directly now.\n")


async def _tokenize(client, model, text):
    import httpx
    url = str(client.base_url).rstrip("/").removesuffix("/v1") + "/tokenize"
    async with httpx.AsyncClient(timeout=60) as h:
        r = await h.post(url, json={"model": model, "prompt": text, "add_special_tokens": False})
        r.raise_for_status()
        return r.json()["tokens"]


async def _retry(fn):
    for attempt in range(4):
        try:
            return await fn()
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                raise
            await asyncio.sleep(2 * (attempt + 1))


def _option_probs(top: dict[str, float], labels):
    """top: decoded token -> logprob at the answer position. Same rule as the no-thinking path."""
    p = {k: 0.0 for k in labels}
    floor = min(math.exp(v) for v in top.values())
    for tok, lp in top.items():
        t = tok.strip().lstrip("(").rstrip(").")
        if t in p:
            p[t] += math.exp(lp)
    mass = sum(p.values())
    censored = [k for k, v in p.items() if v == 0.0]
    for k in censored:
        p[k] = floor
    z = sum(p.values())
    return {"r": {k: v / z for k, v in p.items()}, "label_mass": mass, "censored": censored,
            "first_token": max(top, key=top.get)}


async def _one_think(client, sem, model, messages, labels, top_logprobs, ids, budget, keep_reasoning=False):
    async with sem:
        try:
            r1 = await _retry(lambda: client.chat.completions.create(
                model=model, messages=messages, max_tokens=budget, temperature=0.0,
                extra_body={"chat_template_kwargs": {"enable_thinking": True}, "return_token_ids": True,
                            "stop_token_ids": [ids["end"]]}))
            ch = r1.choices[0]
            prompt_ids = list(r1.model_extra["prompt_token_ids"])
            gen = list(ch.model_extra["token_ids"])
            closed = bool(gen) and gen[-1] == ids["end"]
            if closed:
                gen = gen[:-1]
            else:  # budget reached, or an end-of-turn token inside the reasoning
                while gen and gen[-1] in ids["eos"]:
                    gen = gen[:-1]
            n_reason = len(gen)
            tail = ids["close"] if closed else ids["force"] + ids["close"]
            r2 = await _retry(lambda: client.completions.create(
                model=model, prompt=prompt_ids + gen + tail, max_tokens=1, temperature=0.0,
                logprobs=top_logprobs))
            top = r2.choices[0].logprobs.top_logprobs[0]
        except Exception as e:  # noqa: BLE001
            return {"error": repr(e)[:300]}
    out = _option_probs(dict(top), labels)
    out.update({"reasoning_tokens": n_reason, "forced": not closed, "think_finish": ch.finish_reason})
    if keep_reasoning:
        out["reasoning"] = ch.message.content
    return out


async def _special_ids(client, model):
    end = await _tokenize(client, model, _THINK_END)
    close = await _tokenize(client, model, _THINK_END + "\n\n")
    force = await _tokenize(client, model, _FORCE_TEXT)
    eos = set()
    for t in ("<|im_end|>", "<|endoftext|>"):
        e = await _tokenize(client, model, t)
        if len(e) == 1:
            eos.add(e[0])
    assert len(end) == 1 and close[0] == end[0], (end, close)
    return {"end": end[0], "close": close, "force": force, "eos": eos}


# ---------------------------------------------------------------------------------------------------
# Stated probabilities (thinking="stated"): the prediction of the DP-Bits agent's planner. One chat call per question,
# reasoning on, temperature 0, with the planner's token limit (Config.planner_max_tokens); the model reasons and then
# writes its probabilities as JSON (extract.stated_question builds the prompt from the one-letter question). The stated
# numbers become r by the rules that the agent applies to an "ask" action (dpbits_agent/agent.py, the "ask" branch of
# DPBitsAgent.query and _question):
#   - every stated probability of one of the model's own options is cut to [0.01, 1], and these are normalized;
#   - its probability that none of its options is right (prob_none) is cut to [0.01, 0.9], and is
#     Config.default_prob_none (0.1) if it is missing or not a number;
#   - r = (1 - prob_none) * (normalized own probabilities), and prob_none for the option outside them.
# "Which tool next?": the listed tools are the own options, "prob_other" is prob_none, and the tools that are not listed
# share it in equal parts. If every tool is listed, nothing is outside and r is the normalized own probabilities.
# Keys that name no option are ignored (and recorded); a "prob_other" written inside "probs" instead of next to it is
# read as prob_other when there is none next to it. The two-way question has no option outside its two, so
# r = the normalized stated pair. A reply without a usable JSON object is asked once more, as the agent's planner is
# (thinking again, Config.planner_retry_max_tokens); if it is still unusable, r is uniform and "fallback" is recorded.
# ---------------------------------------------------------------------------------------------------
_RETRY_AFTER_CAP = ("You ran out of tokens while thinking, before you gave your probabilities. Your thinking ended like "
                    "this:\n...{tail}\n\nThink again, but briefly (a few sentences), then reply with ONE JSON object and "
                    "nothing else.")


def _stated_limits():
    from dpbits_agent.agent import Config  # the agent's own defaults, so that the two cannot drift apart
    c = Config()
    return c.planner_max_tokens, max(c.planner_max_tokens, c.planner_retry_max_tokens), c.default_prob_none


def _first_json(text: str, key: str) -> dict:
    """The first JSON object with the given key in the reply (as dpbits_agent.agent.parse_action finds an action)."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and key in obj:
            return obj
    raise ValueError(f"no JSON object with a \"{key}\" key found")


def stated_r(text: str, kind: str, labels: list[str], names: list[str], default_none: float) -> tuple[dict, dict]:
    """r over the option labels from a stated reply (rules above). Raises ValueError for an unusable reply."""
    obj = _first_json(text, "probs")
    probs = obj["probs"]
    info = {"stated": obj}
    if kind == "two":
        if not (isinstance(probs, list) and len(probs) == len(labels)):
            raise ValueError(f"\"probs\" must be a list of {len(labels)} numbers")
        v = [min(1.0, max(0.01, float(x))) for x in probs]  # agent.py: stated probs cut to 0.01..1, normalized
        return {k: x / sum(v) for k, x in zip(labels, v)}, info
    if not isinstance(probs, dict):
        raise ValueError("\"probs\" must be an object that maps tool names to numbers")
    of_name = dict(zip(names, labels))
    own, unknown = {}, []
    other = obj.get("prob_other")
    if other is None and "prob_other" in probs and "prob_other" not in of_name:  # written inside "probs"
        other = probs["prob_other"]
        info["prob_other_inside_probs"] = True
    for k, x in probs.items():
        if k == "prob_other" and "prob_other" not in of_name:
            continue
        lab = of_name.get(str(k).strip())
        if lab is None:
            unknown.append(str(k))
            continue
        own[lab] = float(x)  # a value that is not a number makes the reply unusable (ValueError, TypeError)
    if not own:
        raise ValueError("\"probs\" names none of the options")
    v = {k: min(1.0, max(0.01, x)) for k, x in own.items()}  # agent.py: cut to 0.01..1, normalized
    z = sum(v.values())
    rest = [k for k in labels if k not in v]
    try:  # agent.py: prob_none = float(...), default if missing or not a number, cut to 0.01..0.9
        q = float(other)
        info["prob_other_default"] = q != q
    except (TypeError, ValueError):
        q, info["prob_other_default"] = default_none, True
    q = min(0.9, max(0.01, q)) if q == q else default_none
    if not rest:  # every option is listed: nothing outside them takes prob_other
        q = 0.0
    r = {k: (1 - q) * v[k] / z if k in v else q / len(rest) for k in labels}
    info.update({"listed": len(v), "unknown_keys": unknown, "prob_other_used": q})
    return r, info


async def _chat(client, model, messages, cap):
    """One chat call with thinking. If prompt and cap exceed the context (BadRequest), the call is repeated with less
    room (8000, 4000, 2000 tokens), as the agent's _planner_chat does. Transport errors are retried as in _retry."""
    import openai
    caps = [cap] + [n for n in (8000, 4000, 2000) if n < cap]
    for k, n in enumerate(caps):
        try:
            return await _retry(lambda: client.chat.completions.create(
                model=model, messages=messages, max_tokens=n, temperature=0.0,
                extra_body={"chat_template_kwargs": {"enable_thinking": True}})), k
        except openai.BadRequestError:
            if k == len(caps) - 1:
                raise


async def _one_stated(client, sem, model, key, messages, labels, limits, cache, progress):
    from dpbits_agent.llm import split_reply  # the agent's own split of reasoning and answer
    from dpbits_pilot.extract import stated_question
    cap, retry_cap, default_none = limits
    msgs, kind, q_labels, names = stated_question(messages)
    assert q_labels == list(labels), (q_labels, labels)
    out = {"stated_kind": kind, "attempts": 0, "fallback": False, "retry_reasons": [], "prompt_tokens": 0,
           "completion_tokens": 0, "context_retries": 0, "finish_reasons": []}
    async with sem:
        try:
            m = msgs
            for attempt in range(2):
                resp, n_ctx = await _chat(client, model, m, cap if attempt == 0 else retry_cap)
                ch = resp.choices[0]
                text, reasoning, truncated = split_reply(ch.message, ch.finish_reason, True)
                out["attempts"] += 1
                out["context_retries"] += n_ctx
                out["prompt_tokens"] += resp.usage.prompt_tokens or 0
                out["completion_tokens"] += resp.usage.completion_tokens or 0
                out["finish_reasons"].append(ch.finish_reason)
                try:
                    r, info = stated_r(text, kind, list(labels), names, default_none)
                    out.update({"r": r, **info, "answer": text[:2000], "reasoning": reasoning})
                    break
                except (ValueError, TypeError) as e:
                    out["retry_reasons"].append(("token cap" if truncated and not text else str(e))[:200])
                    out["last_answer"] = text[:500]
                    retry = (_RETRY_AFTER_CAP.format(tail=reasoning[-1500:]) if truncated and not text else
                             f"Your last reply was not a valid JSON object of the asked form ({e}). "
                             "Reply with one JSON object only.")
                    m = msgs + [{"role": "user", "content": retry}]
            else:
                out.update({"r": {k: 1 / len(labels) for k in labels}, "fallback": True})
        except Exception as e:  # noqa: BLE001  a transport failure: reported as an error, as in the other modes
            return {"error": repr(e)[:300]}
    out.update({"label_mass": 1.0, "censored": [], "first_token": None})
    if cache is not None:
        cache.write(json.dumps({"key": key, "res": out}) + "\n")
        cache.flush()
    progress["done"] += 1
    if progress["done"] % 100 == 0:
        print(f"stated: {progress['done']} of {progress['n']} prompts, {time.time() - progress['t0']:.0f}s", flush=True)
    return out


async def _score_stated(items, base_url, model, concurrency):
    """Results are appended to the JSONL file named by DPBITS_PILOT_CACHE (if set) as they arrive; prompts whose key is
    already in that file are not asked again, so that a run cut off by the job's time limit can be resumed."""
    from dpbits_pilot.extract import stated_question
    limits = _stated_limits()
    path = os.environ.get("DPBITS_PILOT_CACHE")
    done = {}
    if path and os.path.exists(path):
        for line in open(path):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut off when the run stopped
            done[rec["key"]] = rec["res"]
    done = {k: v for k, v in done.items() if k in items}
    for k, v in done.items():
        if "kind" in v:  # written by an earlier version as "kind", which clashed with the decision's own field
            v["stated_kind"] = v.pop("kind")  # r always follows from the stored reply by the rules above (as they stand now)
        if not v["fallback"]:
            _, kind, labels, names = stated_question(items[k][0])
            r, info = stated_r(v["answer"], kind, labels, names, limits[2])
            for x in ("prob_other_default", "prob_other_inside_probs", "listed", "unknown_keys", "prob_other_used"):
                v.pop(x, None)
            v.update({"r": r, **info})
    todo = [k for k in items if k not in done]
    print(f"stated: {len(done)} prompts from the cache, {len(todo)} to ask; token caps {limits[:2]}", flush=True)
    cache = open(path, "a") if path else None
    progress = {"done": 0, "n": len(todo), "t0": time.time()}
    client = AsyncOpenAI(base_url=base_url, api_key="none", timeout=3600)
    sem = asyncio.Semaphore(concurrency)
    try:
        results = await asyncio.gather(*[
            _one_stated(client, sem, model, k, items[k][0], items[k][1], limits, cache, progress) for k in todo])
    finally:
        if cache is not None:
            cache.close()
    done.update(dict(zip(todo, results)))
    return {k: done[k] for k in items}


async def score_async(items: dict[str, tuple[list, list[str]]], base_url: str, model: str,
                      concurrency: int = 128, top_logprobs: int = 100, thinking: bool = False,
                      think_budget: int | None = None, keep_reasoning: bool = False) -> dict[str, dict]:
    """items: key -> (messages, option labels). Returns key -> result.

    thinking=True: reason first (at most think_budget tokens, default THINK_BUDGET), then answer;
    keep_reasoning=True also returns the reasoning text (for inspection; the runner leaves it off).
    thinking="stated": reason, then write the probabilities (see above); top_logprobs is not used."""
    if thinking == "stated":
        return await _score_stated(items, base_url, model, concurrency)
    sem = asyncio.Semaphore(concurrency)
    keys = list(items)
    if thinking:
        client = AsyncOpenAI(base_url=base_url, api_key="none", timeout=1800)
        ids = await _special_ids(client, model)
        results = await asyncio.gather(*[
            _one_think(client, sem, model, items[k][0], items[k][1], top_logprobs, ids,
                       think_budget or THINK_BUDGET, keep_reasoning) for k in keys])
        return dict(zip(keys, results))
    client = AsyncOpenAI(base_url=base_url, api_key="none", timeout=300)
    results = await asyncio.gather(*[
        _one(client, sem, model, items[k][0], items[k][1], top_logprobs, thinking) for k in keys])
    return dict(zip(keys, results))


def score(items, base_url, model, **kw):
    return asyncio.run(score_async(items, base_url, model, **kw))
