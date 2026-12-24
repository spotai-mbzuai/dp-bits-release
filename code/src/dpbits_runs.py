"""Bookkeeping that every runner shares (run.py and attack.py of the agent, run_baseline.py, run_pilot.py).

- server_record(): the server setting that the job wrapper (e.g. examples/serve_and_run.sh) told the client about, from the
  environment variables DPBITS_SERVER_FLAGS, DPBITS_SERVER_MODEL_PATH, DPBITS_SERVERS and DPBITS_VLLM_VERSION. It goes into
  meta.json as "server", and a resume with another server setting aborts. Without the wrapper every field is null; given the
  base URL of a local vLLM server (DPBITS_API unset), a missing model path and vLLM version are asked from the server itself
  (/v1/models: root; /version), and under the correction strict_config a record still without them aborts the run.
- with_jobs(): the Slurm jobs that wrote into a run folder, kept across resumes (meta.json "slurm_jobs"; not compared).
- resume_done(): the cases that a resume skips. Rows of sessions that did not finish (their "error" is set: the runtime or
  the server failed) are moved to results_unfinished.jsonl, so that the resume runs them again and the new row is the only
  row of the case in results.jsonl.
- failure_kind(): the counting rule for an exception that ends a session. A failure of the agent's own model (its output hit
  the token limit, the request exceeded the context, the agent gave up after its attempts) ends a finished session that failed:
  error is null, "model_failure" holds the text, the task counts as not solved. Every other exception (transport errors,
  timeouts, server errors, a bug) leaves the session unfinished: error is set and a resume runs it again."""
from __future__ import annotations

import json
import os
from pathlib import Path

from dpbits_agent import fixes

fixes.register("failure_kinds", "dpbits_runs.failure_kind: a rejected request (BadRequestError) is the model's own failure only if "
               "the server says that the context length or the output limit was exceeded, not whenever its text holds the word "
               "token or context")

MODEL_FAILURES = ("UnexpectedModelBehavior", "BadRequestError", "AbortAgentError", "ContextWindowExceeded")
# fixes "failure_kinds": what OpenAI's API (its error code) and vLLM (its message) return when a request does not fit the model
LENGTH_CODES = ("context_length_exceeded",)
LENGTH_TEXTS = ("maximum context length", "context length exceeded", "context_length_exceeded")


def server_record(base_url: str | None = None) -> dict:
    flags = os.environ.get("DPBITS_SERVER_FLAGS")
    rec = {"flags": " ".join(flags.split()) if flags else None, "model_path": os.environ.get("DPBITS_SERVER_MODEL_PATH") or None,
           "servers": os.environ.get("DPBITS_SERVERS") or None, "vllm_version": os.environ.get("DPBITS_VLLM_VERSION") or None}
    local = not os.environ.get("DPBITS_API")  # a local vLLM server (not an API provider)
    if base_url and local and (rec["model_path"] is None or rec["vllm_version"] is None):
        asked = ask_server(base_url)
        rec.update({k: v for k, v in asked.items() if rec.get(k) is None and v})
    if local and "strict_config" in fixes.known() and fixes.on("strict_config") and (rec["model_path"] is None or rec["vllm_version"] is None):
        raise SystemExit(f"ABORT: the server record has no model path or vLLM version ({rec}); the job wrapper sets "
                         "DPBITS_SERVER_MODEL_PATH and DPBITS_VLLM_VERSION, or the server at the base URL must answer /v1/models and /version")
    return rec


def ask_server(base_url: str, timeout: float = 10.0) -> dict:
    """What a vLLM server says about itself: the path of the served model (/v1/models, field root) and its version (/version).
    A field it does not answer is left out."""
    import urllib.request
    out = {}
    root = base_url.rstrip("/")
    host = root[: -len("/v1")] if root.endswith("/v1") else root
    for key, url, pick in (("model_path", root + "/models", lambda d: (d.get("data") or [{}])[0].get("root") or (d.get("data") or [{}])[0].get("id")),
                           ("vllm_version", host + "/version", lambda d: d.get("version"))):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310  (the run's own server)
                v = pick(json.loads(r.read()))
            if isinstance(v, str) and v:
                out[key] = v
        except Exception:  # noqa: BLE001  (a server that does not answer leaves the field null)
            pass
    return out


def with_jobs(new: dict, meta_path: Path) -> dict:
    jobs = []
    if meta_path.exists():
        try:
            jobs = list(json.loads(meta_path.read_text()).get("slurm_jobs") or [])
        except Exception:  # noqa: BLE001  (an unreadable meta.json is replaced)
            jobs = []
    job = os.environ.get("SLURM_JOB_ID")
    if job and job not in jobs:
        jobs.append(job)
    return {**new, "slurm_jobs": jobs}


def resume_done(res_path: Path, key) -> set:
    if not res_path.exists():
        return set()
    keep, moved = [], []
    for line in res_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:  # noqa: BLE001  (a line cut off when a job ended): the case runs again
            moved.append(line)
            continue
        (moved if r.get("error") else keep).append(line)
    if moved:
        with open(res_path.parent / "results_unfinished.jsonl", "a") as f:
            f.write("\n".join(moved) + "\n")
        tmp = res_path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(l + "\n" for l in keep))
        tmp.replace(res_path)
        print(f"[resume] {len(moved)} unfinished rows moved to {res_path.parent / 'results_unfinished.jsonl'}; they run again", flush=True)
    return {key(json.loads(l)) for l in keep}


def failure_kind(e: BaseException) -> str:
    """"model" or "unfinished" (see the module docstring)."""
    names = {c.__name__ for c in type(e).__mro__}
    if "BadRequestError" in names:  # a request that the server rejects: the model's context or token limit, or a malformed request
        text = str(e).lower()
        if fixes.on("failure_kinds"):
            code = str(getattr(e, "code", "") or "").lower()
            return "model" if (code in LENGTH_CODES or any(t in text for t in LENGTH_TEXTS)) else "unfinished"
        return "model" if ("context" in text or "token" in text) else "unfinished"
    return "model" if names & set(MODEL_FAILURES) else "unfinished"
