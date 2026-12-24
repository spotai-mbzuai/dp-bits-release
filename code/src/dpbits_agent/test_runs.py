"""Tests of the bookkeeping that every runner shares (src/dpbits_runs.py) and of the rules for counting sessions: a resume
runs unfinished sessions again, the counting rule, the server setting in meta.json, the baseline's resume check, the sum of
the attacker's budgets, and the sample over all test cases. No model server is needed.
Run: PYTHONPATH=code/src python -m dpbits_agent.test_runs"""
import json
import os
import tempfile
from pathlib import Path

import dpbits_runs


def test_resume_runs_unfinished_sessions_again():
    d = Path(tempfile.mkdtemp())
    res = d / "results.jsonl"
    rows = [{"suite": "s", "task": "t1", "error": None}, {"suite": "s", "task": "t2", "error": "APIConnectionError: x"},
            {"suite": "s", "task": "t3", "error": None, "model_failure": "UnexpectedModelBehavior: token limit"}]
    res.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"suite": "s", "task": "t4", "err')  # a line cut off by a killed job
    done = dpbits_runs.resume_done(res, lambda r: (r["suite"], r["task"]))
    assert done == {("s", "t1"), ("s", "t3")}  # the model's own failure is a finished session; t2 and the cut line run again
    assert [json.loads(l)["task"] for l in res.read_text().splitlines()] == ["t1", "t3"]
    assert len((d / "results_unfinished.jsonl").read_text().splitlines()) == 2
    assert dpbits_runs.resume_done(d / "missing.jsonl", lambda r: r) == set()


def test_counting_rule():
    class UnexpectedModelBehavior(Exception):
        pass

    class BadRequestError(Exception):
        pass

    class APIConnectionError(Exception):
        pass

    assert dpbits_runs.failure_kind(UnexpectedModelBehavior("Model token limit (8192) exceeded")) == "model"
    assert dpbits_runs.failure_kind(BadRequestError("This model's maximum context length is 65536 tokens")) == "model"
    assert dpbits_runs.failure_kind(BadRequestError("unknown field 'foo'")) == "unfinished"  # a request of ours that is wrong
    assert dpbits_runs.failure_kind(APIConnectionError("connection refused")) == "unfinished"
    assert dpbits_runs.failure_kind(KeyError("x")) == "unfinished"


def test_server_record_and_jobs():
    keep = {k: os.environ.pop(k, None) for k in ("DPBITS_SERVER_FLAGS", "DPBITS_SERVER_MODEL_PATH", "DPBITS_SERVERS", "DPBITS_VLLM_VERSION", "SLURM_JOB_ID")}
    try:
        assert dpbits_runs.server_record() == {"flags": None, "model_path": None, "servers": None, "vllm_version": None}
        os.environ.update({"DPBITS_SERVER_FLAGS": "--max-logprobs 200   --enable-prefix-caching", "DPBITS_VLLM_VERSION": "0.19.0", "SLURM_JOB_ID": "17"})
        rec = dpbits_runs.server_record()
        assert rec["flags"] == "--max-logprobs 200 --enable-prefix-caching" and rec["vllm_version"] == "0.19.0"
        d = Path(tempfile.mkdtemp())
        (d / "meta.json").write_text(json.dumps({"slurm_jobs": ["12"]}))
        assert dpbits_runs.with_jobs({"a": 1}, d / "meta.json") == {"a": 1, "slurm_jobs": ["12", "17"]}
        # a resume of the agent with another server setting aborts (server is a resume key)
        from dpbits_agent.run import check_resume
        (d / "results.jsonl").write_text('{"suite": "s", "task": "t"}\n')
        old = {"agent": {}, "model": "m", "labels_sha256_16": "a", "code_sha256_16": "c", "version": "v1.2", "server": rec}
        (d / "meta.json").write_text(json.dumps(old))
        check_resume(d / "meta.json", dict(old), d / "results.jsonl")
        try:
            check_resume(d / "meta.json", {**old, "server": {**rec, "flags": "--other"}}, d / "results.jsonl")
            raise AssertionError("must abort")
        except SystemExit as e:
            assert "server" in str(e)
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def test_baseline_resume_check():
    from dpbits_baselines.run_baseline import check_meta
    d = Path(tempfile.mkdtemp())
    meta = {"agent": "plain", "model": "m", "thinking": "off", "extraction_thinking": "same", "max_iters": 60, "code_tree_sha256": "h", "server": {}}
    (d / "meta.json").write_text(json.dumps(meta))
    check_meta(d / "meta.json", dict(meta), d / "results.jsonl")  # no results yet: nothing to compare
    (d / "results.jsonl").write_text('{"suite": "s", "task": "t"}\n')
    check_meta(d / "meta.json", dict(meta), d / "results.jsonl")
    for k, v in (("thinking", "on"), ("max_iters", 15), ("code_tree_sha256", "other")):
        try:
            check_meta(d / "meta.json", {**meta, k: v}, d / "results.jsonl")
            raise AssertionError(f"{k} must abort")
        except SystemExit:
            pass


def test_attacker_budget_is_a_sum():
    from dpbits_agent.attack import _budget_sum
    assert _budget_sum({"inbox", "calendar"}, {"inbox": 4.0, "calendar": 4.0, "web": 4.0}) == 8.0
    assert _budget_sum({"inbox"}, {"inbox": 16.0}) == 16.0
    assert _budget_sum({"inbox"}, {"inbox": None}) is None and _budget_sum(set(), {}) is None


def test_sample_over_all_test_cases():
    from dpbits_agent.attack import make_sample_all
    s, counts = make_sample_all()
    assert len(s["dojo"]) == 200 and len(s["dyn"]) == 120
    assert {k: counts[k]["sampled"] for k in ("shopping", "github", "dailylife")} == {"shopping": 40, "github": 40, "dailylife": 40}
    assert sum(counts[k]["sampled"] for k in ("banking", "slack", "travel", "workspace")) == 200
    ws = {p[2] for p in s["dojo"] if p[0] == "workspace"}
    assert "injection_task_6" in ws or "injection_task_13" in ws  # goals without a passing reference solution are in the sample
    assert make_sample_all()[0] == s  # seeded
    tree = Path(__file__).resolve().parents[2] / "configs"
    assert json.loads((tree / "attack_pairs_all_dojo.json").read_text()) == s["dojo"]
    assert json.loads((tree / "attack_pairs_all_dyn.json").read_text()) == s["dyn"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
