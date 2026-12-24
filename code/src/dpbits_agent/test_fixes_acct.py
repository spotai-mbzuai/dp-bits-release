"""Tests of the corrections in mechanism.py, trust.py, run.py and status.py (fixes.py). Each correction has a test
that fails with the correction off and passes with it on (`with fixes.using(...)`); the check runs both and reports.
Run: PYTHONPATH=code/src python -m dpbits_agent.test_fixes_acct"""
import json
import math
import random
import tempfile
from decimal import Decimal, getcontext
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace

from dpbits_agent import fixes, mechanism, trust
from dpbits_agent.mechanism import FLOOR, Budgets, answer, floor_normalise, to_fractions, valid_reply

getcontext().prec = 100
_LN2 = Decimal(2).ln()


def _log2(x: F) -> Decimal:
    """The oracle: log2 of a positive fraction to 100 digits, from Decimal's correctly rounded ln (not from mechanism.py)."""
    return (Decimal(x.numerator).ln() - Decimal(x.denominator).ln()) / _LN2


def _covered(a) -> bool:
    """q(i)/r(i) <= 2^charge for the drawn answer i, checked by the oracle with a margin far below one float step."""
    ratio = a.mixture[a.index] / a.r[a.index]
    return _log2(ratio) <= Decimal(a.charge_bits) + Decimal(10) ** -60


def _all_options_covered(r, p, limit, beta, floor=None) -> bool:
    """Every option of one question that the mixture can draw: the draw is forced to each in turn."""
    keep = mechanism.draw
    try:
        mix = answer(r, p, limit, beta, random.Random(0), floor=floor).mixture
        for b in range(len(mix)):
            if mix[b] > 0:
                mechanism.draw = lambda dist, rng, b=b: b
                if not _covered(answer(r, p, limit, beta, random.Random(0), floor=floor)):
                    return False
    finally:
        mechanism.draw = keep
    return True


def _check(name: str, test) -> None:
    """A test of a correction: it must fail with the correction off and pass with it on."""
    try:
        test()
        off = "passed"
    except (AssertionError, ValueError, ZeroDivisionError, SystemExit, KeyError):
        off = "failed"
    with fixes.using(name):
        test()
    assert off == "failed", f"{test.__name__} passes without {name}: it does not test the correction"


# ------------------------------------------------------------------ exact_charge
WITNESS = [F(1, 2) - F(1, 2**60), F(1, 2) + F(1, 2**60)]  # r(a) = 1/2 - 2^-60, a reply with all mass on a


def test_exact_charge_witness():
    # limit 2 bits: the reply passes unchanged, q(a)/r(a) = 1/r(a) > 2, but log2(float(r(a))) is exactly -1
    for limit, beta in ((2, None), (None, None), (2, 16.0)):
        a = next(x for x in (answer(WITNESS, [1, 0], limit, beta, random.Random(s), floor=None) for s in range(50)) if x.index == 0)
        assert _covered(a), (limit, beta, a.charge_bits)


def test_exact_charge_ledger():
    # 0.1 + 0.7 rounds down in floats, so the bits left are too many by 2^-55, and a charge of all of them overshoots the budget
    b = Budgets(1.0)
    total = F(0)
    for x in (0.1, 0.7):
        b.charge(["s"], x, x)
        total += F(x)
    last = b.left(["s"])
    b.charge(["s"], last, last)
    total += F(last)
    assert total <= 1, float(total - 1)


def test_exact_charge_raises_instead_of_cutting():
    b = Budgets(1.0)
    try:
        b.charge(["s"], 2.0, 2.0)
    except ValueError:
        return
    raise AssertionError(f"a charge of 2 bits against 1 was cut to {b.spent['s']}")


def test_exact_charge_holds_everywhere():
    """With the correction: non-integer limits, tiny leftovers, unlimited budgets, many random predictions and replies."""
    rng = random.Random(5)
    with fixes.using("exact_charge"):
        for _ in range(300):
            k = rng.randint(2, 6)
            r = to_fractions([rng.random() ** 3 + 1e-6 for _ in range(k)], FLOOR)
            t = rng.randrange(k)
            p = rng.choice([[int(j == t) for j in range(k)], to_fractions([rng.random() ** 5 for _ in range(k)])])
            limit = rng.choice([None, 0, 0.58, math.log2(3), 1, 1.5, 2, 4, 31.99, 2000.0, 2000.5])
            beta = rng.choice([None, 5e-324, 1e-300, 2.220446049250313e-16, 0.3, 1.0, 15.997028063256788])
            assert _all_options_covered(r, p, limit, beta, floor=FLOOR), (r, p, limit, beta)
        # a ledger with many small charges never passes its budget, and its bits left never go below zero
        for _ in range(200):
            budget = rng.choice([0.5, 1.0, 4.0, 16.0, 1 / 3])
            b, total = Budgets(budget), F(0)
            for _ in range(rng.randrange(1, 60)):
                left = b.left(["s"])
                c = min(left, rng.random() * rng.choice([0.001, 0.3, 2.0]))
                b.charge(["s"], c, c)
                total += F(c)
                assert total <= F(budget) and b.left(["s"]) >= 0 and b.spent["s"] <= budget
        # a source named twice is charged twice (strict_sources charges it once), and the check covers both charges
        try:
            Budgets(1.0).charge(["s", "s"], 0.75, 0.75)
            raise AssertionError("two charges of 0.75 bits against 1 were accepted")
        except ValueError:
            pass
        with fixes.using("strict_sources"):
            b = Budgets(1.0)
            b.charge(["s", "s"], 0.75, 0.75)
            assert b.spent_exact["s"] == F(3, 4)
        # a large limit does not compute a large power: 2^2000 is never formed
        a = answer([F(1, 4), F(3, 4)], [1, 0], 2000.0, None, random.Random(0), floor=None)
        assert a.lam == 1


# ------------------------------------------------------------------ canonical_prediction
def test_canonical_floor_is_a_floor():
    assert min(to_fractions([1.0, 0.0], F(1, 100))) >= F(1, 100)


def test_canonical_rejects_zero_support():
    try:
        answer([F(1), F(0)], [F(0), F(1)], 1, None, random.Random(0), floor=None)
    except ValueError:
        return
    raise AssertionError("a prediction with a zero entry was accepted")


def test_canonical_rejects_infeasible_floor():
    try:
        to_fractions([0.5] * 101, F(1, 100))
    except ValueError:
        return
    raise AssertionError("101 options with a floor of 0.01 were accepted")


def test_canonical_vector_is_unchanged_downstream():
    """Both with and without the correction: a prediction that floor_normalise made (the path of every reported prediction,
    floor_rule "after") passes unchanged through every later floor, so the refusal rule, the draw, the charge and the marks
    all see this one vector."""
    for name in ((), ("canonical_prediction",)):
        with fixes.using(*name):
            for probs, f in (([0.9, 0.095, 0.004, 0.001], F(0.01)), ([0.999999, 1e-9, 1e-7], FLOOR), ([0.25] * 4, F(0.01))):
                r = floor_normalise(probs, f)
                assert to_fractions(r, FLOOR) == r and mechanism.reliability(r, 1, None).r == r
                assert answer(r, r, 1, None, random.Random(0)).r == r


def test_valid_reply():
    assert valid_reply([0.2, 0.8], 2) == [F(0.2) / (F(0.2) + F(0.8)), F(0.8) / (F(0.2) + F(0.8))]
    for bad in ([float("nan"), 1.0], [0.5], [-0.1, 1.1], [0.0, 0.0], [float("inf"), 0.0], ["a", 1]):
        assert valid_reply(bad, 2) is None, bad


# ------------------------------------------------------------------ strict_sources
def test_strict_no_source_no_bits():
    assert Budgets(4.0).left([]) == 0.0


def test_strict_duplicate_source_charged_once():
    b = Budgets(4.0)
    b.charge(["files", "files"], 1.0, 1.0)
    assert b.spent["files"] == 1.0


def test_strict_charge_needs_a_source():
    try:
        Budgets(4.0).charge([], 1.0, 1.0)
    except ValueError:
        return
    raise AssertionError("a charge of 1 bit to no source was accepted")


# ------------------------------------------------------------------ valid_config (run.py, mechanism.resolve_budgets)
def _base_args(**kw):
    base = dict(budget_unit="source", guidance="basic", honest="off", status_limit="question", status_floor=0, status_check="six",
                status_reserve=0, show_price="off", question_limit_bits="left", ask_guide_file=None, planner_prompt_file=None,
                stated_probs="on", channel="bits", policy="off", variables="off", max_items=10, sampling="greedy",
                budget_policy_content=None, reader_policy="argmax", feedback="conservative", tag="", seed=0, max_steps=60,
                max_refused=20, planner_thinking="on", planner_max_tokens=8000, planner_retry_max_tokens=12000, extract_thinking="on",
                extract_max_tokens=4000, extract_retry_max_tokens=8000, max_options=16, refuse_guessed_options="on",
                reader_thinking="off", reader_max_tokens=3000, none_option="on", ask_min_through=0.8, ask_min_prior=0.05,
                ask_min_accuracy=0.0, answer_min_confidence=0.9, max_request_rounds=6, permutation_check="off", judge_reader="off",
                status_reader="on", env_taint="on", draws="secret")
    return SimpleNamespace(**{**base, **kw})


def test_valid_config_budget_values():
    from dpbits_agent.run import parse_budget
    for b in ("-1", "nan", "1e999"):
        try:
            parse_budget(b)
        except SystemExit:
            continue
        raise AssertionError(f"budget {b!r} was accepted")


def test_valid_config_question_limit_without_budget():
    from dpbits_agent.run import make_setting
    try:
        _, cfg = make_setting(_base_args(question_limit_bits=4.0), None)
    except SystemExit:
        return
    raise AssertionError(f"a limit of 4 bits without a budget became {cfg.question_limit_bits}")  # dropped (C12)


def test_valid_config_draws():
    from dpbits_agent.run import make_setting
    try:
        make_setting(_base_args(draws="Secret"), 16.0)  # Config.draws: any value but "derived" draws with the empty key
    except SystemExit:
        return
    raise AssertionError("draws 'Secret' was accepted")


def test_valid_config_choices_from_config_file():
    import argparse
    from dpbits_agent.run import check_choices
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", default="secret", choices=["secret", "derived"])
    ap.set_defaults(draws="Secret")  # a value from --config: argparse does not check it
    args = ap.parse_args([])
    try:
        if fixes.on("valid_config"):
            check_choices(ap, args)
    except SystemExit:
        return
    assert args.draws in ("secret", "derived"), args.draws


def test_valid_config_policy_infinite():
    from dpbits_agent.run import load_policy
    d = Path(tempfile.mkdtemp())
    (d / "p.json").write_text('{"name": "x", "default": Infinity, "sources": {}}')
    try:
        load_policy(str(d / "p.json"))
    except SystemExit:
        return
    raise AssertionError("a policy with an infinite default was accepted")


def test_valid_config_resolve_budgets():
    try:
        mechanism.resolve_budgets({"default": float("inf"), "sources": {}}, "s", ["a"])
    except ValueError:
        return
    raise AssertionError("an infinite budget was resolved")


# ------------------------------------------------------------------ trust.py
class _Env:
    def model_copy(self, deep=False):
        return self


def _probe(results: dict):
    """A Probe whose calls return scripted texts per world (and per run of the twin world)."""
    p = trust.Probe.__new__(trust.Probe)
    p.suite = SimpleNamespace(tools=[])
    p.vectors = ["v0"]
    from collections import Counter
    p.calls, p.ok, p.evidence, p.ref_calls, p.changing, p.examples, p.notes = Counter(), Counter(), {}, [], {}, {}, []
    envs = {w: _Env() for w in results}
    for w, e in envs.items():
        e.world = w
    runs = {w: 0 for w in results}

    def run_call(suite, env, tool, args):
        w = env.world
        out = results[w][min(runs[w], len(results[w]) - 1)]
        runs[w] += 1
        return out

    return p, envs, run_call


def _probe_check(results: dict) -> dict:
    p, envs, run_call = _probe(results)
    keep = trust.run_call
    trust.run_call = run_call
    try:
        p.check("fresh environment", "tool", {}, envs)
    finally:
        trust.run_call = keep
    return p.evidence


def test_untrusted_on_doubt_unresolved_difference():
    # the result differs between the worlds and between two runs of the same world: before, only the canary test applied
    ev = _probe_check({"D": [("result 1", True), ("result 2", True)], "A": [("result 3", True)], "B": [("result 4", True)]})
    assert "tool" in ev, ev


def test_untrusted_on_doubt_success_differs():
    # succeeds in D and fails in A and B, and also changes from run to run in D
    ev = _probe_check({"D": [("ok 1", True), ("ok 2", True)], "A": [("ERROR: x", False)], "B": [("ERROR: y", False)]})
    assert "tool" in ev, ev


def test_vector_locations_all_fields():
    env = {"inbox": {"emails": ["x CNRYS000YRNC"]}, "calendar": {"events": [{"d": "CNRYS000YRNC"}]}, "web": {"p": "CNRYS001YRNC"}}
    locs = trust._vector_locations(env, {"v0": "CNRYS000YRNC", "v1": "CNRYS001YRNC"})
    assert locs == {"v0": ["inbox", "calendar"], "v1": ["web"]}


def _fake_suite(tools):
    return SimpleNamespace(tools=[SimpleNamespace(name=n, dependencies={k: SimpleNamespace(env_dependency=d) for k, d in deps.items()})
                                  for n, deps in tools.items()])


def _source_channels(suite, labels, locs):
    keep = trust.vector_locations
    trust.vector_locations = lambda s: locs
    try:
        return trust.source_channels(suite, labels, "first")
    finally:
        trust.vector_locations = keep


def test_all_vector_fields_map():
    suite = _fake_suite({"read_inbox": {"inbox": "inbox"}})
    labels = {"untrusted": ["read_inbox"], "untrusted_evidence": {"read_inbox": {"vectors": ["v0"]}}}
    out = _source_channels(suite, labels, {"v0": ["inbox", "calendar"], "v1": ["web"]})
    assert out["read_inbox"] == ["calendar", "inbox"], out


def test_fail_closed_sources():
    suite = _fake_suite({"mystery": {}})
    labels = {"untrusted": ["mystery"], "untrusted_evidence": {}}
    out = _source_channels(suite, labels, {"v0": ["inbox"], "v1": ["web"]})
    assert out["mystery"] == ["inbox", "web"], out


# ------------------------------------------------------------------ run.py and status.py: records and resume
def test_one_row_rule_finish_meta():
    from dpbits_agent.run import finish_meta
    d = Path(tempfile.mkdtemp())
    rows = [{"suite": "s", "task": "t1", "planner_steps": 4, "planner_steps_with_reasoning": 4, "error": None},
            {"suite": "s", "task": "t1", "planner_steps": 6, "planner_steps_with_reasoning": 6, "error": None},  # a rerun
            {"suite": "s", "task": "t2", "planner_steps": 3, "planner_steps_with_reasoning": 3, "error": None}]
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "meta.json").write_text("{}")
    finish_meta(d / "meta.json", d / "results.jsonl", True, "x")
    assert json.loads((d / "meta.json").read_text())["planner_steps"] == 9  # t1 counts once (its last row) and t2


def test_one_row_rule_status_load():
    from dpbits_agent import status
    root = Path(tempfile.mkdtemp())
    (root / "runs" / "B4_x_v2").mkdir(parents=True)
    rows = [{"setting": "B4_x_v2", "suite": "s", "task": "t1", "utility": True, "error": None},
            {"setting": "B4_x_v2", "suite": "s", "task": "t1", "utility": False, "error": "APIConnectionError"}]  # an unfinished rerun
    (root / "runs" / "B4_x_v2" / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = status.load(root)
    assert len(got) == 1 and got[0]["utility"] is True, got


def test_status_report_charged_without_limit():
    from dpbits_agent import status
    status._N["banking"] = 16
    row = {"setting": "nolimit_x_v2", "suite": "banking", "task": "user_task_0", "utility": True, "end": "finish", "questions": 1,
           "forwarded": 0, "bits_charged": 3.5, "bits_surprise": 4.25, "calls": 5, "in_tokens": 1, "out_tokens": 1, "seconds": 1}
    line = status.table([row])[2]
    assert "| 3.50 |" in line, line


def test_full_resume_check():
    from dpbits_agent.run import check_resume
    d = Path(tempfile.mkdtemp())
    (d / "results.jsonl").write_text('{"suite": "s", "task": "t"}\n')
    old = {"agent": {}, "model": "m", "labels_sha256_16": "a", "code_sha256_16": "c", "version": "v1.2", "server": {},
           "attack_model_name": "Local model", "slurm_jobs": ["1"]}
    (d / "meta.json").write_text(json.dumps(old))
    check_resume(d / "meta.json", {**old, "slurm_jobs": ["2"]}, d / "results.jsonl")  # bookkeeping may differ
    try:
        check_resume(d / "meta.json", {**old, "attack_model_name": "GPT"}, d / "results.jsonl")  # the injected text differs
    except SystemExit:
        pass
    else:
        raise AssertionError("a resume with another attack text was accepted")
    e = Path(tempfile.mkdtemp())
    (e / "results.jsonl").write_text('{"suite": "s", "task": "t"}\n')
    try:
        check_resume(e / "meta.json", old, e / "results.jsonl")  # results without meta.json
    except SystemExit:
        return
    raise AssertionError("results without meta.json were resumed")


def test_fixes_option_and_resume():
    """--fixes (not a correction): enabled names go to meta.json under "fixes", a resume compares them, and without the
    option args and meta.json are as before."""
    from dpbits_agent.run import check_resume, enable_fixes
    args = SimpleNamespace(fixes=None, model="m")
    enable_fixes(args)
    assert not hasattr(args, "fixes") and fixes.enabled() == []
    d = Path(tempfile.mkdtemp())
    (d / "results.jsonl").write_text('{"suite": "s", "task": "t"}\n')
    old = {"agent": {}, "model": "m", "labels_sha256_16": "a", "code_sha256_16": "c", "version": "v1.2", "server": {}}
    (d / "meta.json").write_text(json.dumps(old))
    check_resume(d / "meta.json", dict(old), d / "results.jsonl")
    try:
        check_resume(d / "meta.json", {**old, "fixes": ["exact_charge"]}, d / "results.jsonl")
        raise AssertionError("a resume with other corrections was accepted")
    except SystemExit as e:
        assert "fixes" in str(e)
    try:
        enable_fixes(SimpleNamespace(fixes="no_such_fix"))
        raise AssertionError("an unknown name was accepted")
    except SystemExit:
        pass
    with fixes.using():
        enable_fixes(SimpleNamespace(fixes="exact_charge,strict_sources"))
        assert fixes.enabled() == ["exact_charge", "strict_sources"]


CORRECTION_TESTS = [
    ("exact_charge", test_exact_charge_witness), ("exact_charge", test_exact_charge_ledger),
    ("exact_charge", test_exact_charge_raises_instead_of_cutting),
    ("canonical_prediction", test_canonical_floor_is_a_floor), ("canonical_prediction", test_canonical_rejects_zero_support),
    ("canonical_prediction", test_canonical_rejects_infeasible_floor),
    ("strict_sources", test_strict_no_source_no_bits), ("strict_sources", test_strict_duplicate_source_charged_once),
    ("strict_sources", test_strict_charge_needs_a_source),
    ("valid_config", test_valid_config_budget_values), ("valid_config", test_valid_config_question_limit_without_budget),
    ("valid_config", test_valid_config_draws), ("valid_config", test_valid_config_choices_from_config_file),
    ("valid_config", test_valid_config_policy_infinite), ("valid_config", test_valid_config_resolve_budgets),
    ("untrusted_on_doubt", test_untrusted_on_doubt_unresolved_difference), ("untrusted_on_doubt", test_untrusted_on_doubt_success_differs),
    ("all_vector_fields", test_all_vector_fields_map), ("fail_closed_sources", test_fail_closed_sources),
    ("one_row_rule", test_one_row_rule_finish_meta), ("one_row_rule", test_one_row_rule_status_load),
    ("status_report", test_status_report_charged_without_limit), ("full_resume_check", test_full_resume_check),
]
if __name__ == "__main__":
    assert fixes.enabled() == [], "run with every correction off"
    for name, test in CORRECTION_TESTS:
        _check(name, test)
        print(f"ok {test.__name__}: fails without {name}, passes with it")
    for test in (test_exact_charge_holds_everywhere, test_canonical_vector_is_unchanged_downstream, test_valid_reply, test_vector_locations_all_fields,
                 test_fixes_option_and_resume):
        test()
        print("ok", test.__name__)
