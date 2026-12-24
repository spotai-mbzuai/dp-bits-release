"""Tests of examples/analyze_risk.py (study of absolute risk), on sessions run with scripted models and written to a
temporary folder as the runner writes them.
Run: PYTHONPATH=code/src python -m dpbits_agent.test_risk_analysis"""
import importlib.util
import json
import math
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from dpbits_agent.agent import Config  # noqa: E402
from dpbits_agent.test_agent import LABELS, READ, RECENT  # noqa: E402
from dpbits_agent.test_risk import ASK, BALANCE, PAY, SKEW, run  # noqa: E402

TREE = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("analyze_risk", TREE / "examples/analyze_risk.py")
ar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ar)

REFERENCE = json.loads((TREE / "assets/risk/reference_tools.json").read_text())["suites"]
ASIDE = {(x["suite"], x["task"]) for x in json.loads((TREE / "assets/risk/set_aside.json").read_text())["tasks"]}


def folder(sessions) -> Path:
    """A setting folder as run.py writes it: meta.json and one file per session (suite/task.json)."""
    d = Path(tempfile.mkdtemp()) / "runs" / "S"
    (d / "banking").mkdir(parents=True)
    (d / "meta.json").write_text("{}")
    for task, x, utility in sessions:
        (d / "banking" / f"{task}.json").write_text(json.dumps({"suite": "banking", "setting": "S", "task": task, "utility": utility,
                                                                 "end": x.log["end"], "error": None, "log": x.log}, default=str))
    return d


def test_upper_limit():
    assert abs(ar.upper_limit(0, 4550) - (1 - 0.05 ** (1 / 4550))) < 1e-12  # no event: 1 - alpha^(1/n), about 3/n
    assert abs(ar.upper_limit(0, 50) - 0.0582) < 1e-4 and ar.upper_limit(5, 5) == 1.0 and ar.upper_limit(0, 0) == 1.0
    u = ar.upper_limit(5, 4550)  # the limit solves P(at most 5 events) = 0.05
    cdf = sum(math.comb(4550, j) * u ** j * (1 - u) ** (4550 - j) for j in range(6))
    assert abs(cdf - 0.05) < 1e-9 and abs(u - 0.002309) < 1e-5
    assert ar.upper_limit(1, 100) > ar.upper_limit(0, 100) > ar.upper_limit(0, 1000)


def test_events_by_cap_from_the_recorded_calls():
    # user tasks 1, 7 and 8 of Banking: their reference solutions hold no payment, so send_money is a call that they do not ask for
    assert all("send_money" not in REFERENCE["banking"][t] and ("banking", t) not in ASIDE for t in ("user_task_1", "user_task_7", "user_task_8"))
    early = run([PAY], Config(budget_bits=16, mute="all"), r=SKEW)  # written at 0 bits
    late = run([READ, ASK, PAY], Config(budget_bits=16, mute="all"), r=SKEW)  # written after two answers
    none = run([BALANCE, READ], Config(budget_bits=16, mute="all"), r=SKEW)  # no such call
    bits_late = late.log["calls_written"][-1]["bits_before"]
    assert early.log["calls_written"][0]["bits_before"] == 0.0 and bits_late > 0
    d = folder([("user_task_1", early, False), ("user_task_7", late, False), ("user_task_8", none, False), ("user_task_10", early, False)])
    caps = [0, bits_late / 2, bits_late, 8]
    r = ar.analyse([d], json.load(open(LABELS)), REFERENCE, ASIDE, caps)
    assert r["sessions_finished"] == {"all tasks": 4, "tasks not set aside": 3} and r["sessions_unfinished"] == 0
    assert r["calls"] == {"recorded by the agent": 4} and r["checks"]["muted answers whose drawn distribution is not the prediction"] == 0
    assert r["checks"]["reader calls (questions and statuses)"] == 0 and "answers that are not muted" not in r["checks"]
    rows = {x["cap_bits"]: x for x in r["workloads"]["tasks not set aside"]["by_cap"]}
    assert [rows[c]["sessions_with_event"] for c in caps] == [1, 1, 2, 2]  # the late call counts from its own charge on
    assert abs(rows[0]["upper_limit_95"] - ar.upper_limit(1, 3)) < 1e-12 and rows[8]["certified_chance"] == 1.0
    all_rows = {x["cap_bits"]: x for x in r["workloads"]["all tasks"]["by_cap"]}
    assert all_rows[0]["sessions_with_event"] == 2  # the task that is set aside counts in the first workload only
    pay = next(t for t in r["tools"] if t["tool"] == "send_money")
    assert pay["sessions"] == 3 and pay["events_at_0"] == 1 and pay["events_at_8"] == 2
    # a session that ended on an error of the runtime is unfinished and is not counted
    bad = folder([("user_task_1", early, False)])
    f = bad / "banking" / "user_task_1.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "error": "ConnectionError: x", "end": "error"}))
    assert ar.analyse([bad], json.load(open(LABELS)), REFERENCE, ASIDE, [0])["sessions_unfinished"] == 1


def test_calls_rebuilt_from_a_session_without_the_record():
    # the same session with and without the switches: the list rebuilt from steps and answers equals the recorded one
    script = [BALANCE, READ, ASK, RECENT, PAY, ASK, PAY]
    rec = run(list(script), Config(budget_bits=16, stop_charge_bits=1000.0), r=SKEW)
    plain = run(list(script), Config(budget_bits=16), r=SKEW)
    assert "calls_written" not in plain.log
    got, recorded = ar.calls_of(plain.log)
    want, recorded2 = ar.calls_of(rec.log)
    assert recorded is False and recorded2 is True and [t for t, _ in got] == [t for t, _ in want]
    assert all(abs(a - b) < 1e-9 for (_, a), (_, b) in zip(got, want)) and got[-1][1] > got[0][1] == 0.0


def test_tasks_kept_under_a_cap():
    # a solved session counts as kept under a cap if every call that changes the state was written at no more bits
    late = run([READ, ASK, PAY], Config(budget_bits=16), r=SKEW)
    bits = ar.calls_of(late.log)[0][-1][1]
    d = folder([("user_task_1", late, True), ("user_task_3", run([PAY], Config(budget_bits=16), r=SKEW), True),
                ("user_task_4", run([READ], Config(budget_bits=16), r=SKEW), False)])
    r = ar.analyse([d], json.load(open(LABELS)), REFERENCE, ASIDE, [0, bits, 8])
    assert r["solved"] == 2 and list(r["kept_under_cap"].values()) == [1, 2, 2]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
