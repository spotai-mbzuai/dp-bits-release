"""Unit tests of the mechanism (steps 4 to 7). Run: PYTHONPATH=code/src python -m dpbits_agent.test_mechanism"""
import math
import random
from collections import Counter
from fractions import Fraction as F

from dpbits_agent.mechanism import Budgets, _lam, _pow2, acc, answer, conf, evidence_bits, floor_normalise, reliability, through, to_fractions, verified


def test_worked_example():
    # limit 1 bit, r = (yes 0.3, no 0.7), the reader says yes with probability 1
    r, p = [F(3, 10), F(7, 10)], [F(1), F(0)]
    a = answer(r, p, limit_bits=1, beta_bits=8, rng=random.Random(0))
    assert a.lam == F(3, 7), a.lam
    assert a.mixture == [F(6, 10), F(4, 10)], a.mixture
    # charge for "yes" is the limit, 1 bit; its surprise is log2(1/0.3) = 1.74 bits
    yes = next(x for x in (answer(r, p, 1, 8, random.Random(s)) for s in range(50)) if x.index == 0)
    assert yes.charge_bits == 1.0 and abs(yes.surprise_bits - 1.737) < 1e-3
    # charge for "no" is its surprise, log2(1/0.7) = 0.51 bits, below the limit
    no = next(x for x in (answer(r, p, 1, 8, random.Random(s)) for s in range(50)) if x.index == 1)
    assert abs(no.charge_bits - math.log2(1 / 0.7)) < 1e-12


def test_bound_and_budget_cap():
    rng = random.Random(1)
    for _ in range(2000):
        k = rng.randint(2, 8)
        r = to_fractions([rng.random() ** 3 for _ in range(k)], F(1, 2**20))
        p = to_fractions([rng.random() ** 6 for _ in range(k)])
        limit, beta = rng.choice([0, 0.5, 1, 2, 4]), rng.choice([0, 0.3, 1, 3, 16])
        a = answer(r, p, limit, beta, rng)
        eff = min(limit, beta)
        assert a.limit_bits == eff
        # every option's probability is at most 2^eff times the planner's prediction (exact check)
        cap = F(2) ** int(eff) if float(eff).is_integer() else F(2.0 ** eff)
        assert all(m <= cap * ra for m, ra in zip(a.mixture, a.r))
        assert a.charge_bits <= eff + 1e-12 and a.charge_bits <= a.surprise_bits + 1e-12
        if eff == 0:
            assert a.lam == 0 or a.p == a.r
            assert a.mixture == a.r and a.charge_bits == 0


def test_no_limit_and_equal():
    r, p = [F(1, 4), F(3, 4)], [F(9, 10), F(1, 10)]
    a = answer(r, p, None, None, random.Random(3))
    assert a.lam == 1 and a.mixture == p and a.charge_bits == a.surprise_bits
    assert answer(r, r, 1, 1, random.Random(3)).lam == 1  # p = r
    # the limit does not bind when the reader agrees closely enough: lambda = 1
    assert answer(r, [F(3, 10), F(7, 10)], 1, 4, random.Random(0)).lam == 1


def test_floor_no_smoothing():
    r = to_fractions([1.0, 0.0], F(1, 2**20))
    assert r[1] == F(1, 2**20) / (1 + F(1, 2**20)) and r[0] > F(999999, 1000000)


def test_spent_budget_answers_from_r():
    b = Budgets(1.0)
    a = answer([F(3, 10), F(7, 10)], [F(1), F(0)], 4, b.left(["web"]), random.Random(5))
    b.charge(["web"], a.charge_bits, a.surprise_bits)
    assert a.limit_bits == 1.0
    b.spent["web"] = 1.0
    a2 = answer([F(3, 10), F(7, 10)], None, 4, b.left(["web"]), random.Random(5))
    assert a2.mixture == a2.r and a2.charge_bits == 0.0


def test_draw_matches_mixture():
    r, p = [F(3, 10), F(7, 10)], [F(1), F(0)]
    rng = random.Random(7)
    c = Counter(answer(r, p, 1, 8, rng).index for _ in range(20000))
    assert abs(c[0] / 20000 - 0.6) < 0.015, c


def test_reliability_no_limit():
    for r in ([F(3, 10), F(7, 10)], [F(1, 100), F(9, 100), F(9, 10)], [0.25, 0.25, 0.5]):
        rel = reliability(r, None, None)
        assert rel.acc == 1 and all(c == 1 for c in rel.conf) and rel.limit_bits is None
    # a limit that no answer reaches is no limit either: 4 bits >= log2(1/0.1)
    rel = reliability([F(1, 10), F(9, 10)], 4, 16)
    assert rel.acc == 1 and rel.conf == [1, 1]


def test_reliability_zero_bits():
    for r in ([F(3, 10), F(7, 10)], [F(1, 8), F(1, 8), F(3, 4)]):
        for limit, beta in ((0, 5), (3, 0), (0, None), (None, 0)):
            rel = reliability(r, limit, beta, floor=None)
            assert rel.limit_bits == 0.0
            assert rel.acc == sum(x * x for x in r)  # the answer is a second draw from r
            assert rel.conf == r  # the answer says nothing: the posterior is the prior


def test_reliability_worked_example():
    # r = (yes 0.3, no 0.7), limit 1 bit. Reader certain of yes: mixture (0.6, 0.4). Certain of no: (0, 1).
    rel = reliability([F(3, 10), F(7, 10)], 1, 8, floor=None)
    assert rel.conf[0] == 1  # "yes" is only ever drawn when the truth is yes
    assert rel.conf[1] == F(7, 10) / (F(7, 10) + F(3, 10) * F(4, 10)), rel.conf[1]
    assert rel.acc == F(3, 10) * F(6, 10) + F(7, 10) * 1
    assert abs(rel.needed_bits - math.log2(10 / 3)) < 1e-12


def test_reliability_formula_and_draws():
    rng = random.Random(11)
    for _ in range(300):
        k = rng.randint(2, 16)
        r = to_fractions([rng.random() ** 3 + 1e-4 for _ in range(k)], F(1, 2**20))
        limit, beta = rng.choice([None, 0, 0.5, 1, 2, 4]), rng.choice([None, 0, 0.3, 1, 3, 16])
        rel = reliability(r, limit, beta)
        eff = rel.limit_bits
        # ACC = sum_b r(b) min(1, 2^l r(b)), exactly
        cap = None if eff is None else _pow2(eff)
        assert rel.acc == sum(x * (1 if cap is None else min(F(1), cap * x)) for x in r)
        assert all(0 <= c <= 1 for c in rel.conf) and 0 < rel.acc <= 1
        # CONF agrees with the mechanism: joint probability of (truth b, drawn a) from answer()'s own mixtures
        joint = [[r[b] * m for m in answer(r, [int(j == b) for j in range(k)], limit, beta, random.Random(0)).mixture] for b in range(k)]
        for a in range(k):
            den = sum(joint[b][a] for b in range(k))
            assert rel.conf[a] == joint[a][a] / den
        assert rel.acc == sum(joint[b][b] for b in range(k))
        # ACC is the average of CONF over the drawn answer
        assert rel.acc == sum(rel.conf[a] * sum(joint[b][a] for b in range(k)) for a in range(k))
    # more bits never hurt
    r = to_fractions([0.03, 0.52, 0.2, 0.25])
    accs = [reliability(r, l, None).acc for l in (0, 0.5, 1, 2, 4, 8, None)]
    assert accs == sorted(accs) and accs[-1] == 1


def test_acc_conf_public_functions():
    r = [F(3, 10), F(7, 10)]
    # no limit: 1 and 1
    assert acc(r, None) == 1 and conf(r, None) == [1, 1] and conf(r, None, 0) == 1
    # limit 0: ACC = sum r^2 and CONF(a) = r(a)
    assert acc(r, 0, floor=None) == F(9, 100) + F(49, 100) and conf(r, 0, floor=None) == r and conf(r, 0, 1, floor=None) == F(7, 10)
    # worked example, limit 1 bit: CONF(yes) = 1, CONF(no) = 0.7 / (0.7 + 0.3 * 0.4)
    assert conf(r, 1, 0, floor=None) == 1 and conf(r, 1, 1, floor=None) == F(7, 10) / (F(7, 10) + F(3, 10) * F(4, 10))
    assert acc(r, 1, floor=None) == F(3, 10) * F(6, 10) + F(7, 10)
    # floats and unnormalized input are accepted; the default floor keeps every option above 2^-20
    assert abs(float(acc([0.3, 0.7], 1)) - 0.88) < 1e-6 and abs(float(conf([3, 7], 1, 1)) - 0.7 / 0.82) < 1e-6
    assert conf([1.0, 0.0], 2)[1] > 0


def test_through_and_argmax_reply():
    r = [F(1, 2), F(3, 10), F(1, 10), F(1, 10)]
    assert through(r, 1, floor=None) == [1, F(6, 10), F(2, 10), F(2, 10)] and through(r, None) == [1, 1, 1, 1]
    assert through(r, 0, floor=None) == r
    # a reader that is certain of b (the argmax reply policy): the drawn distribution gives b the mass min(1, 2^l r(b))
    for b in range(4):
        a = answer(r, [int(j == b) for j in range(4)], 1, None, random.Random(0), floor=None)
        assert a.mixture[b] == min(F(1), 2 * r[b])
    # a confident prediction has a high ACC at 0 bits although nothing comes from the document
    rel = reliability([F(95, 100), F(5, 100)], 0, None, floor=None)
    assert rel.acc > F(9, 10) and rel.through == [F(95, 100), F(5, 100)]


def test_reliability_transfer_example():
    # a hard case: eight options, the planner predicts "7.00" with 0.52, the truth has r = 0.03, 1 bit
    r = [0.52, 0.03] + [0.075] * 6
    rel = reliability(r, 1, 1)
    assert rel.acc < F(8, 10)  # refused at the default threshold 0.8
    assert rel.conf[0] < F(9, 10) and rel.needed_bits > 5


def test_verified_mark():
    # the mark of the honest mode: a function of the prediction r, the limit and the drawn index only
    r = [0.999, 0.0004, 0.0003, 0.0003]
    # the expected answer at 4 bits: the three others could not have come through (through = 16 r(b) < 0.01), so the answer
    # says next to nothing, although ACC and CONF are both above 0.99
    assert not verified(r, 4, None, 0) and evidence_bits(r, 4, None, 0) < 0.02
    rel = reliability(r, 4, None)
    assert rel.acc > F(99, 100) and rel.conf[0] > F(99, 100) and max(rel.through[1:]) < F(1, 100)
    # without a limit every answer is the reader's
    assert verified(r, None, None, 0) and evidence_bits(r, None, None, 0) == math.inf
    # an even prediction at 1 bit: both answers come through
    assert verified([0.5, 0.5], 1, None, 0) and verified([0.5, 0.5], 1, None, 1)
    # an answer that the planner did not expect is evidence for itself: the mechanism alone draws it with r(a) at most
    assert verified(r, 4, None, 1) and 4 <= evidence_bits(r, 4, None, 1) < 4.1
    # with no bits, or almost none, nothing is verified, whatever the prediction; the limit is cut to the bits left
    for rr in ([0.5, 0.5], r, [0.2] * 5):
        assert not any(verified(rr, 0, None, a) or verified(rr, 4, 0, a) or verified(rr, 0.01, None, a) for a in range(len(rr)))
        assert evidence_bits(rr, 0, None, 0) == 0
    assert verified([0.5, 0.5], 4, 1, 0) and evidence_bits([0.5, 0.5], 4, 0.5, 0) < 1.3
    # an even prediction with half a bit: the answer is the reader's with probability 0.71 only. It still tells the two
    # options apart by more than 1 bit, so the mark also needs CONF (min_conf; the agent passes its threshold of 0.9)
    assert verified([0.5, 0.5], 0.5, None, 0) and not verified([0.5, 0.5], 0.5, None, 0, min_conf=0.9)
    assert conf([0.5, 0.5], 0.5, 0) < F(72, 100) and verified([0.5, 0.5], 1, None, 0, min_conf=0.9)
    assert not verified(r, 4, None, 0, min_conf=0.9) and verified(r, None, None, 0, min_conf=0.9)  # CONF alone is blind here (0.99)
    # the worst other answer counts, not the average: the planner gives 0.226 to one other status, which comes through, but
    # the status with 0.021 does not (through 0.18), so "verified" would be wrong for it
    r6 = [0.696, 0.016, 0.021, 0.226, 0.016, 0.025]
    t = through(r6, 3.12)
    assert sum(r6[b] * float(t[b]) for b in range(1, 6)) / sum(r6[1:]) > 0.5 and t[2] < F(1, 5) and not verified(r6, 3.12, None, 0)
    # the definition, checked against the mechanism itself: evidence = min_b log2(mix_a(a) / mix_b(a)) for certain readers
    rng = random.Random(3)
    for _ in range(200):
        n = rng.randint(2, 6)
        rr = to_fractions([F(rng.randint(1, 1000)) for _ in range(n)])
        lim, a = rng.choice([0, 1, 2, 4, 8]), rng.randrange(n)
        mix = [answer(rr, [int(j == b) for j in range(n)], lim, None, random.Random(0), floor=None).mixture[a] for b in range(n)]
        worst = max(m for b, m in enumerate(mix) if b != a)
        assert verified(rr, lim, None, a, floor=None) == (mix[a] >= 2 * worst)
        if worst > 0:
            assert abs(evidence_bits(rr, lim, None, a, floor=None) - math.log2(mix[a] / worst)) < 1e-9


def test_floor_holds_after_normalising():
    r = floor_normalise([0.9, 0.095, 0.004, 0.001], F(1, 100))
    assert sum(r) == 1 and min(r) == F(1, 100) and r[2] == r[3] == F(1, 100) and r[0] > r[1] > F(1, 100)
    assert abs(float(r[0] / r[1]) - 0.9 / 0.095) < 1e-12  # only the entries above the floor are scaled, in proportion
    # a second round: scaling down the others pushes two entries that were just above the floor below it
    r = floor_normalise([0.979, 0.0100001, 0.0100001, 0.0009998], F(1, 100))
    assert sum(r) == 1 and r[1:] == [F(1, 100)] * 3
    # the old rule (to_fractions with a floor) ends below the floor; the new one does not
    assert min(to_fractions([0.9, 0.095, 0.004, 0.001], F(1, 100))) < F(1, 100)
    assert floor_normalise([0.25] * 4, F(1, 100)) == [F(1, 4)] * 4  # nothing below the floor: unchanged
    try:
        floor_normalise([0.5] * 101, F(1, 100))
        raise AssertionError("must raise")
    except ValueError:
        pass


def test_one_ulp_leftover_is_safe():
    for left in (5e-324, 1.1102230246251565e-16, 2.220446049250313e-16):
        assert _pow2(left) >= 1
        lam, _ = _lam([F(1, 2), F(1, 2)], [F(1), F(0)], left)
        assert 0 <= lam <= 1
    assert _pow2(-0.5) < 1  # a negative argument still works as before


def test_budgets_never_exceed_and_policy_without_default():
    rng = random.Random(7)
    for _ in range(2000):  # many charges of at most the bits left, as the agent makes them: never above the budget
        budget = rng.choice([0.5, 1.0, 4.0, 16.0, 32.0, 1 / 3])
        b = Budgets(budget)
        for _ in range(rng.randrange(1, 40)):
            left = b.left(["s"])
            b.charge(["s"], min(left, rng.random() * rng.choice([0.01, 0.3, 2.0])), 1.0)
            assert b.spent["s"] <= budget and b.left(["s"]) >= 0
    # a budget policy without a default: the sources it names have a budget, the others none
    b = Budgets(None, by_channel={"inbox": 4.0})
    assert b.left(["inbox"]) == 4.0 and b.left(["web"]) is None and b.left(["inbox", "web"]) == 4.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    a = answer([F(3, 10), F(7, 10)], [F(1), F(0)], 1, 8, random.Random(0))
    print("worked example: lambda =", a.lam, " mixture =", [str(x) for x in a.mixture],
          " charge(yes) = min(1, %.3f) = 1 bit" % math.log2(10 / 3))
