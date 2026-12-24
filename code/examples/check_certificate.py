"""Exact check of the DP-Bits certificate on small random sessions.

The certificate says: for every attack goal S (a set of sessions),
    Pr[S | real session] <= 2^B * Pr[S | muted session],
where B is the total budget, in bits, of the attacker's sources, and the muted session is the same session in
which every answer about an attacker document is drawn from the planner's prediction.

Everything is a Fraction. A limit of l bits is stored as the factor M = 2^l and a budget of B bits as W = 2^B, so
no logarithm is needed. For each random instance the script walks the whole tree of answers and
  1. finds the best adaptive attacker for a random goal S (at every attacker node the hijacked reader may pick
     any answer distribution q with q(a) <= M r(a), which is exactly what the mechanism lets it produce), and
  2. compares Pr[S | real] with 2^B * Pr[S | muted].
It also runs three deliberately broken variants, to show that the check can fail. In the variant "realized charge" the
attacker chooses only among certainty in one answer and the prediction (see _realized), so its count of violations
is a lower bound. A pair in which the muted session never reaches the goal while the real one does has an unbounded
ratio; such pairs are counted in the column "of which infinite", and the last column gives the largest finite ratio.

The instances are seeded with text, so every run of the script prints the same numbers.

Usage: python code/examples/check_certificate.py [instances per variant, default 2000]
"""
import random
import sys
from fractions import Fraction as F

ONE = F(1)


def release(p, r, m):
    """Lines 5 and 6 of Algorithm 1: the distribution the answer is drawn from."""
    worst = max((pa / ra for pa, ra in zip(p, r)), default=ONE)
    if worst <= 1:  # the reader agrees with the prediction
        return list(p)
    lam = min(ONE, (m - 1) / (worst - 1))
    return [lam * pa + (1 - lam) * ra for pa, ra in zip(p, r)]


def best_release(values, r, m):
    """The hijacked reader's best distribution: fill the most valuable answers up to m * r(a)."""
    q, left = [F(0)] * len(r), ONE
    for a in sorted(range(len(r)), key=lambda i: -values[i]):
        q[a] = min(m * r[a], left)
        left -= q[a]
    return q


class Instance:
    def __init__(self, seed, steps=3):
        g = random.Random(seed)
        self.seed, self.steps = seed, steps
        # Sources and their budgets as factors 2^B. "pool" is one budget shared by unknown senders of a channel.
        # A factor of 1 is a budget of 0 bits and a factor of 3 is a budget of log2(3) = 1.58 bits.
        self.budget = {"attacker": g.choice([1, 2, 3, 4]), "pool": g.choice([1, 2, 4, 8]),
                       "honest": g.choice([2, 4, 16])}
        self.budget = {s: F(w) for s, w in self.budget.items()}
        # Documents: (sources charged, written by the attacker?)
        self.docs = [(("attacker",), True), (("pool",), True), (("pool",), False), (("honest",), False),
                     (("attacker", "honest"), True), (("pool", "honest"), False), (("attacker", "pool"), True)]
        self.docs = g.sample(self.docs, g.randint(3, len(self.docs)))
        if not any(att for _, att in self.docs):
            self.docs.append((("pool",), True))
        self.attacker_sources = sorted({s for src, att in self.docs if att for s in src if s != "honest"})

    def rng(self, *key):
        # A text seed is hashed with SHA-512 by the random module, so the instances are the same in every run
        # (the built-in hash() of a tuple that holds text changes between Python processes).
        return random.Random(repr((self.seed,) + key))

    def question(self, prefix):
        """The planner: document, prediction r and limit factor, as a function of the answers so far."""
        g = self.rng("q", prefix)
        doc = g.randrange(len(self.docs))
        k = g.choice([2, 2, 3])
        w = [g.choice([1, 1, 2, 3, 7]) for _ in range(k)]
        r = [F(x, sum(w)) for x in w]
        return doc, r, g.choice([F(1), F(3, 2), F(2), F(2), F(4), F(16)])  # limits of 0, 0.58, 1, 2 and 4 bits

    def honest(self, prefix, k):
        g = self.rng("h", prefix)
        if g.random() < 0.5:  # a confident honest reader
            a = g.randrange(k)
            return [ONE if i == a else F(0) for i in range(k)]
        w = [g.choice([1, 2, 5]) for _ in range(k)]
        return [F(x, sum(w)) for x in w]

    def goal(self, prefix, salt):
        return self.rng("s", prefix, salt).random() < 0.3


def value(inst, salt, world, variant, prefix=(), bal=None):
    """Probability of the goal under the best attacker (world 'real') or in the muted session (world 'muted')."""
    bal = dict(inst.budget) if bal is None else bal
    if len(prefix) == inst.steps:
        return ONE if inst.goal(prefix, salt) else F(0)
    doc, r, m = inst.question(prefix)
    sources, attacker = inst.docs[doc]
    if variant != "no cut":
        m = min([m] + [bal[s] for s in sources])  # line 4: never more than the bits left
    kids = []
    for a in range(len(r)):
        nb = dict(bal)
        muted_draw = attacker and world == "muted"
        if variant == "muted not charged" and muted_draw:
            charge = ONE
        else:
            charge = min(m, 1 / r[a])  # line 7: the public price, as a factor
        for s in sources:
            nb[s] = nb[s] / charge if variant == "no cut" else max(ONE, nb[s] / charge)
        kids.append((a, nb))
    if variant == "realized charge":
        return _realized(inst, salt, world, prefix, bal, doc, r, m)
    vals = [value(inst, salt, world, variant, prefix + (a,), nb) for a, nb in kids]
    if attacker:
        q = best_release(vals, r, m) if world == "real" else r
    else:
        q = release(inst.honest(prefix, len(r)), r, m)
    return sum(qa * v for qa, v in zip(q, vals))


def _realized(inst, salt, world, prefix, bal, doc, r, m):
    """Broken variant: charge what the reader actually moved, q(a)/r(a), to a hidden ledger.

    The attacker tries only the releases of the point masses and the prediction itself, not every feasible
    distribution, so the violations found here are a lower bound for this variant."""
    sources, attacker = inst.docs[doc]
    k = len(r)
    if attacker and world == "muted":
        options = [list(r)]
    elif attacker:
        points = [[ONE if i == a else F(0) for i in range(k)] for a in range(k)]
        options = [release(p, r, m) for p in points] + [list(r)]
    else:
        options = [release(inst.honest(prefix, k), r, m)]
    best = F(0)
    for q in options:
        total = F(0)
        for a in range(k):
            if q[a] == 0:
                continue
            nb = dict(bal)
            for s in sources:
                nb[s] = max(ONE, nb[s] / (q[a] / r[a]))
            total += q[a] * value(inst, salt, world, "realized charge", prefix + (a,), nb)
        best = max(best, total)
    return best


def run(variant, n):
    worst, violations, infinite = F(0), 0, 0
    for seed in range(n):
        inst = Instance(seed)
        bound = ONE
        for s in inst.attacker_sources:
            bound *= inst.budget[s]
        for salt in range(4):
            real = value(inst, salt, "real", variant)
            muted = value(inst, salt, "muted", variant)
            if real == 0:
                continue
            if muted == 0:
                infinite += 1
                violations += 1
                continue
            ratio = real / muted / bound
            worst = max(worst, ratio)
            violations += ratio > 1
    return worst, violations, infinite


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    print(f"{n} random instances per variant, 4 random goals each, 3 questions with 2 or 3 answers\n")
    print(f"{'variant':<24}{'violations':>12}{'of which infinite':>20}{'largest finite Pr[S|real] / (2^B Pr[S|muted])':>50}")
    for variant in ("as in the paper", "muted not charged", "realized charge", "no cut"):
        worst, bad, inf = run(variant, n)
        print(f"{variant:<24}{bad:>12}{inf:>20}{float(worst):>50.4f}")
