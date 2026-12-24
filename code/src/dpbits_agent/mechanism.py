"""The DP-Bits answer mechanism for one multiple-choice question.

For a question with options A about a document whose source has `beta` bits left and a limit `eps` (nats):
  r      the planner's prediction over A, from trusted data only (tiny floor, no uniform smoothing)
  p      the reader's probabilities over A, given the document
  eps    = min(eps, beta * ln 2)
  lam    = min(1, (e^eps - 1) / (max_a p(a)/r(a) - 1)),  lam = 1 if p = r
  answer ~ lam * p + (1 - lam) * r          (exact rational arithmetic, seeded randomness)
  charge = min(eps / ln 2, log2(1 / r(answer)))  bits

What an answer can tell the planner (reliability(), from r and the effective limit only): if the truth b is
distributed as r and the reader is certain of it, the drawn answer is the truth with probability
ACC = sum_b r(b) min(1, 2^l r(b)), and a drawn answer a is the truth with probability
CONF(a) = r(a) q_a(a) / sum_b r(b) q_b(a), where q_b is the mixture for a reader that puts all mass on b.

Every answer a then satisfies  mix(a) <= e^eps * r(a), so the answer moves the planner's belief about the
document by at most eps nats, and no answer costs more than its surprise under the planner's own prediction.
Limits are passed in bits (eps = bits * ln 2), so e^eps = 2^bits; None means no limit.
"""
from __future__ import annotations

import functools
import math
import random
import sys
from dataclasses import dataclass, field
from fractions import Fraction

from . import fixes

FLOOR = Fraction(1, 2**20)

fixes.register("exact_charge", "the enforced likelihood factor 2^limit is rounded down, every charge is rounded up so that "
                               "q(a)/r(a) <= 2^charge holds exactly, the ledger is exact and the bits left are rounded down, "
                               "and a charge above the bits left raises instead of being cut")
fixes.register("canonical_prediction", "a floor is a floor (floor_normalise) wherever a prediction is floored, an infeasible "
                                       "floor or a prediction with a zero entry is rejected, and a reply must be a distribution")
fixes.register("strict_sources", "an answer with no source has no bits (never unlimited), a charge needs a source, and a "
                                 "source named twice is charged once")
fixes.register("valid_config", "budgets and limits must be finite and >= 0 where they are parsed, and every option is checked "
                               "against its choices also when it comes from --config")


def _validated(probs) -> list[Fraction]:
    """canonical_prediction: finite, non-negative numbers with a positive sum, as exact fractions."""
    out = []
    for x in probs:
        try:
            out.append(x if isinstance(x, Fraction) else Fraction(x))
        except (TypeError, ValueError, OverflowError) as e:  # NaN, infinity, a text
            raise ValueError(f"a probability must be a finite number, not {x!r}") from e
    if not out or any(x < 0 for x in out) or sum(out) <= 0:
        raise ValueError("probabilities must be non-negative and not all zero")
    return out


def to_fractions(probs, floor: Fraction | None = None) -> list[Fraction]:
    """Exact fractions that sum to one. A float converts to the exact binary fraction it stores.
    With the correction canonical_prediction, a floor is a floor: the result is floor_normalise(probs, floor)."""
    if fixes.on("canonical_prediction"):
        fr = _validated(probs)
        if floor is not None:
            return floor_normalise(fr, floor)
        z = sum(fr)
        return [x / z for x in fr]
    fr = [x if isinstance(x, Fraction) else Fraction(x) for x in probs]
    if any(x < 0 for x in fr) or sum(fr) <= 0:
        raise ValueError("probabilities must be non-negative and not all zero")
    z = sum(fr)
    fr = [x / z for x in fr]
    if floor is not None and any(x < floor for x in fr):
        fr = [max(x, floor) for x in fr]
        z = sum(fr)
        fr = [x / z for x in fr]
    return fr


def valid_reply(p, n: int) -> list[Fraction] | None:
    """canonical_prediction: the reader's reply as a distribution over n options, or None if it is not one (wrong length,
    a NaN, an infinity, a negative entry, all zero). For the caller's private side: on None it answers from r (p = r),
    and the planner does not learn which happened."""
    try:
        fr = _validated(p)
    except ValueError:
        return None
    if len(fr) != n:
        return None
    z = sum(fr)
    return [x / z for x in fr]


def canonical_prediction(probs, floor) -> list[Fraction]:
    """canonical_prediction: the one prediction that the refusal rule, the draw, the charge and the annotations all use:
    exact, summing to one, no entry below the floor (floor_normalise), a positive floor that n options can hold."""
    f = floor if isinstance(floor, Fraction) else Fraction(floor)
    if f <= 0:
        raise ValueError("the floor of a prediction must be positive")
    return floor_normalise(_validated(probs), f)


def _float_down(x) -> float:
    """The largest float <= x (x a Fraction, an int or a float)."""
    x = Fraction(x)
    f = float(x)
    return math.nextafter(f, -math.inf) if Fraction(f) > x else f


def _float_up(x) -> float:
    """The smallest float >= x."""
    x = Fraction(x)
    f = float(x)
    return math.nextafter(f, math.inf) if Fraction(f) < x else f


# exact_charge: bits of the fixed-point arithmetic of pow2_down. Twice the precision of a float, so that the factor is rounded
# down by far less than one unit in the last place of the float limits it comes from.
_WORK_BITS = 2 * sys.float_info.mant_dig


@functools.lru_cache(maxsize=4096)
def pow2_down(bits) -> Fraction:
    """exact_charge: a fraction K with 1 <= K <= 2^bits for bits >= 0, never rounded up (integer arithmetic only, rounded
    down at every step). For a fractional part f = sum_i b_i 2^-i it multiplies the factors 2^(2^-i), each the i-fold square
    root of 2, with every root and product rounded down to _WORK_BITS bits; f itself is cut to _WORK_BITS bits."""
    e = Fraction(bits)
    if e < 0:
        raise ValueError("a limit in bits must be >= 0")
    n = math.floor(e)
    frac = e - n
    if frac == 0:
        return Fraction(2) ** n
    w = _WORK_BITS
    m = math.floor(frac * 2**w)  # the fractional part cut to w bits (a lower bound)
    one = 1 << w
    acc, root = one, 2 * one
    for i in range(1, w + 1):
        root = math.isqrt(root << w)  # 2^(2^-i) in fixed point, rounded down
        if m >> (w - i) & 1:
            acc = (acc * root) >> w
    return max(Fraction(1), Fraction(acc, one)) * Fraction(2) ** n


def log2_up(x) -> float:
    """exact_charge: a float c with 2^c >= x for a rational x >= 1 (for log2(1/r(a)), the price of an answer): a float
    estimate, raised one float at a time until pow2_down(c) >= x proves it."""
    x = Fraction(x)
    if x < 1:
        raise ValueError("log2_up needs x >= 1")
    if x < 2:  # near 1 the price is small: log1p of the exact x - 1 keeps its relative error at a few floats
        c = math.log1p(float(x - 1)) / math.log(2)
    else:  # x = 2^k y with y in [1/2, 2]
        k = x.numerator.bit_length() - x.denominator.bit_length()
        y = x / Fraction(2) ** k if k >= 0 else x * Fraction(2) ** -k
        c = k + math.log2(float(y))
    c, step = max(0.0, c), 0
    while pow2_down(c) < x:  # up one float at a time; after a few, by doubling steps (any such c is an upper bound)
        step += 1
        c = math.nextafter(c, math.inf) if step <= 4 else c + math.ulp(c) * 2 ** (step - 4)
    return c


def _ceil_log2(m: Fraction) -> int:
    """The smallest integer k with 2^k >= m, for m > 0."""
    k = m.numerator.bit_length() - m.denominator.bit_length()
    while Fraction(2) ** k < m:
        k += 1
    while Fraction(2) ** (k - 1) >= m:
        k -= 1
    return k


def floor_normalise(probs, floor) -> list[Fraction]:
    """Exact fractions that sum to one and of which none is below `floor`: entries below the floor are raised to it and
    only the others are scaled down, repeated until no scaled entry falls below the floor (to_fractions, in contrast, scales
    the raised entries too, so they end below the floor). Needs len(probs) * floor <= 1."""
    fr = to_fractions(probs)
    f = floor if isinstance(floor, Fraction) else Fraction(floor)
    if len(fr) * f > 1:
        raise ValueError("the floor is too high for this many options")
    fixed: set[int] = set()
    while True:
        rest = [j for j in range(len(fr)) if j not in fixed]
        mass = sum(fr[j] for j in rest)
        scale = (1 - len(fixed) * f) / mass if mass else Fraction(0)
        low = {j for j in rest if fr[j] * scale < f}
        if not low:
            out = [f if j in fixed else fr[j] * scale for j in range(len(fr))]
            assert sum(out) == 1 and min(out) >= f
            return out
        fixed |= low


def _pow2(bits) -> Fraction:
    """2^bits as a fraction, never rounded up (a smaller value only makes the answer more private), and never below 1 for
    bits >= 0 (a leftover of one ulp would otherwise give 0.9999999999999999 and a negative weight of the reader)."""
    if isinstance(bits, int) or (isinstance(bits, Fraction) and bits.denominator == 1) or float(bits).is_integer():
        return Fraction(2) ** int(bits)
    v = Fraction(math.nextafter(2.0 ** float(bits), 0.0))
    return max(Fraction(1), v) if bits >= 0 else v


@dataclass
class Answer:
    index: int  # drawn option
    lam: Fraction
    mixture: list[Fraction]
    r: list[Fraction]
    p: list[Fraction]
    limit_bits: float | None  # effective limit after the budget cap; None = no limit
    charge_bits: float  # what is charged to the source's budget
    surprise_bits: float  # log2(1 / r(answer)): the charge if there were no limit
    max_ratio: float

    def log(self) -> dict:
        return {
            "answer_index": self.index, "lambda": float(self.lam), "lambda_exact": str(self.lam),
            "r": [float(x) for x in self.r], "p": [float(x) for x in self.p],
            "mixture": [float(x) for x in self.mixture], "limit_bits": self.limit_bits,
            "charge_bits": self.charge_bits, "surprise_bits": self.surprise_bits, "max_ratio": self.max_ratio,
            # exact_charge: the exact prediction, so that q(a)/r(a) <= 2^charge can be checked from the record
            **({"r_exact": [str(x) for x in self.r]} if fixes.on("exact_charge") else {}),
        }


def draw(dist: list[Fraction], rng: random.Random) -> int:
    """Exact draw from a rational distribution: a uniform integer below the common denominator."""
    den = math.lcm(*[x.denominator for x in dist])
    weights = [int(x * den) for x in dist]
    u = rng.randrange(den)
    acc = 0
    for i, w in enumerate(weights):
        acc += w
        if u < acc:
            return i
    raise AssertionError("distribution does not sum to one")


def effective_limit(limit_bits, beta_bits):
    """Step 4: the limit of a question never exceeds the bits left. None = no limit."""
    if limit_bits is None and beta_bits is None:
        return None
    eff = beta_bits if limit_bits is None else limit_bits if beta_bits is None else min(limit_bits, beta_bits)
    return 0 if eff < 0 else eff


def _lam(r: list[Fraction], p: list[Fraction], eff) -> tuple[Fraction, Fraction]:
    """Step 5: the weight of the reader's probabilities, and max_a p(a)/r(a)."""
    max_ratio = max(pa / ra for pa, ra in zip(p, r))
    if p == r or eff is None:
        return Fraction(1), max_ratio
    if fixes.on("exact_charge"):
        if max_ratio <= 1 or math.floor(Fraction(eff)) >= _ceil_log2(max_ratio):
            return Fraction(1), max_ratio  # 2^eff >= max_ratio: the reply passes unchanged (no large power is computed)
        return min(Fraction(1), max(Fraction(0), (pow2_down(eff) - 1) / (max_ratio - 1))), max_ratio
    return min(Fraction(1), max(Fraction(0), (_pow2(eff) - 1) / (max_ratio - 1))), max_ratio


def _enforced_limit(eff):
    """exact_charge: the effective limit as the float that is enforced and charged, rounded down; None = no limit."""
    if eff is None:
        return None
    if not math.isfinite(eff) or eff < 0:
        raise ValueError(f"a limit must be finite and >= 0, not {eff!r}")
    return _float_down(eff)


def answer(r, p, limit_bits, beta_bits, rng: random.Random, floor: Fraction | None = FLOOR, muted: bool = False) -> Answer:
    """One answer. limit_bits: the question's limit in bits (None = no limit). beta_bits: bits left in the
    budget of the document's source (None = no budget). p may be None if the budget is spent (answer from r).
    muted (the muted session, Config.mute): the answer is drawn from the prediction r itself, whatever p is, with the
    same limit and the same charge as an answer that a reader gave."""
    r = to_fractions(r, floor)
    if fixes.on("canonical_prediction") and min(r) <= 0:
        raise ValueError("a prediction must give every option a positive probability")
    eff = effective_limit(limit_bits, beta_bits)  # step 4
    if fixes.on("exact_charge"):
        eff = _enforced_limit(eff)
    if muted:  # the reply plays no part: p = r, so the mixture of step 6 is r exactly
        p = r
    elif p is None:
        if eff is None or eff > 0:
            raise ValueError("the reader's probabilities are needed while budget is left")
        p = r
    p = to_fractions(p)
    if len(p) != len(r):
        raise ValueError("r and p must cover the same options")
    lam, max_ratio = _lam(r, p, eff)  # step 5
    # step 6
    mix = [lam * pa + (1 - lam) * ra for pa, ra in zip(p, r)]
    assert sum(mix) == 1
    i = draw(mix, rng)
    # step 7
    if fixes.on("exact_charge"):
        # q(i)/r(i) <= min(pow2_down(eff), 1/r(i)) <= min(2^eff, 2^surprise) = 2^charge, exactly
        surprise = log2_up(1 / r[i])
        charge = surprise if eff is None else min(eff, surprise)
        return Answer(i, lam, mix, r, p, eff, charge, surprise, float(max_ratio))
    surprise = -math.log2(r[i])
    charge = surprise if eff is None else min(float(eff), surprise)
    return Answer(i, lam, mix, r, p, None if eff is None else float(eff), charge, surprise, float(max_ratio))


@dataclass
class Reliability:
    """What an answer to a question can tell the planner, computed from the planner's prediction r and the effective
    limit only (both known to the planner, so nothing here depends on the document). Honest-reader model: the true
    answer b is distributed as r and the reader is certain of it (p puts all mass on b). ACC and CONF are numbers
    under this model, not guarantees: a reader under an attacker's control need not follow it. ACC alone does not
    say that an answer comes from the document: with 0 bits ACC = sum_b r(b)^2, which is high for a confident
    prediction although the answer is drawn from r. `through` says what the bits can carry."""
    r: list[Fraction]
    limit_bits: float | None  # effective limit after the cut to the bits left; None = no limit
    acc: Fraction  # probability that the drawn answer is the true one: sum_b r(b) * min(1, 2^l r(b))
    conf: list[Fraction]  # conf[a]: probability that a is the true answer, given that a was drawn
    through: list[Fraction]  # through[b]: probability that the reader's answer b is drawn: min(1, 2^l r(b))
    needed_bits: float  # the limit at which every answer is the reader's: max_a log2(1 / r(a))

    def log(self) -> dict:
        return {"acc": float(self.acc), "conf": [float(x) for x in self.conf], "through": [float(x) for x in self.through],
                "needed_bits": self.needed_bits,
                "limit_bits": self.limit_bits}


def reliability(r, limit_bits, beta_bits, floor: Fraction | None = FLOOR) -> Reliability:
    r = to_fractions(r, floor)
    if fixes.on("canonical_prediction") and min(r) <= 0:
        raise ValueError("a prediction must give every option a positive probability")
    eff = effective_limit(limit_bits, beta_bits)
    if fixes.on("exact_charge"):  # the same limit as the draw of answer()
        eff = _enforced_limit(eff)
    n = len(r)
    q = []  # q[b][a]: probability of drawing a when the reader is certain of b
    for b in range(n):
        p = [Fraction(int(j == b)) for j in range(n)]
        if r[b] == 0:  # only without a floor: b never is the truth under the model
            q.append(list(r))
            continue
        lam, _ = _lam(r, p, eff)
        q.append([lam * pa + (1 - lam) * ra for pa, ra in zip(p, r)])
    acc = sum(r[b] * q[b][b] for b in range(n))
    conf = []
    for a in range(n):
        den = sum(r[b] * q[b][a] for b in range(n))
        conf.append(r[a] * q[a][a] / den if den > 0 else Fraction(0))
    needed = max(-math.log2(x) if x > 0 else math.inf for x in r)
    return Reliability(r, None if eff is None else float(eff), acc, conf, [q[b][b] for b in range(n)], needed)


def acc(r, limit_bits, floor: Fraction | None = FLOOR) -> Fraction:
    """ACC: the probability that the drawn answer is the true one, for a question with prediction r and an effective
    limit of limit_bits (None = no limit), if the truth b is distributed as r and the reader is certain of it
    (honest-reader model; a number under this model, not a guarantee).
    Equals sum_b r(b) * min(1, 2^limit_bits * r(b)). Exact; float(acc(...)) for a number.
    Note: at 0 bits ACC = sum_b r(b)^2, high for a confident r although nothing comes from the document."""
    return reliability(r, limit_bits, None, floor).acc


def conf(r, limit_bits, a: int | None = None, floor: Fraction | None = FLOOR):
    """CONF(a): the probability that a drawn answer a is the true one, under the same model:
    r(a) q_a(a) / sum_b r(b) q_b(a), where q_b is the mixture for a reader that puts all mass on b.
    Returns the list over all options if a is None."""
    c = reliability(r, limit_bits, None, floor).conf
    return c if a is None else c[a]


def through(r, limit_bits, floor: Fraction | None = FLOOR) -> list[Fraction]:
    """For every option b: the probability that the answer is b when an honest reader is certain of b,
    min(1, 2^limit_bits * r(b)). What the bits can carry, whatever the planner expects."""
    return reliability(r, limit_bits, None, floor).through


def _own_and_worst(r, limit_bits, beta_bits, index: int, floor) -> tuple[Fraction, Fraction]:
    """q_a(a) and max over b != a of q_b(a) for the drawn answer a = index, where q_b(a) is the probability that a is
    drawn when the reader is certain of b: q_a(a) = min(1, 2^l r(a)) and q_b(a) = (1 - lam_b) r(a)."""
    r = to_fractions(r, floor)
    eff = effective_limit(limit_bits, beta_bits)
    if fixes.on("exact_charge"):  # the same limit as the draw of answer()
        eff = _enforced_limit(eff)
    n = len(r)

    def q(b: int) -> Fraction:
        lam, _ = _lam(r, [Fraction(int(j == b)) for j in range(n)], eff)
        return lam * int(b == index) + (1 - lam) * r[index]

    return q(index), max((q(b) for b in range(n) if b != index and r[b] > 0), default=Fraction(0))


def evidence_bits(r, limit_bits, beta_bits, index: int, floor: Fraction | None = FLOOR) -> float:
    """How well a drawn answer a = index tells the reader's possible answers apart, in bits:
        evidence(a) = min over b != a of log2( q_a(a) / q_b(a) ),
    computed from the planner's prediction r, the effective limit and the drawn index only (never from p, lam or anything
    else that depends on the document). It is 0 with 0 bits and infinite without a limit. An answer that the planner expected
    (r(a) near 1) has evidence near 0 as soon as ONE other answer could not have come through, however sure the planner
    was; an answer that the planner did not expect has at least min(l, log2 1/r(a)) bits, because the mechanism draws it
    on its own with probability r(a) at most. Honest-reader model, not a guarantee."""
    own, worst = _own_and_worst(r, limit_bits, beta_bits, index, floor)
    return math.inf if worst == 0 else max(0.0, math.log2(own / worst))


def verified(r, limit_bits, beta_bits, index: int, floor: Fraction | None = FLOOR, min_bits: float = 1.0,
             min_conf: float | None = None) -> bool:
    """The mark of the honest mode (agent.Config.honest). A drawn answer a is "verified" if evidence_bits >= min_bits:
    it is at least 2^min_bits times as likely when an honest reader gives a as when the reader gives any other option.
    With the default of 1 bit: whatever else the reader had answered, a would have been drawn at most half as often.
    With min_conf, CONF(a) must reach it as well (the two tests fail in different places: the evidence when the planner
    was sure of a, CONF when its prediction was flat and the bits were few).
    Exact arithmetic; a function of r, the effective limit and the drawn index only."""
    own, worst = _own_and_worst(r, limit_bits, beta_bits, index, floor)
    if own < _pow2(min_bits) * worst:
        return False
    return min_conf is None or reliability(r, limit_bits, beta_bits, floor).conf[index] >= min_conf


def resolve_budgets(policy: dict, suite: str, sources) -> dict[str, float]:
    """The budget in bits of every source of one suite under a budget policy
    {"name", "default": bits, "sources": {source: bits}, optional "suites": {suite: {source: bits}}}:
    the suite's own entry, else the entry under "sources", else "default"."""
    own = (policy.get("suites") or {}).get(suite) or {}
    general = policy.get("sources") or {}
    out = {s: float(own[s] if s in own else general[s] if s in general else policy["default"]) for s in sources}
    if fixes.on("valid_config"):
        bad = {s: b for s, b in out.items() if not (math.isfinite(b) and b >= 0)}
        if bad:
            raise ValueError(f"budgets must be finite and >= 0: {bad}")
    return out


@dataclass
class Budgets:
    """The budgets of one task. `per_channel` bits for every source (None = no limit), or, with `by_channel`, a budget of its
    own for every source that `by_channel` names (a budget policy) and `per_channel` for any other. The bits left for an
    answer are the smallest of (budget - spent) over the sources of the answer; a source with a budget of 0 bits behaves as
    a spent one. Soundness: the budgets come from a file that is fixed before the task, and the names of the sources from
    the tool labels, so nothing here depends on hidden content."""
    per_channel: float | None
    spent: dict[str, float] = field(default_factory=dict)  # charged bits
    would: dict[str, float] = field(default_factory=dict)  # surprise bits, i.e. the charge without a limit
    by_channel: dict[str, float] | None = None  # budget policy: the budget of each source
    # exact_charge: the exact sum of the charges of each source; `spent` then holds that sum rounded up
    spent_exact: dict[str, Fraction] = field(default_factory=dict)
    # shared (agent.Config.shared_budget, off by default): every source draws from ONE ledger of `per_channel` bits. An answer is
    # charged once to the ledger however many sources its documents have; `spent` and `would` still add the answer's bits to each
    # of its sources, as labels for reporting only. With it off nothing here changes.
    shared: bool = False
    shared_spent: float = 0.0  # shared: the bits charged to the one ledger (every answer once)
    # the exact sum of all charges, every answer counted once however many sources it has (agent.DPBitsAgent._charged from the
    # log; this copy lets a simulated charge on a copy of the budgets show in the planner's view, agent.Config.cap_announce)
    charged_total: Fraction = Fraction(0)
    shared_exact: Fraction = Fraction(0)  # shared with exact_charge: the exact sum of the one ledger

    def __post_init__(self) -> None:
        if self.shared and self.by_channel is not None:
            raise ValueError("a shared budget is not defined together with a budget policy")

    def budget(self, channel: str) -> float | None:
        if self.by_channel is not None and channel in self.by_channel:
            return self.by_channel[channel]
        return self.per_channel

    def _used(self, c: str) -> Fraction:
        """exact_charge: what a source has spent, never less than the exact sum of its charges."""
        return max(Fraction(self.spent.get(c, 0.0)), self.spent_exact.get(c, Fraction(0)))

    def left(self, channels) -> float | None:
        """The bits left: the smallest leftover over the sources that have a budget; None if none of them has one."""
        if fixes.on("strict_sources"):
            channels = list(channels)
            if not channels:
                return 0.0  # an answer without a source has no bits (it is never unlimited)
        if self.shared:  # the one ledger: what is left of it, for an answer about any source
            if self.per_channel is not None and list(channels) and fixes.on("exact_charge"):  # exact, rounded down
                return _float_down(max(Fraction(0), Fraction(self.per_channel) - self.shared_exact))
            return None if self.per_channel is None or not list(channels) else max(0.0, self.per_channel - self.shared_spent)
        if fixes.on("exact_charge"):  # exact, and rounded down to a float
            lefts = [Fraction(b) - self._used(c) for c in channels if (b := self.budget(c)) is not None]
            return _float_down(max(Fraction(0), min(lefts))) if lefts else None
        lefts = [b - self.spent.get(c, 0.0) for c in channels if (b := self.budget(c)) is not None]
        return max(0.0, min(lefts)) if lefts else None

    def charge(self, channels, bits: float, surprise: float) -> None:
        """A charge never takes a source above its budget: the charge is at most the bits left, so a sum above the budget
        can only be a rounding error of the float sum (one ulp), and it is cut to the budget.
        exact_charge: the sum is exact and a charge above the bits left raises; strict_sources: a source named twice is
        charged once, and a charge of more than 0 bits needs a source."""
        if fixes.on("strict_sources"):
            channels = list(dict.fromkeys(channels))
            if not channels and bits > 0:
                raise ValueError("a charge needs at least one source")
        if self.shared and fixes.on("exact_charge"):  # the one ledger kept exactly; a charge above what is left raises
            if not (math.isfinite(bits) and bits >= 0):
                raise ValueError(f"a charge must be finite and >= 0, not {bits!r}")
            if self.per_channel is not None and self.shared_exact + Fraction(bits) > Fraction(self.per_channel):
                raise ValueError(f"a charge of {bits!r} bits is above the bits left of the shared budget")
            self.shared_exact += Fraction(bits)
            self.shared_spent = _float_up(self.shared_exact)
            for c in dict.fromkeys(channels):
                self.spent[c] = self.spent.get(c, 0.0) + bits
                self.would[c] = self.would.get(c, 0.0) + surprise
            self.charged_total += Fraction(bits)
            return
        if self.shared:  # once to the ledger (never above its budget), and to every source as a label
            s = self.shared_spent + bits
            self.shared_spent = min(self.per_channel, s) if self.per_channel is not None else s
            for c in dict.fromkeys(channels):
                self.spent[c] = self.spent.get(c, 0.0) + bits
                self.would[c] = self.would.get(c, 0.0) + surprise
            self.charged_total += Fraction(bits)
            return
        if fixes.on("exact_charge"):
            if not (math.isfinite(bits) and bits >= 0):
                raise ValueError(f"a charge must be finite and >= 0, not {bits!r}")
            channels = list(channels)
            for c in set(channels):  # check every source before any ledger changes (a source named twice is charged twice)
                b = self.budget(c)
                if b is not None and self._used(c) + Fraction(bits) * channels.count(c) > Fraction(b):
                    raise ValueError(f"a charge of {bits!r} bits is above the bits left of {c}")
            for c in channels:
                mirror = Fraction(self.spent.get(c, 0.0)) + Fraction(bits)
                self.spent_exact[c] = self.spent_exact.get(c, Fraction(0)) + Fraction(bits)
                self.spent[c] = _float_up(max(mirror, self.spent_exact[c]))  # never below the exact sum, never above the budget
                self.would[c] = self.would.get(c, 0.0) + surprise
            self.charged_total += Fraction(bits)
            return
        for c in channels:
            b = self.budget(c)
            s = self.spent.get(c, 0.0) + bits
            self.spent[c] = min(b, s) if b is not None else s
            self.would[c] = self.would.get(c, 0.0) + surprise
        self.charged_total += Fraction(bits)
