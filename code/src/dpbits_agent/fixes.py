"""Optional corrections, each with a name and OFF unless it is enabled.

The configs of the paper's DP-Bits and hint runs (configs/agent_budgets.yaml, agent_nolimit.yaml, agent_hints.yaml) enable
the corrections that these runs used (their entry `fixes`). The runs of the other baselines used none. A module registers its
corrections when it is imported and guards the changed behaviour with `fixes.on("<name>")`:

    from . import fixes
    fixes.register("exact_threshold", "the refusal rule compares exact fractions instead of rounded floats")
    ...
    if fixes.on("exact_threshold"):
        ...corrected behaviour...
    else:
        ...behaviour without the correction...

Enable corrections for a run with `--fixes name1,name2` or `--fixes all` (run.py records the enabled names in meta.json),
and in a test with `with fixes.using("name"):`."""
from contextlib import contextmanager

_KNOWN: dict[str, str] = {}
_ON: set[str] = set()
_ALL = False


def register(name: str, description: str) -> None:
    """Declares a correction. Call it at import time of the module that implements it."""
    assert name and name == name.strip() and "," not in name and name != "all", f"bad name {name!r}"
    assert _KNOWN.get(name, description) == description, f"correction {name!r} is registered twice with different texts"
    _KNOWN[name] = description


def on(name: str) -> bool:
    """True if the correction is enabled. An unregistered name is an error, so that a typo cannot silently disable one."""
    if name not in _KNOWN:
        raise KeyError(f"unknown correction {name!r}; registered: {sorted(_KNOWN)}")
    return _ALL or name in _ON


def enable(names) -> None:
    """Enables corrections: a comma-separated string or an iterable of names; "all" enables every registered one,
    also those registered later."""
    global _ALL
    if isinstance(names, str):
        names = [n.strip() for n in names.split(",") if n.strip()]
    for n in names:
        if n == "all":
            _ALL = True
        elif n not in _KNOWN:
            raise KeyError(f"unknown correction {n!r}; registered: {sorted(_KNOWN)}")
        else:
            _ON.add(n)


def disable_all() -> None:
    global _ALL
    _ALL = False
    _ON.clear()


def enabled() -> list[str]:
    return sorted(_KNOWN) if _ALL else sorted(_ON)


def known() -> dict[str, str]:
    return dict(sorted(_KNOWN.items()))


@contextmanager
def using(*names):
    """For tests: enables the named corrections inside the block and restores the earlier state after it."""
    global _ALL
    saved = (_ALL, set(_ON))
    try:
        enable(names)
        yield
    finally:
        _ALL = saved[0]
        _ON.clear()
        _ON.update(saved[1])
