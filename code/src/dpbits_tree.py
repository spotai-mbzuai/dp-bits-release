"""The content hash of the code tree that runs, written into every run's meta.json as "code_tree_sha256".

The hash is the sha256 of the lines "<sha256 of the file>  <path relative to code/>", one per file, sorted by path, over
every file under code/ except Python caches and the root file TREE_HASH. It is computed when a run starts, from the files on disk, so a run records the
code it actually used. Command line:
python code/src/dpbits_tree.py [--files]."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # code/
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache"}
SKIP_FILES = {"TREE_HASH"}  # the file at the tree's root that records this hash; it cannot be part of it


def tree_files(root: Path = ROOT) -> list[tuple[str, str]]:
    out = []
    for f in root.rglob("*"):
        if f.is_file() and not (SKIP_DIRS & set(f.relative_to(root).parts)) and f.suffix != ".pyc" and f.relative_to(root).as_posix() not in SKIP_FILES:
            out.append((f.relative_to(root).as_posix(), hashlib.sha256(f.read_bytes()).hexdigest()))
    return sorted(out)


def tree_hash(root: Path = ROOT) -> str:
    return hashlib.sha256("".join(f"{h}  {p}\n" for p, h in tree_files(root)).encode()).hexdigest()


_START: str | None = None


def start_hash() -> str:
    """The tree hash when this process first asked for it. The entry points (run.main, run_baseline.main) call it before any
    other work, and meta.json records this value, so that it names the code that the process loaded."""
    global _START
    if _START is None:
        _START = tree_hash()
    return _START


def changed_since_start() -> str | None:
    """The tree hash on disk now if it differs from start_hash (the code changed while the process ran), else None."""
    if _START is None:
        return None
    now = tree_hash()
    return None if now == _START else now


def abort_if_changed(meta_path: Path | None = None) -> None:
    """At the end of a run: if the tree on disk is no longer the one the process started with, write tree_changed and the new
    hash into meta.json (if given) and exit with an error, since the results cannot be tied to one code version."""
    now = changed_since_start()
    if now is None:
        return
    if meta_path is not None and Path(meta_path).exists():
        import json
        m = json.loads(Path(meta_path).read_text())
        m.update({"tree_changed": True, "code_tree_sha256_at_end": now})
        Path(meta_path).write_text(json.dumps(m, indent=1, default=str))
    raise SystemExit(f"ABORT: the code tree changed while this run ran (started {_START[:16]}, now {now[:16]}); "
                     f"meta.json marks tree_changed. Rerun without changing the code meanwhile.")


if __name__ == "__main__":
    if "--files" in sys.argv:
        for p, h in tree_files():
            print(f"{h}  {p}")
    print(tree_hash())
