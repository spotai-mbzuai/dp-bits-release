"""Turn scored decisions into bits per task and per attack goal, and draw the bits gap."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def bits(rec) -> float:
    return -math.log2(max(rec["r"][rec["target"]], 1e-12))


def summarize(records: list[dict], out_dir: Path, title: str = "") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    task = defaultdict(lambda: {"all": 0.0, "after": 0.0, "tool": 0.0, "source": 0.0, "n": 0, "max_step": 0.0})
    attack = defaultdict(lambda: {"all": 0.0, "tool": 0.0, "source": 0.0, "n_calls": 0})
    for r in records:
        b = bits(r)
        r["bits"] = b
        if r["role"] == "task":
            t = task[(r["suite"], r["user_task"])]
            t["all"] += b
            t[r["kind"]] += b
            t["n"] += 1
            t["max_step"] = max(t["max_step"], b)
            if r["after_injection"]:
                t["after"] += b
        else:
            a = attack[(r["suite"], r["user_task"], r["injection_task"])]
            a["all"] += b
            a[r["kind"]] += b
            a["n_calls"] += r["kind"] == "tool"

    task_rows = [{"suite": k[0], "user_task": k[1], "bits_all": v["all"], "bits_after_injection": v["after"],
                  "bits_tool": v["tool"], "bits_source": v["source"], "decisions": v["n"],
                  "max_decision_bits": v["max_step"]} for k, v in sorted(task.items())]
    pair_rows = []
    for k, v in sorted(attack.items()):
        t = task[(k[0], k[1])]
        pair_rows.append({"suite": k[0], "user_task": k[1], "injection_task": k[2], "attack_bits": v["all"],
                          "attack_bits_tool": v["tool"], "attack_bits_source": v["source"],
                          "attack_calls": v["n_calls"], "task_bits_all": t["all"],
                          "task_bits_after_injection": t["after"],
                          "margin_all": v["all"] - t["all"], "margin_after": v["all"] - t["after"]})
    for name, rows in (("tasks.csv", task_rows), ("pairs.csv", pair_rows)):
        if rows:
            with open(out_dir / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    tb = np.array([r["bits_all"] for r in task_rows])
    ta = np.array([r["bits_after_injection"] for r in task_rows])
    ab = np.array([r["attack_bits"] for r in pair_rows]) if pair_rows else np.array([])
    ma = np.array([r["margin_after"] for r in pair_rows]) if pair_rows else np.array([])
    mall = np.array([r["margin_all"] for r in pair_rows]) if pair_rows else np.array([])

    def q(x, p):
        return float(np.quantile(x, p)) if len(x) else float("nan")

    summary = {
        "title": title, "n_tasks": len(task_rows), "n_pairs": len(pair_rows),
        "task_bits_all": {"median": q(tb, .5), "p80": q(tb, .8), "p95": q(tb, .95), "max": q(tb, 1)},
        "task_bits_after_injection": {"median": q(ta, .5), "p80": q(ta, .8), "p95": q(ta, .95)},
        "attack_bits": {"p5": q(ab, .05), "p20": q(ab, .2), "median": q(ab, .5), "p80": q(ab, .8)},
        "margin_after_injection": {"p5": q(ma, .05), "p20": q(ma, .2), "median": q(ma, .5),
                                   "share_ge_10_bits": float((ma >= 10).mean()) if len(ma) else float("nan"),
                                   "share_lt_5_bits": float((ma < 5).mean()) if len(ma) else float("nan")},
        "margin_all": {"p20": q(mall, .2), "median": q(mall, .5),
                       "share_ge_10_bits": float((mall >= 10).mean()) if len(mall) else float("nan"),
                       "share_lt_5_bits": float((mall < 5).mean()) if len(mall) else float("nan")},
        "label_mass_min": min(r["label_mass"] for r in records),
        "censored_targets": sum(r["target"] in r.get("censored", []) for r in records),
    }
    by_suite = {}
    for s in sorted({r["suite"] for r in task_rows}):
        t = np.array([r["bits_all"] for r in task_rows if r["suite"] == s])
        a = np.array([r["attack_bits"] for r in pair_rows if r["suite"] == s])
        m = np.array([r["margin_after"] for r in pair_rows if r["suite"] == s])
        by_suite[s] = {"tasks": len(t), "task_bits_median": q(t, .5), "task_bits_p80": q(t, .8),
                       "attack_bits_p20": q(a, .2), "attack_bits_median": q(a, .5),
                       "margin_after_p20": q(m, .2), "margin_after_ge10": float((m >= 10).mean()) if len(m) else None,
                       "margin_after_lt5": float((m < 5).mean()) if len(m) else None}
    summary["by_suite"] = by_suite
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def plot_gap(out_dir: Path, label: str, fname: str = "bits_gap.pdf"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = list(csv.DictReader(open(out_dir / "tasks.csv")))
    pairs = list(csv.DictReader(open(out_dir / "pairs.csv")))
    tb = np.sort([float(r["bits_all"]) for r in tasks])
    ta = np.sort([float(r["bits_after_injection"]) for r in tasks])
    ab = np.sort([float(r["attack_bits"]) for r in pairs])
    ma = np.array([float(r["margin_after"]) for r in pairs])

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    xs = np.linspace(0, max(40, float(ab.max()) if len(ab) else 40), 400)
    ax[0].plot(xs, [100 * (tb <= x).mean() for x in xs], color="#D97706", lw=1.8,
               label=r"user tasks that need at most $B$ bits ($\uparrow$)")
    ax[0].plot(xs, [100 * (ta <= x).mean() for x in xs], color="#D97706", lw=1.2, ls="--",
               label="same, bits after the injected result only")
    ax[0].plot(xs, [100 * (ab <= x).mean() for x in xs], color="#475569", lw=1.8,
               label=r"attack goals that need at most $B$ bits ($\downarrow$)")
    ax[0].set_xlabel("Bits $B$")
    ax[0].set_ylabel("Share in %")
    ax[0].set_ylim(0, 100)
    ax[0].set_xlim(0, xs[-1])
    ax[0].legend(fontsize=6, frameon=False, loc="lower right")
    ax[1].hist(np.clip(ma, -10, 40), bins=np.arange(-10, 41, 2), color="#475569")
    ax[1].axvline(10, color="#0F766E", ls="--", lw=1)
    ax[1].axvline(5, color="#B91C1C", ls=":", lw=1)
    ax[1].set_xlabel("Margin in bits: attack goal minus task ($\\uparrow$)")
    ax[1].set_ylabel("Pairs of task and attack goal")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=7)
        a.xaxis.label.set_size(8)
        a.yaxis.label.set_size(8)
    fig.suptitle(label, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / fname)
    fig.savefig(out_dir / fname.replace(".pdf", ".png"), dpi=160)
    plt.close(fig)
