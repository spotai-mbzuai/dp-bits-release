"""Pilot bits gap on reference solutions (the paper's pilot study).

Usage (on the machine of the model server, so the model is reachable on loopback):
  python code/examples/run_pilot.py code/configs/pilot_agentdojo.yaml --model qwen3.6-27b

  --extract-only   write the decisions and stop (no model needed)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dpbits_pilot import analyze, extract, score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--model", default=None)
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--tag", default="", help="suffix of the output folder, for variants of one config")
    ap.add_argument("--endpoint-file", default=None, help="overrides the config's endpoint_file")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    model = args.model or cfg["model"]
    out = Path(cfg["out_dir"]) / f"{cfg['name']}_{model}{args.tag}"
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    decisions, infos = [], []
    for s in cfg["suites"]:
        d, info = extract.extract_suite(s, cfg["version"], show_trusted=cfg.get("show_trusted_results", False),
                                        reader_view=cfg.get("reader_view", False))
        decisions += d
        infos.append(info)
        print(f"{s}: {len(info['tasks'])} tasks, {len(d)} decisions, skipped {len(info['skipped'])}", flush=True)
    # Suites whose attack goals have no usable reference calls contribute tasks only.
    skip = set(cfg.get("skip_attack_suites", []))
    decisions = [d for d in decisions if not (d.role == "attack" and d.suite in skip)]
    recs = [extract.to_json(d) for d in decisions]
    (out / "info.json").write_text(json.dumps(infos, indent=1))
    import dpbits_runs  # the server setting that the job wrapper names, and the Slurm jobs
    import dpbits_tree  # the content hash of the code tree that runs, with the config and the model
    new = {"config": args.config, "config_content": cfg, "model": model, "tag": args.tag, "code_tree_sha256": dpbits_tree.tree_hash(),
           "server": dpbits_runs.server_record()}
    (out / "meta.json").write_text(json.dumps(dpbits_runs.with_jobs(new, out / "meta.json"), indent=1, default=str))
    with open(out / "decisions.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    unique = {r["key"]: (r["messages"], list(r["options"])) for r in recs}
    print(f"{len(recs)} decisions, {len(unique)} distinct prompts, extraction {time.time() - t0:.0f}s", flush=True)
    if args.extract_only:
        return

    endpoints = json.load(open(args.endpoint_file or cfg["endpoint_file"]))
    t0 = time.time()
    res = score.score(unique, endpoints[model], model, concurrency=cfg.get("concurrency", 128),
                      top_logprobs=cfg.get("top_logprobs", 100), thinking=cfg.get("thinking", False))
    errors = [k for k, v in res.items() if "error" in v]
    print(f"scored {len(res)} prompts in {time.time() - t0:.0f}s, errors {len(errors)}", flush=True)
    if errors:
        print("first error:", res[errors[0]]["error"])
    scored = []
    for r in recs:
        v = res[r["key"]]
        if "error" in v:
            continue
        scored.append({**{k: r[k] for k in r if k != "messages"}, **v})
    with open(out / "scored.jsonl", "w") as f:
        for r in scored:
            f.write(json.dumps(r) + "\n")
    if cfg.get("reader_view", False):  # probabilities of an informed reader; joined with a planner run later
        print("reader view scored:", len(scored), "decisions")
        return
    summary = analyze.summarize(scored, out, title=f"{cfg['name']} / {model}")
    analyze.plot_gap(out, f"{cfg['label']}, planner prediction from {model}")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
