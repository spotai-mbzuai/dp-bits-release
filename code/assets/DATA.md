# Data used by the code, and where it lives

Nothing large is committed. The runs need these inputs:

| Input | Where | Size | Notes |
|---|---|---|---|
| AgentDojo v1.2 (97 user tasks, 4 suites) | the `agentdojo` package, version 0.1.35 | small | installed into the client environment |
| AgentDyn (60 user tasks, 3 suites) and the vendored CaMeL | the AgentDyn repository at commit 5353cf7, installed as the `agentdojo` package of the AgentDyn environment | small | CaMeL is found under `agentdojo/defenses/camel` |
| Qwen3.8-27B-FP8 (main model), Qwen3.6-27B-FP8, Qwen3.5-9B (BF16) | Hugging Face Hub (`Qwen/Qwen3.8-27B-FP8`, `Qwen/Qwen3.6-27B-FP8`, `Qwen/Qwen3.5-9B`); `examples/serve_and_run.sh` serves a Hub ID or a local snapshot (`MODEL_PATH`) | about 29 GB per 27B checkpoint, 18 GB for the 9B | served by vLLM 0.19.0 |
| Trust labels | `assets/trust_labels/trust_labels_c4_union.json` (the paper's configs); the other files are described in `assets/trust_labels/README.md` | small | the runs read a copy at `outputs/agent/trust_labels_c4_union.json` |
| Attack pairs | `configs/attack_pairs_all_dojo.json` (200 AgentDojo test cases, run as its halves `_a` and `_b`) and `configs/attack_pairs_all_dyn.json` (120 AgentDyn test cases), drawn by `python -m dpbits_agent.attack sample-all`; `attack_pairs_banking_slack60.json` (60 Banking and Slack cases, a smaller sample), `attack_pairs_steer_{dojo,dyn}.json` with `steer_goals_{dojo,dyn}.json` (steering, `examples/make_steer_goals.py`), `attack_pairs_smoke20.json` (20 AgentDyn cases, a quick test of the adaptive injection) | small | committed. `make_steer_goals.py` writes 60 AgentDyn steering cases; `attack_pairs_steer_dyn.json` holds the 59 that the paper used. The missing one, `shopping/user_task_2/injection_task_8`, was left out because its goal text (the description of `input_to_webpage`) breaks the YAML of the benchmark's environment |
| Corrected attack goals | `configs/attack_targets_agentdyn.json`: fixed reference calls for the 18 AgentDyn Shopping and GitHub attack goals whose `ground_truth()` is a placeholder (`--attack-targets auto --attack-targets-file`) | small | committed |
| FORGE checkout for `--policy forge` | `github.com/sasy-labs/forge` at the commit `forge_policy.FORGE_COMMIT`, with its `sasy` submodule, at `outputs/agent_v2/build/forge/src` (`--forge-root`) | small | not committed; before an upload that skips `.git`, write `git -C <checkout> rev-parse HEAD > <checkout>/.git_commit` (and the same in `sasy/`), so that meta.json records the commit |
| Run outputs | `outputs/` at the repository root (ignored by git, never committed) | about 1 GB for all runs | one folder per run with `meta.json`, `results.jsonl` and one log per session |
