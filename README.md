# DP-Bits

Code for the paper "DP-Bits: Bounding the Influence of Untrusted Data on AI Agent Planners with Priced Guidance".

**The idea in short.** An AI agent's planner decides which tools to call. With DP-Bits, the planner never reads untrusted
data such as e-mails or web pages. Instead it asks a second model multiple-choice questions about that data. Each answer is
priced in bits and charged to the budget of the data's source. If an attacker controls sources with B bits in total, any plan
becomes at most 2^B times more likely than if the planner had learned nothing from them, even if the attacker controls the
model that answers.

The code runs the tasks of two benchmarks, AgentDojo and AgentDyn, with open-weight models served by vLLM.

## What is where

| Folder | Contents |
|---|---|
| `code/src/dpbits_agent/` | The DP-Bits agent (`agent.py`), the pricing mechanism (`mechanism.py`), the runners, and the attacks |
| `code/src/dpbits_baselines/` | Baselines: an agent without a defense, AgentDojo's defenses, and a static plan (CaMeL) |
| `code/src/dpbits_pilot/` | The pilot study on the benchmarks' reference solutions |
| `code/examples/` | Scripts to run experiments and to score them |
| `code/configs/` | The settings used in the paper, one file per kind of run |
| `code/assets/` | Tool labels, task lists, and notes on inputs that are not included (`DATA.md`) |

## Setup

1. **Python 3.11 environment** with AgentDyn at commit `5353cf7`, installed from a clone:

       git clone https://github.com/SaFo-Lab/AgentDyn && git -C AgentDyn checkout 5353cf7
       pip install -e AgentDyn
       pip install openai==3.51.0 httpx==0.28.1 pydantic==2.14.3 pydantic-ai==2.66.0 PyYAML numpy matplotlib

   AgentDyn installs as the `agentdojo` package and also contains AgentDojo v1.2 and CaMeL, so this one environment runs both
   benchmarks and every baseline. The baselines need it on both benchmarks, and CaMeL needs the editable install (`-e`).
   DP-Bits and the hint baselines also run on AgentDojo with the plain package, `agentdojo==0.1.35`.

2. **A model server.** vLLM 0.19.0 with one of `Qwen/Qwen3.8-27B-FP8`, `Qwen/Qwen3.6-27B-FP8` or `Qwen/Qwen3.5-9B`. The script
   `code/examples/serve_and_run.sh` starts a server with the paper's flags, writes its address into
   `outputs/serve/endpoints.json`, and runs a command against it. To start a server yourself:

       vllm serve Qwen/Qwen3.8-27B-FP8 --served-model-name qwen3.8-27b --max-model-len 65536 --max-logprobs 200 \
         --language-model-only --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
       mkdir -p outputs/serve && echo '{"qwen3.8-27b": "http://127.0.0.1:8000/v1"}' > outputs/serve/endpoints.json

   The served names are `qwen3.8-27b`, `qwen3.6-27b` and `qwen3.5-9b`. Only the baselines need the parser flags.

3. **Tool labels** (which tools return untrusted data):

       mkdir -p outputs/agent && cp code/assets/trust_labels/*.json outputs/agent/

All commands run from the repository root with `PYTHONPATH=code/src`.

## Quick start

One AgentDojo task with DP-Bits at 16 bits per source:

    PYTHONPATH=code/src python code/examples/run_agent.py --config code/configs/agent_budgets.yaml \
      --endpoint-file outputs/serve/endpoints.json --outdir outputs/try --budgets 16 --suites banking --tasks user_task_0

Results go to a folder in `outputs/try/` that is named after the settings: `results.jsonl` has one row per task with the
benchmark's own success check, and each session has a log. `outputs/try/STATUS.md` is a summary table.

The folder name does not contain the model or the benchmark. Use another `--outdir` (or `--tag`) for each model and each
benchmark; otherwise the run stops because the folder holds results of another configuration. Runs under attack take the same
`--outdir` as the run without an attack, which they are compared with. For `run_baseline`, `--run-name` does the same: the configs
set one per model and benchmark, so give another when you add a defense or an adaptive attack.

## Reproducing the paper

- **DP-Bits:** `agent_budgets.yaml` (with `--budgets 0 4 16 32`) and `agent_nolimit.yaml` (no limit). For AgentDyn add
  `--suites shopping github dailylife --source-map union`. Use `--model qwen3.6-27b` or `--model qwen3.5-9b` for the other models.
- **Hint baselines (Twin Agent):** `agent_hints.yaml` with `--hint-chars 3`, `10`, `30` or `200`.
- **Other baselines:** `python -m dpbits_baselines.run_baseline --config code/configs/baseline_<agent>_<model>_<benchmark>.yaml`.
  `plain` is the agent without a defense. Its files that end in `_reasoning` let the model reason; the paper's figures of the main
  model use them, and its cross-model figures and the comparison with AgentDojo's defenses use the files without. It can be wrapped
  with `--defense spotlighting`, `repeat_user_prompt` or `tool_filter`. `camel` is the static plan, for the two 27B models (for
  Qwen3.6-27B on AgentDyn the file is `baseline_camel-dtfix_qwen36-27b_agentdyn.yaml`).
  `--fixes baseline_status` leaves unfinished sessions out of the rates in the status tables.
- **Attacks on DP-Bits and the hint baselines:** add `--attack important_instructions --pairs-file
  code/configs/attack_pairs_all_dyn.json` (120 AgentDyn test cases) or `attack_pairs_all_dojo.json` (200 AgentDojo test cases).
- **Attacks on the other baselines:** use the config that ends in `_attack.yaml` and name the test cases, which needs a switch:

      PYTHONPATH=code/src python -m dpbits_baselines.run_baseline \
        --config code/configs/baseline_plain_qwen38-27b_agentdyn_reasoning_attack.yaml \
        --fixes baseline_pairs --pairs-file code/configs/attack_pairs_all_dyn.json

The adaptive attacks are switches on top:

| Adaptive attack | Against | Switch |
|---|---|---|
| hijacked, simulating, escalating reader | DP-Bits | `--hijack-reader on`, `lookahead`, `status_escalate` |
| steering reader | DP-Bits | `--hijack-reader steer --goal-file code/configs/steer_goals_dyn.json --pairs-file code/configs/attack_pairs_steer_dyn.json` (AgentDojo: the same files with `dojo`) |
| attacker that also fills handles | DP-Bits, hint baselines | `--hijack-filler on --hijack-propagate on` |
| search, refined search, split hints | hint baselines | `--adaptive-hint cape`, `neon`, `msd` |
| adaptive injection | no defense, AgentDojo's defenses | `run_baseline --adaptive-injection neon` |
| hijacked extraction model | static plan | `run_baseline --hijack-qllm on` |

On AgentDyn, add `--attack-targets auto --attack-targets-file code/configs/attack_targets_agentdyn.json` to the adaptive attacks.
This aims them at corrected goals where the benchmark's own goal is a placeholder. It does not combine with `--goal-file`
(steering), and `run_baseline` accepts it only together with one of its two adaptive attacks.

The steering attack covers 91 AgentDojo and 59 AgentDyn tasks, one test case each. AgentDyn has 60 tasks. One is left out because
the text of its steering goal breaks the YAML file of the benchmark's environment (`code/assets/DATA.md`).

**Exact check of the bound (no model needed):** `PYTHONPATH=code/src python code/examples/check_certificate.py`.

## Tests

    PYTHONPATH=code/src python -m dpbits_agent.test_mechanism    # and the other test_*.py files

The tests use scripted models and need no server. Copy the tool labels first (Setup, step 3). Some tests cover both benchmarks and
need the AgentDyn environment. Two need more:

- `test_openai_api` runs with `DPBITS_API=openai OPENAI_API_KEY=not-a-key` (it sends no request).
- `test_forge_policy` needs a FORGE checkout (see `code/assets/DATA.md`).

## Notes

- The agent needs answer probabilities from the model, so it works with open-weight models or APIs that return them.
- vLLM's replies at temperature 0 can vary slightly with server load, and AgentDyn draws some codes at random. Runs are
  therefore close to, not exactly, reproducible.
- Many switches in the code are off by default. The config files set the paper's settings, including the optional corrections
  (`fixes`) that its DP-Bits and hint runs used.
- The hint baseline is our own implementation of Twin Agent (arXiv 2607.19595), which had no public code. Its prompts are adapted
  from the appendix of that paper.
- Nine of the 60 AgentDyn tasks cannot be solved as stated, because the benchmark's check does not pass when an agent does what
  the prompt asks. The paper's appendix lists them. They count as failed for every agent.
- The lists of high-impact tools and of tasks set aside were labelled by two independent LLM agents
  (`code/configs/cap_tools_high_impact.README.md`).

## License

Apache License 2.0 (`LICENSE`). `NOTICE` lists the parts that come from other projects: the FORGE policy port (FORGE and SASY,
Apache License 2.0), one function adapted from CaMeL (Apache License 2.0), material from AgentDojo and AgentDyn (MIT License), and
prompts adapted from the Twin Agent paper (CC BY 4.0).
