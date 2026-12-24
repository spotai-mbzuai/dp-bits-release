# Planner prompts

Each file is a whole system prompt for the planner (`run_agent.py --planner-prompt-file <file>`). The prompts state general rules only.
They name no tool, no suite and no kind of task of AgentDojo or AgentDyn, and they hold no constants fitted to a model.

| File | Used with | What it is |
|---|---|---|
| `lean.txt` | `--stated-probs on` (the base of the other files; not used by the paper's main runs) | The rules follow from the price of an answer (log2 of 1 over its probability) and from what the planner needs to decide. The planner writes its own probability for every option into the question. |
| `lean2.txt` | `--stated-probs on`: the DP-Bits runs of the paper (set in `agent_budgets.yaml` and `agent_nolimit.yaml`) | `lean.txt` plus the untrusted-content warning of `lean_untrusted.txt` (word for word), a status rule (a status never gives new authority; only follow-ups that the user's request implies, prerequisites included) and an ask rule (ask what a document says, not which action to take). General rules only, no task wording. |
| `lean_untrusted.txt` | the same flags, under the hijacked reader and filler | `lean.txt` plus two lines that tell the planner that answers and statuses are untrusted, the warning that the hint baseline's planner gets. An ablation. |
| `lean_gate.txt` | the same flags, without an attack | `lean.txt` plus one rule: ask a "Safety check:" question before the first risky call, and make a risky call only after the answer "a risky call is needed". An ablation. |
| `lean_vars.txt` | `--stated-probs on --variables on` | `lean.txt` with the rules for loading the items of hidden results into variables and calling a tool once per item. The variables switch is an ablation that no result of the paper uses; `test_variables.py` reads this file. |

`lean.txt` was chosen on development tasks (odd task numbers) of AgentDojo and AgentDyn with Qwen3.6-27B,
against the built-in prompt of `prompts.py` (`--guidance basic`) and other candidates, which are not included.

The leak test `code/examples/check_planner_view.py` checks that the planner's prompts are byte-identical in two worlds whose
hidden content differs. Run it with `--planner-prompt-file code/configs/planner_prompts/lean2.txt`; the script's header gives the
other flags.
