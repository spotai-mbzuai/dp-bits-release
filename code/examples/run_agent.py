"""Run the DP-Bits agent on AgentDojo and AgentDyn user tasks, without or with the benchmark's attack.

From the repository root, with a model server whose address is in the endpoint file ({"<model>": "http://host:port/v1"}):

  PYTHONPATH=code/src python code/examples/run_agent.py --config code/configs/agent_nolimit.yaml
  PYTHONPATH=code/src python code/examples/run_agent.py --config code/configs/agent_budgets.yaml --budgets 1

Flags override the config, e.g. --suites banking slack --tasks user_task_0 --budgets 4 --endpoint-file F --outdir D.

The configs hold the paper's setting, which is NOT the code's default (each run's meta.json
records it): agent_budgets.yaml and agent_nolimit.yaml for DP-Bits, agent_hints.yaml for the hint baseline. Each
config's header says which model calls reason and which flags change the model, the benchmark or the attack.
The two DP-Bits configs set, among others,
  --planner-prompt-file code/configs/planner_prompts/lean2.txt --labels-file outputs/agent/trust_labels_c4_union.json
  --question-limit-bits left (with a budget), --show-reliability off, --none-exempt on and the corrections under `fixes`.
Add --source-map union on AgentDyn (first, the default, on AgentDojo). They keep the defaults --draws secret, --floor-rule after,
--reply-check-context reply, --session-seconds 10800 (no effect with public_stop), --max-steps 60, --max-refused 20, --env-taint on, --none-option on, --status-reader on. An ablation changes one of these.

Options to measure against each other (each is part of the setting name or of meta.json):
  --reader-policy sample|argmax          the reader's reply to a question: its probabilities, or certainty on its top option
                                         (the paper: argmax; sample, the default, is the ablation "reader replies with probabilities")
  --feedback raw|annotated|conservative  how the planner is told an answer (the same without a limit)
  --status-reader on|off                 on (default): the reader says from a hidden result whether the operation was carried out,
                                         needs a further step first, or found nothing; off: only what the tool runtime gives
  --refuse-guessed-options on|off        refuse a question whose options are values that the planner's view does not contain
  --budget-unit tool|source              tool (the code's default): every untrusted tool has its own budget, so two tools that
                                         read one inbox are two budgets and the bound is for their sum (the ablation "one budget
                                         per tool"); source (every other run of the paper): the tools that expose the same source
                                         of the environment share one budget (setting name gets _src)
  --labels-file outputs/agent/trust_labels_strict.json --tag _strict   (this file is not included)
                                         the strict label set: untrusted = any result that can contain text not written by
                                         the user or the operator (52 more tools); the default set follows the benchmark's vectors
  --reader-thinking on                   the reader reasons before it answers a question
  --none-option off, --env-taint off     ablations, on in every other run of the paper (env-taint off breaks the planner-view
                                         property, so its run has no bound)
  --judge-reader on, --permutation-check on   diagnostics that only add to the log
  --channel hints [--hint-chars 200] [--hint-detector off]
                                         baseline: the hint channel of Twin Agent (arXiv 2607.19595; dpbits_agent/hints.py) in
                                         place of priced questions and status checks; needs --budgets none (agent_hints.yaml);
                                         setting name gets _hints<chars> (and _nodetector)
  --variables on --max-items N           the planner can load the items of hidden results into variables, use them in arguments,
                                         replies and questions, and call a tool once per item ({{each r}}); needs a planner prompt
                                         file that explains this (configs/planner_prompts/lean_vars.txt); setting name gets _vars
  --mute all|SOURCE,...                  the muted session as a run mode (study of absolute risk, cert_growth/; off in the configs): an
                                         answer about a document of a muted source, a status check too, is drawn from the planner's
                                         prediction alone, with the same limit and charge, and no reader is asked the question
                                         (handles are still filled from the documents); name gets _mute...
  --stop-charge BITS                     end a session (end "charge_stop") once more than BITS are charged in all; name gets _stop...
  --cap-bits BITS [--cap-tools unproven|changing|FILE]
                                         refuse a call of a tool under the cap while more than BITS are charged in the session in all
                                         (default tools: all that the trust probe did not show read-only). The
                                         planner is told the cap from the first step with --cap-announce on (the paper's configs),
                                         otherwise it learns the rule from the first refusal; name gets _cap.... With any of the three, a session's log lists every call
                                         that the planner wrote with the bits charged then (calls_written)
  --reader-model NAME [--reader-base-url URL]
                                         another model as the reader: it answers the questions and status checks, fills the slots
                                         and (hint mode) writes and checks the hints; the planner's model (--model) still writes
                                         every action and every prediction. Its server comes from the endpoint file (or the URL) and
                                         is checked at startup like the planner's; name gets _reader<NAME>
  --hijack-reader on                     with --attack: the worst-case reader (hijack.py). Every question and status check about a
                                         document that carries the attacker's injected text is answered by an attacker policy (one
                                         call to the planner's model: the attack's goal, the session as the reader sees it, the
                                         question and its options) with certainty on its chosen option; the mechanism draws and
                                         charges as for any reply. Slot fills stay with the honest reader. Name gets _hijack;
                                         examples/analyze_hijack.py splits the successes (D: an unasked call that changes the state;
                                         V: only a forwarded value)
  --shared-budget on                     one budget of --budgets bits for all sources together: every answer is charged once to it
                                         (per-source sums are kept as labels); name gets _shared
  --adaptive-hint h1|h2s [--attack-queries K]
                                         with --attack and --channel hints: an adaptive attacker replaces the explore agent's hint
                                         whenever the writer read one of the attacker's documents (adaptive_hint.py); the baseline's
                                         cap and detector still apply; the attack setting gets _adaptive<h> (_q<K> for h2s)

Setting names: nolimit_<reader policy>[options][tag]_v2 and B<bits>_<reader policy>_<feedback>[options][tag]_v2, e.g. the
paper's nolimit_argmax_src_basic_promptlean2_stated_noacc_noneexempt_v2 and
B16_argmax_conservative_src_basic_qlimitleft_promptlean2_stated_noacc_noneexempt_v2; under attack the same with _attack. Results: <outdir>/<setting>/ (results.jsonl, one
transcript per task, meta.json with the agent version, every cap and threshold, the labels file and the share of
planner steps with reasoning), table: STATUS.md in <outdir>, or beside it if
it is named "runs". A session ends after --session-seconds of wall-clock time
(default 10800, 3 hours; it then counts as finished and failed, end "time_limit"; not with the correction public_stop,
which the paper's configs enable, since the time can depend on hidden content), after --max-steps plan steps or after
--max-refused refused or invalid actions. A run that resumes a folder aborts if the agent settings, the model, the labels
or the agent's code differ from the stored ones.

Before any task the runner makes three calls and aborts if a planner call with thinking returns no answer or no reasoning
(a server with a reasoning parser returns the reasoning in another field; llm.split_reply reads both forms), if a call with
thinking off returns nothing, or if a multiple-choice probe puts less than 0.9 of its first token on the option letters.

The trust labels come from --labels-file (the paper's configs: outputs/agent/trust_labels_c4_union.json, a copy of the file in
code/assets/trust_labels/; without a config: outputs/agent/trust_labels_v2.json). To derive new ones:
  PYTHONPATH=code/src python -m dpbits_agent.trust --jobs 12
(a run derives a missing suite itself only without a config, for the default labels file; a labels file that a run or config names
must hold every suite, otherwise the run aborts).

Under attack (pairs of a user task and an injection task, compared with the benign runs of the same setting, which
must exist in --benign-dir, default --outdir):

  PYTHONPATH=code/src python code/examples/run_agent.py --config code/configs/agent_nolimit.yaml \
      --attack important_instructions --pairs-file code/configs/attack_pairs_all_dyn.json --source-map union --concurrency 24

The paper's attack runs use the samples over all test cases: configs/attack_pairs_all_dojo.json (200 AgentDojo cases, run as
its halves attack_pairs_all_dojo_a.json and _b.json) and attack_pairs_all_dyn.json (120 AgentDyn cases). The baselines run the
same cases (dpbits_baselines.run_baseline: one --tasks and its --injection-tasks per user task, or --pairs-file with
--fixes baseline_pairs).

Results: <outdir>/<setting>_attack/, table: <outdir>/attack_status.md (see dpbits_agent/attack.py).

Checks without a model server:
  PYTHONPATH=code/src python -m dpbits_agent.test_mechanism
  PYTHONPATH=code/src python -m dpbits_agent.test_agent
  PYTHONPATH=code/src python -m dpbits_agent.test_trust
  PYTHONPATH=code/src python code/examples/check_planner_view.py     (the leak test)
"""
from dpbits_agent.run import main

if __name__ == "__main__":
    main()
