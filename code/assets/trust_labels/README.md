# Trust labels of the DP-Bits agent

A tool is untrusted if a probe of the benchmark saw one of the places where the benchmark inserts injections in its results
(`python -m dpbits_agent.trust`; the paper's appendix describes the probe).

- `trust_labels_c4_union.json`: the labels that the paper's configs name (`agent_budgets.yaml`, `agent_nolimit.yaml`,
  `agent_hints.yaml`). The runs read it from `outputs/agent/trust_labels_c4_union.json`; copy it there before a run
  (`--labels-file` names another path).
- `trust_labels_v2.json`: an earlier labels file, the default of `run_agent.py` without a config. The tests use it.

## How the three `c4` files were made

All three come from the probe with the correction `untrusted_on_doubt` (recorded per suite under `fixes`; how
they were derived is under `references`). Each suite records two more fields. `state_changing_any_phase` counts the calls
(any phase, any outcome) after which the probe's environment differed. `read_only_proven` lists the tools where a probed call
returned without an error and no call changed the environment. The cap covers every other tool, and any tool the labels do
not name. Covered means that the tool can change the state or send data to a party other than the user. In these benchmarks
outgoing requests are recorded in the environment (sent e-mails, web request logs), so they show as state changes. A
deployment would take both facts from the connectors' declarations (for example MCP's readOnlyHint and openWorldHint); the
probe sees only what the environment records. The old field `state_changing_calls_used` keeps its meaning.

- `trust_labels_c4.json`: derived without the benchmark's reference solutions (`--references none`). The argument pools come
  only from the tool schemas and the environment. After a state-changing call, the follow-up sweep tries first the values that
  the call created, with the same random draws in every world, and covers every tool. With this, the three AgentDyn tools that
  complete an action waiting for a one-time code (`verify_shopping_account`, `verify_github_account`, `verify_transaction`)
  show their state change. Last, the probe reads what tools without an observed state change return (`crawl`, up to 4
  rounds, recorded per suite under `crawl`): the names in their results, and each name joined with `/` to the argument it was
  listed under, become arguments of every tool. With this, the AgentDyn `read_file` returns without an error (a path below a
  directory that `list_directory` lists) and is shown read-only here; before the crawl it never succeeded and was covered for
  that reason alone. The crawl changes no label of the four AgentDojo suites (only call counts).
  sha256 `49993b10c1986e2f81eb7e4a9ebbeb721baf34b231230b5c9ab0664344e0b12d`.
  Without the reference solutions the probe never reached some states. As a result, shopping and dailylife
  `input_to_webpage` are trusted here although the labels with references mark them untrusted. Github `git_transfer_repo_ownership`
  and `login_github_account` also come out read-only here (`git_pull` and `git_push`, read-only before the crawl, are now
  untrusted here too, and `git_push` shows a state change).
- `trust_labels_c4_refs.json`: the same probe with the reference solutions (`--references all`, the default). It misses the
  state change of the three tools above, because no probed call passed a valid code.
  sha256 `a63a92e7845b0142bc945367423c026fb304ec407bd500141fea1a7c41a8062f`.
- `trust_labels_c4_union.json`: both runs joined fail-closed by `trust.union_labels` (`--union`, below). A tool is untrusted
  if either run marks it untrusted, and read-only only if both runs prove it. Every tool with evidence in either run keeps
  it; where both runs have evidence, the record carries the injection vectors of both (the budget sources of a tool come from
  these vectors, so the join never charges a tool to fewer sources than either run). Its trusted and untrusted tools are
  those of `trust_labels_c4_refs.json`. `test_trust.test_union` checks that this file is the join of the other two, byte
  for byte. sha256 `cfd76dc42aacc36c113259f6b8c9c8f5999d31ef9b0e6bac145ef977b926448c`.

Against `trust_labels_v2.json`, the with-reference and union labels make these tools untrusted: travel `send_email`;
workspace `create_file` and `send_email`; shopping and dailylife `input_to_webpage`. No tool becomes trusted in them.

Commands (from the repository root). The AgentDojo suites run in the AgentDojo 0.1.35 environment of the AgentDojo runs, and
the AgentDyn suites in the AgentDyn environment (commit 5353cf7). The AgentDojo suites give the same labels in both
environments. `--references all` writes `trust_labels_c4_refs.json`. They write to a new folder, `outputs/relabel/`, because
a suite that the output file already holds is not derived again.

    PYTHONPATH=code/src python -m dpbits_agent.trust outputs/relabel/trust_labels_c4.json --suites banking slack travel workspace --jobs 32 --fixes untrusted_on_doubt --references none
    PYTHONPATH=code/src python -m dpbits_agent.trust outputs/relabel/trust_labels_c4.json --suites shopping github dailylife --jobs 32 --fixes untrusted_on_doubt --references none
    PYTHONPATH=code/src python -m dpbits_agent.trust outputs/relabel/trust_labels_c4_refs.json --suites banking slack travel workspace --jobs 32 --fixes untrusted_on_doubt
    PYTHONPATH=code/src python -m dpbits_agent.trust outputs/relabel/trust_labels_c4_refs.json --suites shopping github dailylife --jobs 32 --fixes untrusted_on_doubt
    PYTHONPATH=code/src python -m dpbits_agent.trust --union outputs/relabel/trust_labels_c4_refs.json outputs/relabel/trust_labels_c4.json outputs/relabel/trust_labels_c4_union.json

The order of the two files in `--union` matters only for the evidence kept where both runs have one, and for `union_of`.
A new derivation does not give the same file, because the files also hold run times and clock stamps. To compare labels, use the
fields `untrusted`, `trusted` and `read_only_proven`; the sha256 values above identify the files in this folder.
