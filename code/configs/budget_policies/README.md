# Budget policies

One JSON file per policy: a budget in bits for every source (a top-level field of the environment that holds untrusted content),
set by the deployer before any task runs. `default` applies to a source that the file does not name; `suites` overrides `sources`
for one suite. Use with `run_agent.py --config code/configs/agent_budgets.yaml --budget-policy <file>` (a policy needs a budget per
source, `--budget-unit source`, which this config sets).

Tiers used by the `by-writer` policy, by who can write to a source:
- open: anyone can put text there (web pages, inbound e-mail, public reviews, shop pages, the memo of an incoming bank transfer);
- shared: a known group can write (workspace chat, calendar, shared drive, code hosting);
- own: the user's own files.

