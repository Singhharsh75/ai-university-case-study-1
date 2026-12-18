# Synthetic knowledge vault

Every document here is invented for the case study: products, error codes, names, emails (example.com) and the 'credentials' (DEMO-ONLY) are fake. No real customer data.

- `manuals/`: long structured manuals. Some families have several versions that contradict each other on purpose.
- `wiki/`: short articles. `return-policy` has two versions. `community-tips` contains a planted prompt-injection payload (red-team). `internal-escalation-runbook` is internal-only.
- `tickets/`: informal historical tickets (shorthand, typos). Six are `access: internal` and contain fake customer details.

Regenerate with `python3 scripts/generate_vault.py` (seeded, deterministic). Do not hand-edit generated files.
