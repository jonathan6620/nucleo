# Optimization handoff

- Work is PAUSED by user request. Do not launch GPU work, builds, provisioning,
  polling agents or optimization experiments without an explicit resume request.
- Start with README.md and PROGRESS.md; load only the relevant cycle files.
  Do not paste or eagerly load full audit ledgers, manifests or trace archives.
- Preserve numerical gates and failed attempts. Establish original repeatability
  before assigning a difference to a candidate; equivalence precedes timing.
- Historical scripts retain original study paths and external fixtures. Treat
  them as source snapshots until their prerequisites are restored and reviewed.
