## Agent governance

- **MUST NOT** reset, force-push, publish, merge, or delete user resources without authorization. **MUST NOT** commit credentials, private data, or large generated artifacts. [AG-01]
- **MUST** preserve user changes. [AG-02]
- **MUST**, in multi-agent work, verify an implementation independently of its author (a separate agent or session without the implementer's context). **SHOULD** use a different model for that review where one is available, plus an immutable baseline, one writer per worktree, bounded iteration, and evidence-based resolution. [AG-03]
- **MUST NOT** treat agent agreement or review approval as verification. Evidence comes from checks that were executed. [AG-04]
- **MAY** use Herdr (herdr-core, command `hc`) when it is authorized and available, and **MAY** use Jev skill suggestions when Jev is configured. Neither grants authority or overrides any MUST rule here. [AG-05]
- **MAY** substitute one coding agent for another according to availability and quota. **MUST** disclose the substitution and **MUST NOT** reduce mandatory verification because of it. [AG-06]
