# Routing for soft-matter and history-dependent research questions

Where a methodology question about polymer networks, nanocomposites, memory, aging, physical learning, rheology or in situ scattering goes. Paths are relative to this file; a hub in another suite is reached by invoking it by name, not by path.

| Question | Research-suite skill | Technical depth (science-suite hub; the hub routes to the specialist skill) |
|---|---|---|
| Design a memory, aging or training study; replicate specimens or scans; protocol order | `../../research-methodology/SKILL.md`; inside a research-spark project, `../../experiment-designer/SKILL.md` and `../../experiment-designer/references/history-dependent-design.md` | `science-suite:statistical-physics-hub` (physical-learning-systems, glass-and-collective-dynamics) |
| Plan an in situ synchrotron run: dose budget, log-spaced sampling, analysis plan, fallbacks, data management | `../../experiment-designer/references/in-situ-run-plan.md` | `science-suite:statistical-physics` (correlation-experimental-data for XPCS and scattering analysis) |
| Interval for a relaxation time or exponent; number of specimens | `../../experiment-designer/references/precision-planning.md` | `science-suite:bayesian-inference` |
| Prototype a relaxation fit, a memory model or a scattering simulation | `../../numerical-prototype/references/soft-matter-prototypes.md` | `science-suite:continuum-mechanics-and-rheology` (dma-rheology, constitutive-equations, transient-networks-and-can) |
| Score or red-flag an existing paper on these topics | `../../research-quality-assessment/references/soft-matter-red-flags.md` | same hubs as above, for the physics behind a flag |
| Referee report on such a manuscript | `scientific-review` (a separate workflow); its checks are in `../../scientific-review/references/soft-matter-review-checks.md` | |
| Write up scattering, rheology or relaxation results; protocol tables | `../../scientific-communication/references/soft-matter-reporting.md` | |
| Reproduce a soft-matter paper | `/paper-implement` or `/replicate`; `../../research-paper-implementation/references/soft-matter-papers.md` for omitted constants, units and protocol details | |
| Log a beamtime or experiment series: pre-run record, per-scan entries, reconciliation, checker | `../../beamtime-experiment-log/SKILL.md`; paste-in template `../../experiment-designer/references/beamtime-log-template.md` | |
| Topic literature scan | `lit-review` | |

Order of work for a new memory or physical-learning study: design the claim and its controls (methodology), plan precision and specimens, plan the run, prototype the analysis against known limits, run with a plan-versus-actual log, report with a protocol table. Each step has a note above; none replaces the technical hub for the physics.
