---
name: research-quality-assessment
disable-model-invocation: true
description: Evaluate scientific research quality against CONSORT/STROBE/PRISMA/MOOSE reporting guidelines, score methodology and statistical rigor, and detect red flags (p-hacking, HARKing, selective reporting, circular analysis). This skill should be used when the user asks to "assess this manuscript", "audit this preprint", "score the methodology", "check for p-hacking", "is this reproducible", "red-flag this grant proposal", "run a CONSORT / STROBE / PRISMA / MOOSE check", "evaluate statistical rigor", "does this paper show memory", "is the aging controlled", "pseudoreplication check", "XPCS dose and stationarity check", or wants a scored rubric on *existing* work without producing a journal-ready referee report. For a .docx peer-review deliverable, use `scientific-review`; for *designing* a new study before data collection, use `research-methodology`.
---

# Research Quality Assessment

> **SEE ALSO:** For general scholarly-work feedback, use `ecc:scientific-thinking-scholar-evaluation` (if the ecc plugin is installed).
> Use this skill for research-suite's specific quality rubrics (PRISMA/GRADE/CONSORT/STROBE) and red-flag detection.

Systematic framework for evaluating research quality *after* the work exists — manuscripts, grant proposals, preprints, or internal review. Design-phase planning belongs in `research-methodology`; journal peer-review reports with .docx output belong in `scientific-review`.

## Expert Agent

For research quality evaluation, methodology assessment, and publication readiness, delegate to:

- **`research-expert`**: Research methodology, quality assessment, and scientific rigor.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/research-expert.md`

## Scope boundary

| Task | Skill |
|------|-------|
| **Score rigor / detect red flags** in existing work | research-quality-assessment ← *this skill* |
| **Design** a new experiment before data collection | research-methodology |
| **Write a peer-review report** (.docx) for a journal submission | scientific-review |
| **Systematic review or meta-analysis** | evidence-synthesis |

---

## Assessment Dimensions

| Dimension | Weight | Key Criteria |
|-----------|--------|--------------|
| Methodology | 20% | Design selection, controls, reproducibility |
| Experimental Design | 20% | Power analysis, randomization, blinding |
| Data Quality | 15% | Completeness, missing data handling |
| Statistical Rigor | 20% | Appropriate tests, effect sizes, corrections |
| Result Validity | 15% | Reproducibility, practical significance |
| Publication Readiness | 10% | Methods detail, data availability |

---

## Scoring Rubric

| Score | Level | Description |
|-------|-------|-------------|
| 9-10 | Exceptional | Exceeds all standards, exemplary |
| 7-8 | Strong | Meets standards, minor improvements |
| 5-6 | Adequate | Minimum standards, improvements needed |
| 3-4 | Weak | Significant issues, major revisions |
| 1-2 | Poor | Fundamental flaws, rejection likely |

---

## Reporting Guidelines

| Study Type | Guideline | Key Requirements |
|------------|-----------|------------------|
| Clinical Trials | CONSORT | Randomization, flow diagram, ITT |
| Observational | STROBE | Selection, confounding, bias |
| Systematic Reviews | PRISMA | Search strategy, selection, synthesis |
| Meta-Analysis | MOOSE | Heterogeneity, publication bias |
| Materials physics, rheology, scattering | none standard | Use `references/soft-matter-red-flags.md` |

---

## Red Flags

| Issue | Detection |
|-------|-----------|
| Underpowered | Sample too small for effect size claimed |
| P-hacking | Multiple tests without correction |
| HARKing | Hypothesis after results known |
| Selective reporting | Cherry-picked outcomes |
| Circular analysis | Same data for discovery and validation |
| Pseudoreplication | Scans or frames treated as independent specimens |
| Confounded history | Memory or aging claim with no read-out distinct from the training protocol or no aging control |

---

## Statistical Adherence Check

When evaluating existing work, verify each element appears in the manuscript:

- [ ] Appropriate test reported for data type
- [ ] Test assumptions explicitly checked (normality, homoscedasticity, independence)
- [ ] Multiple-comparison correction applied where multiple tests were run
- [ ] Effect sizes reported alongside p-values, with confidence intervals
- [ ] A priori sample-size or power justification reported (post-hoc power computed from observed effects is uninformative; if absent, judge precision from the confidence intervals)
- [ ] Missing-data handling documented
- [ ] Sensitivity or robustness analyses included

For designing these elements into a new study (vs checking that an existing study included them), see `research-methodology`.

---

## Reproducibility Checklist

- [ ] Methods sufficiently detailed
- [ ] Data available or access described
- [ ] Analysis code/scripts available
- [ ] Materials accessible
- [ ] Protocol pre-registered (if applicable)

---

## Best Practices

| Practice | Implementation |
|----------|----------------|
| Pre-registration | Register hypotheses before data collection |
| Blinding | Blind analysts to conditions |
| Internal replication | Include validation cohort |
| Transparency | Share data, code, materials |
| Reporting standards | Follow field-specific guidelines |

---

## Common Pitfalls

| Pitfall | Solution |
|---------|----------|
| Missing power analysis | Calculate before data collection |
| No effect sizes | Report Cohen's d or equivalent |
| Ignoring assumptions | Check residuals, use robust methods |
| Causal overclaims | Match claims to study design |
| Poor documentation | Detailed methods, supplementary info |

---

## Worked domain notes: memory, rheology and in situ scattering

For work on memory, aging, physical learning, relaxation fits and in situ synchrotron scattering, open `references/soft-matter-red-flags.md`: red flags with the detection signal and the dimension each lowers (separate read-out, aging and drift controls, specimen-level replication, untested time-temperature superposition, relaxation times without intervals, dose and stationarity checks in XPCS). Apply it with the six dimensions above; when the claim has no valid test, say so rather than averaging it into the score. The referee-report form of the same checks is in `scientific-review`.

## Related skills

- `scientific-review` — produces a journal-ready .docx peer-review deliverable (Six-Lens analysis, Confidential Comments to Editor) instead of an internal scoring rubric.
- `research-methodology` — when *designing* the study that would avoid these red flags in the first place.
- `evidence-synthesis` — when scoring the quality of a *corpus* of studies (PRISMA + GRADE) rather than a single one.
- `premortem-critique` (research-spark Stage 9) — for internal red-teaming of your own plan *before* data collection rather than auditing someone else's finished work.

## Bundled Files

Open the one the task needs; paths are relative to this file.

- Checklists: [methodology_evaluation](references/methodology_evaluation.md), [experimental_design_checklist](references/experimental_design_checklist.md), [statistical_rigor_guide](references/statistical_rigor_guide.md), [publication_readiness](references/publication_readiness.md)
- Report template to fill in: [research_assessment_template](assets/research_assessment_template.md)

## Checklist

- [ ] Research question clearly stated
- [ ] Design appropriate for question
- [ ] Sample size justified
- [ ] Appropriate statistical methods
- [ ] Effect sizes reported
- [ ] Limitations acknowledged
- [ ] Reproducibility materials provided
- [ ] Reporting guidelines followed
